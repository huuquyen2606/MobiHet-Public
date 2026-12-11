"""MobiHet with a cheaper synthetic-row generator (screening 30/11/2026, ../mobihet/docs/research/screening-gen.md).

MobiHet's generator (_km_synth: class -> KM cluster -> z = mu + L eps -> inverse marginal CDF) depends on no vehicle: every
vehicle draws i.i.d. rows of the same global mixture. MobiHet draws them fresh on every grouped step at the round's widest
dose (64) and compact then cuts each group to its own widest dose. Every knob at its default = mobihet_backbone bit-exact.

  gen_mode  "step" (MobiHet) | "demand" | "pool"
      demand: draw only the synthetic rows the step trains on (the loss's keep mask: active vehicle, its own dose,
              8-row rotation); the other slots stay zero (masked out of BN and loss as before). Same distribution and
              label pattern as MobiHet; MobiHet draws every padded/inactive vehicle at the round's widest dose.
      pool  : one shared pool of 16 * gen_pool rows (gen_pool per class) drawn with a rank-independent generator, so every
              vehicle holds the same pool (owner 30/11: counted as if each vehicle drew it, K x pool rows). A step takes
              uniform random pool rows of each synthetic label (with replacement, compact width only).
  gen_pool    int (64)  pool rows per class.
  gen_refresh int (0)   pool mode: redraw the pool every gen_refresh rounds (0 = drawn once, before round 1's training).
  gen_label "balanced" (MobiHet) | "hard" | "absent"   (one class-targeting technique per arm, owner 30/11)
      hard  : H1. From round 2 each synthetic row's label is drawn from w = 0.5 / 16 + 0.5 * d / sum(d), d_c = 1 - Q[c, c]
              (the federation's own class confidence, identical on every vehicle). Round 1 (no Q) stays balanced.
      absent: H2. Per vehicle, w = 0.5 / 16 + 0.5 * [n_kc = 0] / #absent (its own counts, nothing sent); a vehicle with
              every class keeps balanced labels. Every round.
  gen_row "full" (MobiHet) | "tri" | "lr" | "diag"   cost of one drawn row (screening 01/12/2026, one technique per arm)
      tri : z = mu + L eps over the 28 lower 11 x 11 blocks of L only (77 = 7 x 11); same eps stream, same distribution,
            only the summation order differs. ~0.57 of the dense 77 x 77 product.
      lr  : z = mu + A eps_r + d * eps, A = top-gen_rank eigenvectors of S = L L^T scaled by sqrt(eigenvalue),
            d^2 = diag(S) - rowsum(A^2): per-cluster correlation kept in gen_rank directions, every marginal variance exact.
      diag: z = mu + sqrt(diag(S)) * eps (no within-cluster correlation; between-cluster structure kept).
      A/d are derived once from the shared generator (the server's job, like L itself; counted once); bytes stay L's.
  gen_rank int (8)  lr rank.
  gen_reuse int (1)   demand mode: a vehicle keeps the rows drawn for it and trains on them again in later rounds (same
            step, same positions, same labels); fresh rows every gen_reuse rounds (1 = MobiHet: fresh every round).
  gen_reuse_tau float (0)  threshold refresh (owner 01/12): from the round after a draw, a vehicle draws fresh rows when its
            mean synthetic loss on the kept rows falls below tau x its synthetic loss in the round they were drawn
            (it has fit them), or when they reach gen_reuse rounds of age (cap). Signal = the loss already computed.
            Kept rows live on the training GPU (not in the resume state: a resumed session draws fresh rows).
"""
import torch

from core import local
try:
    from methods.mobihet_backbone import Method as BackboneMethod
except ModuleNotFoundError:                                              # FeatureBERT harness (fl_veremi_bert 49b2d88): its L4 =
    from methods.mobihet_budget import Method as BackboneMethod                      # mobihet_budget, as in methods/mobihet_ablation.py
from methods.mobihet_wstudy import active

HP = {"C0": [], "D": ["gen_mode=demand"],                               # screening arms (hp after MOBIHET_HP + seed)
      "P16": ["gen_mode=pool", "gen_pool=16"], "P64": ["gen_mode=pool", "gen_pool=64"],
      "P256": ["gen_mode=pool", "gen_pool=256"], "P1024": ["gen_mode=pool", "gen_pool=1024"],
      "P64R10": ["gen_mode=pool", "gen_pool=64", "gen_refresh=10"],
      "H1": ["gen_label=hard"], "H2": ["gen_label=absent"],
      "DT": ["gen_mode=demand", "gen_row=tri"], "LR32": ["gen_mode=demand", "gen_row=lr", "gen_rank=32"],
      "LR8": ["gen_mode=demand", "gen_row=lr", "gen_rank=8"], "DG": ["gen_mode=demand", "gen_row=diag"],
      "DR2": ["gen_mode=demand", "gen_reuse=2"], "DR3": ["gen_mode=demand", "gen_reuse=3"],
      "DR5": ["gen_mode=demand", "gen_reuse=5"], "DR10": ["gen_mode=demand", "gen_reuse=10"]}
TRI_B = 11                                                               # block width of gen_row=tri (77 = 7 x 11)


class Method(BackboneMethod):
    def __init__(self, env):
        super().__init__(env)
        hp = env.hp
        self.gen_mode = hp.get("gen_mode", "step")
        self.gen_label = hp.get("gen_label", "balanced")
        self.gen_pool = int(hp.get("gen_pool", 64))
        self.gen_refresh = int(hp.get("gen_refresh", 0))
        assert self.gen_mode in {"step", "demand", "pool"} and self.gen_label in {"balanced", "hard", "absent"}
        assert getattr(self, "km", 0) and not hasattr(self, "km_pv"), "defined on the global KM generator"
        assert self.gen_mode == "step" or self.compact, "demand/pool cut to the compact width"
        assert self.gen_pool >= 1 and self.gen_refresh >= 0
        self.gen_row = hp.get("gen_row", "full")
        self.gen_rank = int(hp.get("gen_rank", 8))
        assert self.gen_row in {"full", "tri", "lr", "diag"} and 1 <= self.gen_rank < 77
        self._row_src = None                                             # km_L the row factors were derived from
        self.gen_reuse = int(hp.get("gen_reuse", 1))
        self.gen_reuse_tau = float(hp.get("gen_reuse_tau", 0.0))
        assert self.gen_reuse >= 1 and 0 <= self.gen_reuse_tau < 1
        assert self.gen_reuse == 1 or self.gen_mode == "demand", "reuse keeps the demand rows"
        self._reuse = self.gen_reuse > 1
        if self._reuse:
            n = self.cnt.shape[0]
            dev = self.cnt.device
            self._cache, self._t, self.gen_miss = [], 0, 0
            self._fresh = torch.ones(n, dtype=torch.bool, device=dev)    # draw fresh rows this round
            self._age = torch.zeros(n, device=dev)                       # rounds the kept rows have been trained on
            self._l0 = torch.zeros(n, device=dev)                        # synthetic loss in the round of the draw
            self._ls = torch.zeros(n, device=dev)                        # this round: synthetic loss sum, row count
            self._lc = torch.zeros(n, device=dev)
        self._pool_epoch = None
        self.gen_rows = 0                                                # rows drawn by the generator (this rank)

    def _draw(self, lab, gen):
        """_km_synth's rows for given labels (G, a) and generator."""
        probs = self.km_p[lab]
        k = torch.multinomial(probs.reshape(-1, self.km), 1, replacement=True, generator=gen).view(lab.shape)
        mu, D, dev = self.km_mu[lab, k], self.km_mu.shape[-1], lab.device
        if self.gen_row == "full":
            z = mu + (self.km_L[lab, k] @ torch.randn(*lab.shape, D, 1, device=dev, generator=gen)).squeeze(-1)
        else:
            self._row_factors()
            if self.gen_row == "tri":
                eps = torch.randn(*lab.shape, D, 1, device=dev, generator=gen)          # the stream "full" uses
                e = eps.view(*lab.shape, D // TRI_B, TRI_B, 1)[..., self._tri_j, :, :]
                prod = (self._tri_L[lab, k] @ e).squeeze(-1).to(mu.dtype)             # (..., 28, B); autocast: fp16
                z = mu.view(*lab.shape, D // TRI_B, TRI_B).index_add(-2, self._tri_i, prod).reshape(mu.shape)
            elif self.gen_row == "lr":
                er = torch.randn(*lab.shape, self.gen_rank, 1, device=dev, generator=gen)
                z = mu + (self._lr_A[lab, k] @ er).squeeze(-1) + self._lr_d[lab, k] * torch.randn(
                    *lab.shape, D, device=dev, generator=gen)
            else:
                z = mu + self._lr_d[lab, k] * torch.randn(*lab.shape, D, device=dev, generator=gen)
        self.gen_rows += lab.numel()
        return self._inv(z, lab)

    def _row_factors(self):
        """Factors of gen_row, derived once per generator (km_L is rebuilt by the bootstrap, so resume re-derives them)."""
        if self._row_src is self.km_L:
            return
        L, D = self.km_L, self.km_L.shape[-1]
        if self.gen_row == "tri":
            assert D % TRI_B == 0
            n = D // TRI_B
            ij = [(i, j) for i in range(n) for j in range(i + 1)]
            self._tri_i = torch.tensor([i for i, _ in ij], device=L.device)
            self._tri_j = torch.tensor([j for _, j in ij], device=L.device)
            blk = L.view(*L.shape[:-2], n, TRI_B, n, TRI_B).transpose(-3, -2)         # (..., n, n, B, B)
            self._tri_L = blk[..., self._tri_i, self._tri_j, :, :].contiguous()     # (..., 28, B, B)
            assert torch.equal(blk[..., 0, 1, :, :], torch.zeros_like(blk[..., 0, 1, :, :])), "km_L not lower-triangular"
        else:
            S = L.double() @ L.double().transpose(-1, -2)
            var = torch.diagonal(S, dim1=-2, dim2=-1)
            if self.gen_row == "lr":
                e, U = torch.linalg.eigh(S)                                   # ascending
                A = U[..., -self.gen_rank:] * e[..., None, -self.gen_rank:].clamp_min(0).sqrt()
                self._lr_A = A.float()
                var = (var - (A * A).sum(-1)).clamp_min(0)
            self._lr_d = var.sqrt().float()
        self._row_src = self.km_L

    def _build_pool(self, e):
        dev, P = self.env.dev, self.gen_pool
        gen = torch.Generator(device=dev).manual_seed(self.env.hp["seed"] * 1013 + 7 * e)
        lab = torch.arange(16 * P, device=dev) % 16                      # row i: class i % 16, instance i // 16
        rows = [self._draw(lab[None, s:s + 4096], gen)[0] for s in range(0, 16 * P, 4096)]
        self._pool = torch.cat(rows).to(self.env.train.X.dtype)
        self._pool_epoch = e

    def _labels(self, ctx, G, a):
        if self.gen_label == "balanced" or (self.gen_label == "hard" and self.Q is None):
            return self.labels[:a][None].expand(G, a)
        if self.gen_label == "hard":
            d = (1 - self.Q.diagonal()).clamp_min(0)
            w = 0.5 / 16 + 0.5 * d / d.sum().clamp_min(1e-12)
            return torch.multinomial(w, G * a, replacement=True, generator=self.gen_g).view(G, a)
        lack = (self.cnt[ctx.clients[:G]] == 0).float()                  # (G, 16)
        w = 0.5 / 16 + 0.5 * lack / lack.sum(1, keepdim=True).clamp_min(1)
        w = torch.where(lack.any(1, keepdim=True), w, torch.full_like(w, 1 / 16))
        return torch.multinomial(w, a, replacement=True, generator=self.gen_g)

    def _round_private(self, r, lr):
        before = self.gen_rows
        if self.gen_mode == "pool":
            e = 0 if not self.gen_refresh else (r - 1) // self.gen_refresh
            if self._pool_epoch != e:                                    # deterministic in r: resume rebuilds it
                self._build_pool(e)
        if self._reuse:
            self._t, self.gen_miss = 0, 0
            self._ls.zero_()
            self._lc.zero_()
            if not self.gen_reuse_tau:
                self._fresh.fill_((r - 1) % self.gen_reuse == 0)
        info = super()._round_private(r, lr)
        info["gen_rows"] = self.gen_rows - before                       # this rank, incl. a pool drawn this round
        if self._reuse:
            seen = self._lc > 0
            loss = self._ls / self._lc.clamp_min(1)
            self._l0 = torch.where(seen & self._fresh, loss, self._l0)
            self._age = torch.where(seen, torch.where(self._fresh, 1.0, self._age + 1), self._age)
            info.update(gen_miss=self.gen_miss, gen_fresh_frac=float((self._fresh & seen).sum() / seen.sum().clamp_min(1)),
                        syn_loss=float(self._ls.sum() / self._lc.sum().clamp_min(1)),
                        syn_loss_ratio=float((loss / self._l0.clamp_min(1e-12))[seen & ~self._fresh].mean())
                        if bool((seen & ~self._fresh).any()) else None)
            if self.gen_reuse_tau:                                       # next round: refresh fitted or capped rows
                self._fresh = seen & ((loss < self.gen_reuse_tau * self._l0) | (self._age >= self.gen_reuse)) | ~seen
        return info

    def _loss_tier(self, ctx):
        if not self._reuse:
            return super()._loss_tier(ctx)
        calls, mm = [], local.masked_mean                               # the 2nd masked_mean of the loss = synthetic term

        def spy(v, m):
            calls.append((v, m))
            return mm(v, m)
        local.masked_mean = spy
        try:
            out = super()._loss_tier(ctx)
        finally:
            local.masked_mean = mm
        v, m = calls[1]
        with torch.no_grad():
            self._ls.index_add_(0, ctx.clients, (v.detach().float() * m).sum(1))
            self._lc.index_add_(0, ctx.clients, m.float().sum(1))
        return out

    def _reuse_rows(self, ctx, lab, sel):
        """Rows of this step's kept slots: the vehicle's kept rows, fresh draws where it refreshes this round."""
        t, self._t = self._t, self._t + 1
        cl, ls = ctx.clients[sel[0]], lab[sel]
        c = self._cache[t] if t < len(self._cache) else None
        if c is None or not (torch.equal(c[0], cl) and torch.equal(c[1], ls)):   # unseen step (round 1, resume) or changed
            rows = self._draw(ls[None], self.gen_g)[0].to(ctx.x.dtype)
            self.gen_miss += c is not None
            if t < len(self._cache):
                self._cache[t] = (cl, ls, rows)
            else:
                self._cache.append((cl, ls, rows))
            return rows
        f = self._fresh[cl]
        if bool(f.any()):
            i = f.nonzero().squeeze(1)
            c[2][i] = self._draw(ls[i][None], self.gen_g)[0].to(c[2].dtype)
        return c[2]

    def _synth(self, ctx):
        G = ctx.Gfix
        if self.gen_mode == "step" and self.gen_label == "balanced":
            self.gen_rows += G * self.aux
            return super()._synth(ctx)
        a = self.aux if self.gen_mode == "step" else self._ws
        lab = self._labels(ctx, G, a)
        if self.gen_mode == "pool":
            j = torch.randint(self.gen_pool, (G, a), device=lab.device, generator=self.gen_g)
            return self._pool[j * 16 + lab].to(ctx.x.dtype), lab
        if self.gen_mode == "step":
            return self._draw(lab, self.gen_g).to(ctx.x.dtype), lab
        rows = self._rows_k[ctx.clients][:, None]                        # = the loss's keep mask (mobihet_budget)
        pos = torch.arange(a, device=lab.device)[None]
        first = (rows == 8) * (8 * (ctx.step % 2)) if bool((self._rows_k == 8).any()) else 0
        keep = active(ctx)[:, None] & (pos >= first) & (pos < first + rows)
        out = torch.zeros(G, a, self._pool_dim(), dtype=ctx.x.dtype, device=lab.device)
        sel = keep.nonzero(as_tuple=True)
        if sel[0].numel():
            out[sel] = (self._reuse_rows(ctx, lab, sel) if self._reuse else
                        self._draw(lab[sel][None], self.gen_g)[0].to(ctx.x.dtype))
        return out, lab

    def _pool_dim(self):
        return self.km_mu.shape[-1]
