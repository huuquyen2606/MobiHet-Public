"""MobiHet DT ablations (owner 02/12/2026; ../mobihet docs/research/screening-gen.md). MobiHet DT = MOBIHET_HP + the GEN arm DT
(methods/mobihet_gen.py: demand rows, triangular L eps). Each arm removes one group of components from MobiHet DT; hp `dtabl`:

  none  MobiHet DT unchanged (control: methods.mobihet_gen with HP["DT"], bit-exact).
  g0    w/o generated data (K1-K4: copula, KM mixture, bootstrap codec, synthetic rows). No bootstrap generator and no synthetic
        row; every vehicle trains every real row each round (real_tier_rows 64, no synthetic step floor) on
        CE(z, y) + KL(Q[y] || p(x)) over its real rows from round 2 (round 1: CE only, no Q yet), and sends its class-Q packet as
        MobiHet does (same 8-bit codec, count-weighted pooling). Still federated: Q is the only exchange. Bootstrap: the class
        counts n_kc up (4 C bytes) for the count weights, nothing down. Same class as the other arms (the FLOP harness wraps
        Method itself): no generator is built and no row is drawn; km = 1 only satisfies mobihet_gen's guard.
  nb    w/o row budget (K5 + K6): every vehicle 64 real + 64 synthetic rows per step in every tier and phase (hp only:
        real_tier_rows [64, 64, 64], synth_tier_rows [[64, 64]] * 3); the synthetic step floor 16 is kept (owner 02/12).
        With 64 real rows per step every real row trains each round, so the CE-ranked selection has nothing to drop.
  nc    w/o compression (K3 + K8): bootstrap and class-Q packets in fp32, no quantisation and no entropy coder. The estimation
        protocol is unchanged (64 bins, K = 6, km2_frac/km2_tau, Lloyd passes): only the codec goes. Copula CDF fp32 (no uint16
        grid), class moments / cell means / second moments fp32 (no int8, no zlib), dense int32 histograms (no varints), centres
        fp32 (no int8), mixture means fp32 and Cholesky lower triangle fp32 (no fp16 / 6-bit), Q 16 x 16 fp32 both ways
        (as ablation a4: 1024 B up and down per vehicle per round).

km2_bootstrap(raw=False) is methods/mobihet_lite.Method._kmeans' km2 path (same source, codec branches added; bit-exact, tests).
Works in this repo (single backbones, mixed groups) and in the frozen FeatureBERT harness (its L4 = mobihet_budget).
"""
import json
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from core import grouped, local
try:
    from core import cost_scope
except ImportError:                                                      # FeatureBERT harness: no FLOP scopes
    import contextlib
    from types import SimpleNamespace
    cost_scope = SimpleNamespace(scope=lambda name: contextlib.nullcontext())
try:
    from methods.mobihet_backbone import Method as BackboneMethod
except ModuleNotFoundError:                                              # FeatureBERT harness (fl_veremi_bert 49b2d88)
    from methods.mobihet_budget import Method as BackboneMethod
from methods.mobihet_gen import HP as GEN, TRI_B, Method as Gen
from methods.mobihet_lite import pack, varint_len

ARMS = ("none", "g0", "nb", "nc")
RAW_Q_BYTES = 16 * 16 * 4                                                # = methods/mobihet_ablation.RAW_Q_BYTES (a4)
HP = {"none": [*GEN["DT"], "dtabl=none"],                               # added after MOBIHET_HP + seed
      "g0": ["dtabl=g0", "synth_step_floor=0", "real_tier_rows=[64,64,64]"],
      "nb": [*GEN["DT"], "dtabl=nb", "real_tier_rows=[64,64,64]", "synth_tier_rows=[[64,64],[64,64],[64,64]]"],
      "nc": [*GEN["DT"], "dtabl=nc"]}


class DTAblation:
    """Mixin placed before Gen (none/nb/nc) or before L4 (g0); also before the mixed BackboneGroup."""

    def __init__(self, env):
        hp = env.hp
        self.dtabl = hp.get("dtabl", "none")
        assert self.dtabl in ARMS, self.dtabl
        assert hp.get("la_mode") == "off", "ablations start from MobiHet (la_mode=off)"
        assert (self.dtabl == "g0") == (hp.get("synth_step_floor") == 0)
        assert (self.dtabl == "g0") == (not any(k.startswith("gen_") for k in hp)), "g0 has no generator; others are DT"
        if self.dtabl == "nb":
            assert hp["real_tier_rows"] == [64] * 3 and hp["synth_tier_rows"] == [[64, 64]] * 3 and hp["synth_step_floor"] == 16
        super().__init__(env)
        if self.dtabl == "g0":
            self.select = "random"                                       # every real row trains: nothing to rank
            for k in ("_score", "_sgen"):
                self.__dict__.pop(k, None)
        if self.dtabl == "nc":
            assert self.q_bits == 8 and self.q_codec == "mean_fp16" and self.q_agg == "count" and self.kd_bins == 1

    # ---- g0: no generator ----
    def _bootstrap(self):
        if self.dtabl != "g0":
            return super()._bootstrap()
        env, C = self.env, 16
        cnt = torch.zeros(env.K, C, device=env.dev)
        client = torch.repeat_interleave(torch.arange(env.K, device=env.dev), env.train.off[1:] - env.train.off[:-1])
        cnt.index_put_((client, env.train.Y.long()), torch.ones(len(client), device=env.dev), accumulate=True)
        self.cnt = cnt                                                   # n_kc: the weights of the class-Q pooling
        self.la_shift = torch.zeros(env.K, C, device=env.dev)
        self.labels = torch.arange(self.aux, device=env.dev) % C
        self.km = 1                                                      # mobihet_gen's guard; nothing is ever sampled
        self.bootstrap_bytes = {"up": 4 * C, "down": 0}

    def _loss_tier(self, ctx):
        if self.dtabl != "g0":
            return super()._loss_tier(ctx)
        cfg, real = self.env.cfg, ctx.mask
        G = ctx.Gfix
        z, new_b = grouped.TRAIN(ctx.P, ctx.B, ctx.x, cfg, mask=real, train=True)
        member = z.dim() == 4                                            # TabM (G, b, K, 16): every term per member, averaged
        shift = self._shift[:, None, None, :] if member else self._shift[:, None, :]
        loss = local.ce_loss(z + shift, ctx.y, real)
        logp = F.log_softmax(z, -1)
        with torch.no_grad():
            pr = logp.detach().exp()
            pr = pr.mean(2) if member else pr
            at = (torch.arange(G, device=z.device)[:, None].expand_as(ctx.y), ctx.y)
            self._csum.index_put_(at, torch.where(real[..., None], pr, 0.0), accumulate=True)
            if hasattr(self, "_seen"):                                   # unset when a test calls the loss alone
                self._seen.index_put_(at, real.float(), accumulate=True)
                self._trained += real.sum()
        if self.Q is not None:
            with cost_scope.scope("client.distillation"):
                lq = self.Q.clamp_min(1e-6).log()[ctx.y]
                lq = lq[:, :, None] if member else lq
                kd = (lq.exp() * (lq - logp)).sum(-1)
                loss = loss + local.masked_mean(kd.mean(2) if member else kd, real)
        if cfg.get("model") == "sae":                                    # as mobihet_backbone: explicit zero gradient, decoder
            loss = loss + grouped.sae_regularizer(ctx.P, ctx.x, None, real, cfg)
        return loss, new_b

    # ---- nc: no codec ----
    def _copula_bootstrap(self, client, NB=256):
        if self.dtabl != "nc":
            return super()._copula_bootstrap(client, NB)
        wb, self.w_boot = self.w_boot, "fp32"                            # copula tables as fit: no uint16 CDF / fp16
        try:
            super()._copula_bootstrap(client, NB)
        finally:
            self.w_boot = wb

    def _kmeans(self, K, iters):
        if self.dtabl != "nc":
            return super()._kmeans(K, iters)
        return km2_bootstrap(self, K, iters, raw=True)

    def _draw(self, lab, gen):
        """nc: mobihet_gen's tri rows with a deterministic block sum. Gen adds the 28 block products into mu with index_add
        (CUDA atomics, run-order dependent); with the codec's fp16-grid tables those sums are exact, with fp32 tables they are
        not, so a GPU run would not repeat itself (1e-6). Same eps stream, same rows up to summation order."""
        if self.dtabl != "nc" or self.gen_row != "tri":
            return super()._draw(lab, gen)
        probs = self.km_p[lab]
        k = torch.multinomial(probs.reshape(-1, self.km), 1, replacement=True, generator=gen).view(lab.shape)
        mu, D, dev = self.km_mu[lab, k], self.km_mu.shape[-1], lab.device
        self._row_factors()
        n = D // TRI_B
        eps = torch.randn(*lab.shape, D, 1, device=dev, generator=gen)
        e = eps.view(*lab.shape, n, TRI_B, 1)[..., self._tri_j, :, :]
        prod = (self._tri_L[lab, k] @ e).squeeze(-1).to(mu.dtype)                 # (..., 28, B)
        dense = prod.new_zeros(*lab.shape, n, n, TRI_B)
        dense[..., self._tri_i, self._tri_j, :] = prod                           # unique (i, j): no accumulation
        z = (mu.view(*lab.shape, n, TRI_B) + dense.sum(-2)).reshape(mu.shape)
        self.gen_rows += lab.numel()
        return self._inv(z, lab)

    def _round_private(self, r, lr):
        if self.dtabl != "nc":
            return super()._round_private(r, lr)
        # as ablation a4 (methods/mobihet_ablation.py): mobihet_sim's 8-bit codec delegates at q_bits=16; q_codec "legacy"
        # pools the vehicles' fp32 class sums without the fp16 packet or the Q cast
        self.q_bits, self.q_codec = 16, "legacy"
        try:
            info = super()._round_private(r, lr)
        finally:
            self.q_bits, self.q_codec = 8, "mean_fp16"
        if self.Q is not None:
            self.Q = self.Q / self.Q.sum(-1, keepdim=True).clamp_min(1e-12)
        info.update(bytes_up=float(RAW_Q_BYTES), bytes_down=RAW_Q_BYTES)
        return info


class Method(DTAblation, Gen):
    pass



def km2_bootstrap(self, K, iters, raw):
    """methods/mobihet_lite.Method._kmeans (km2 path), raw=False: the same computation; raw=True: no codec (nc)."""
    hp = self.env.hp
    assert hp.get("km2", False)
    from core import data as D_
    env, X, Y, dev = self.env, self.env.train.X, self.env.train.Y, self.env.dev
    C, D = self.cop_mu.shape
    NB = self.cop_cdf.shape[-1]
    frac, tau = float(hp.get("km2_frac", 1.0)), int(hp.get("km2_tau", 1))
    bits, mean8 = int(hp.get("km2_bits", 6)), bool(hp.get("km2_mean8", False))
    assert hp.get("cop_kmeans_q") == "int8" and not hp.get("cop_kmeans_lite", 0) and (raw or self.w_boot == "compact")
    assert 0 < frac <= 1 and tau >= 1 and bits in (5, 6, 8)
    off_knobs = dict(cop_kmeans_part=1.0, cop_kmeans_cov="full", cop_kmeans_white=False, cop_kmeans_em=0,
                     cop_kmeans_temp=1.0, synth_gapfill=False, cop_pop=0, q_cluster=False, km_chol_bits=0,
                     km_cls_q="fp32", km_cen_q="exact", km_bytes=False)
    assert all(hp.get(k, v) == v for k, v in off_knobs.items()), "km2 replaces the older KM codec knobs"
    score = torch.special.ndtri((self.cop_cdf - self.cop_mass / 2).clamp(1e-4, 1 - 1e-4))   # decoded tables, as clients have
    f = torch.arange(D, device=dev)
    bins = lambda x: ((x.float() + 4) * (NB / 8)).long().clamp(0, NB - 1)
    tri = D * (D + 1) // 2
    il = torch.tril_indices(D, D, device=dev)
    off = env.train.off.tolist()
    nv = len(off) - 1
    gid = env.train.ids.long().cpu()
    f64 = dict(dtype=torch.float64, device=dev)

    def sampled(p):                                                  # pass p: the same subset on every rank
        if frac == 1:
            return [True] * nv
        return torch.from_numpy(np.random.default_rng(20261116 + p).random(D_.N_CLIENTS) < frac)[gid].tolist()

    def quant(t, codes):                                             # int8, one fp32 scale per vector / matrix
        if raw:                                                          # nc: fp32 values (matrix: lower triangle)
            codes.append(t if t.dim() == 1 else t[il[0], il[1]])
            return t
        dims = (-1,) if t.dim() == 1 else (-2, -1)
        sc = t.abs().amax(dim=dims, keepdim=True).clamp_min(1e-12) / 127
        q = (t / sc).round().clamp(-127, 127)
        codes.append((q if t.dim() == 1 else q[il[0], il[1]]).to(torch.int8))
        return q * sc

    def zlen(codes):
        if raw:
            return 4 * sum(c.numel() for c in codes)
        return len(zlib.compress(torch.cat(codes).cpu().numpy().tobytes(), 6)) if codes else 0

    B = {k: torch.zeros(nv, dtype=torch.float64) for k in ("hist", "cls", "lloyd", "final", "cen")}   # per-vehicle bytes
    ncls = torch.zeros(nv, dtype=torch.float64)
    cells = torch.zeros(3, **f64)                                    # final pass: cells, cells with a second moment, rows in them

    def rows(v):
        x, y = X[off[v]:off[v + 1]], Y[off[v]:off[v + 1]].long()
        return x, y, score[y[:, None], f, bins(x)].double()

    # ---- class moments (init directions + shrinkage target) from the sampled vehicles ----
    n = torch.zeros(C, **f64)
    s1 = torch.zeros(C, D, **f64)
    s2 = torch.zeros(C, D, D, **f64)
    sel = sampled(0)
    for v in range(nv):
        x, y, z = rows(v)
        idx = (((y[:, None] * D + f) * NB + bins(x)).reshape(-1)).unique(return_counts=True)
        cls = y.unique().tolist()
        B["hist"][v] = (4.0 * len(cls) * D * NB if raw else         # nc: dense int32 histogram of each own class
                       float((varint_len(torch.diff(idx[0], prepend=idx[0].new_zeros(1))) + varint_len(idx[1])).sum()))
        ncls[v] = len(cls)
        if not sel[v]:
            continue
        codes = []
        for c in cls:
            zc = z[y == c]
            nk = zc.shape[0]
            mk = quant(zc.mean(0), codes)
            ck = quant(zc.T @ zc / nk - zc.mean(0)[:, None] * zc.mean(0)[None], codes)
            n[c] += nk; s1[c] += nk * mk; s2[c] += nk * (ck + mk[:, None] * mk[None])
        B["cls"][v] = len(cls) * (1 + 4 + (0 if raw else 8)) + zlen(codes)
    n, s1, s2 = env.allreduce(n), env.allreduce(s1), env.allreduce(s2)
    present = self.cop_cdf[:, 0, -1] > 0
    assert bool((n[present] >= 2 * D).all()), f"km2_frac={frac}: a class has < {2 * D} rows in the sampled vehicles: {n.tolist()}"
    mu0 = s1 / n.clamp_min(1)[:, None]
    cov = s2 / n.clamp_min(1)[:, None, None] - mu0[:, :, None] * mu0[:, None, :]
    e, U = torch.linalg.eigh((cov + cov.transpose(-1, -2)) / 2)
    cov = U @ torch.diag_embed(e.clamp_min(0)) @ U.transpose(-1, -2) + 1e-4 * torch.eye(D, **f64)
    ev, V = torch.linalg.eigh(cov)
    h = K // 2
    dirs = (V[..., -h:] * ev[:, None, -h:].clamp_min(0).sqrt()).transpose(-1, -2)
    cen = torch.cat([mu0[:, None] + dirs, mu0[:, None] - dirs], 1)
    if K % 2:
        cen = torch.cat([mu0[:, None], cen], 1)

    def bcast(cen):                                                  # int8 centres as the vehicles decode them
        if raw:
            return cen
        sc = cen.abs().amax(-1, keepdim=True).clamp_min(1e-12).float().double() / 127
        return (cen / sc).round().clamp(-127, 127) * sc

    def cell_pass(cen, sel, final):
        n = torch.zeros(C, K, **f64)
        s1 = torch.zeros(C, K, D, **f64)
        s2 = torch.zeros(C, K, D, D, **f64) if final else None
        n_p, s1_p = torch.zeros_like(n), torch.zeros_like(s1)        # cells that sent a second moment
        key = "final" if final else "lloyd"
        for v in range(nv):
            if not sel[v]:
                continue
            x, y, z = rows(v)
            codes, nc, nc2 = [], 0, 0
            for c in y.unique().tolist():
                zc = z[y == c]
                a = torch.cdist(zc, cen[c]).argmin(1)
                for k in a.unique().tolist():
                    zk = zc[a == k]
                    nk = zk.shape[0]
                    mk = quant(zk.mean(0), codes)
                    n[c, k] += nk; s1[c, k] += nk * mk
                    nc += 1
                    if final and nk >= tau:
                        ck = quant(zk.T @ zk / nk - zk.mean(0)[:, None] * zk.mean(0)[None], codes)
                        s2[c, k] += nk * (ck + mk[:, None] * mk[None])
                        n_p[c, k] += nk; s1_p[c, k] += nk * mk
                        nc2 += 1
                        cells[2] += nk
            B[key][v] += (nc * (2 + 4) if raw else nc * (2 + 4 + 4) + nc2 * 4) + zlen(codes)
            B["cen"][v] += ncls[v] * K * (4 * D if raw else D + 4)
            if final:
                cells[0] += nc; cells[1] += nc2
        n, s1 = env.allreduce(n), env.allreduce(s1)
        if final:
            return n, s1, env.allreduce(s2), env.allreduce(n_p), env.allreduce(s1_p)
        return n, s1

    for i in range(iters):
        n, s1 = cell_pass(bcast(cen), sampled(1 + i), False)
        cen = torch.where(n[..., None] > 0, s1 / n.clamp_min(1)[..., None], cen)
    n, s1, s2, nS, s1p = cell_pass(bcast(cen), [True] * nv, True)
    keep = n >= 20
    m = s1 / n.clamp_min(1)[..., None]
    mp = s1p / nS.clamp_min(1)[..., None]
    S = s2 / nS.clamp_min(1)[..., None, None] - mp[..., :, None] * mp[..., None, :]
    e, U = torch.linalg.eigh((S + S.transpose(-1, -2)) / 2)         # quantised moments: server projects to PSD
    S = U @ torch.diag_embed(e.clamp_min(0)) @ U.transpose(-1, -2)
    w0 = float(hp.get("cop_kmeans_w0", 2.0)) * D
    S = (nS[..., None, None] * S + w0 * cov[:, None]) / (nS[..., None, None] + w0) + 1e-4 * torch.eye(D, **f64)
    p = torch.where(keep, n, 0.)
    p = torch.where(p.sum(1, keepdim=True) > 0, p, torch.ones_like(p))
    self.km_p = (p / p.sum(1, keepdim=True)).float()
    mu = m.where(keep[..., None], mu0[:, None].expand_as(m))
    if raw:
        self.km_mu = mu.float()
    elif mean8:
        sc = mu.abs().amax(-1, keepdim=True).clamp_min(1e-12).float().double() / 127
        self.km_mu = ((mu / sc).round().clamp(-127, 127) * sc).float()
    else:
        self.km_mu = mu.half().float()
    L = torch.linalg.cholesky(S)
    if raw:
        self.km_L = L.float()
    else:
        lv = 2 ** (bits - 1) - 1
        off_d = L.masked_fill(torch.eye(D, dtype=torch.bool, device=dev), 0)
        sc = (off_d.abs().amax(-1, keepdim=True) / lv).clamp_min(1e-4).half().double()   # fp16-safe (row 0 has no off-diagonal)
        q = (off_d / sc).round().clamp(-lv, lv)
        diag = torch.diagonal(L, dim1=-2, dim2=-1).half().double()
        assert bool((diag > 0).all()), "fp16 Cholesky diagonal not positive"
        self.km_L = (q * sc + torch.diag_embed(diag)).float()
    self.km_kept = kept = int(keep.sum())

    # ---- bytes ----
    sl = torch.tril_indices(D, D, -1, device=dev)
    if raw:                                          # nc: weight, mean and Cholesky lower triangle fp32; CDF fp32 dense
        chol = kept * 4 * tri
        mix = kept * (4 + 4 * D) + chol
        cdf = 4 * self.cop_cdf.numel()
    else:
        chol = pack(q[keep][:, sl[0], sl[1]].to(torch.int8).cpu().numpy().tobytes())
        mix = kept * (4 + (D + 4 if mean8 else 2 * D) + 2 * 2 * D) + chol
        codes = torch.round(self.cop_cdf.double() * 65535).cpu().numpy().astype(np.int64)
        cdf = 28 + pack(np.diff(codes, axis=-1, prepend=0).astype("<u2").tobytes())
    up_v = 4 * C + B["hist"] + B["cls"] + B["lloyd"] + B["final"]
    down_v = 4 * C + cdf + B["cen"] + mix
    red = env.allreduce(torch.stack([up_v.sum(), down_v.sum(), torch.tensor(float(nv), dtype=torch.float64)]
                                    + [B[k].sum() for k in ("hist", "cls", "lloyd", "final", "cen")]).to(dev)).cpu()
    cells = env.allreduce(cells).cpu()
    N = float(red[2])
    rec = {"raw": raw, "bins": NB, "K": K, "iters": iters, "frac": frac, "tau": tau, "bits": bits, "mean8": mean8, "vehicles": int(N),
           "kept": kept, "up_mean": float(red[0] / N), "down_mean": float(red[1] / N),
           "up": {"counts": 4 * C, **{k: float(red[3 + i] / N) for i, k in enumerate(("hist", "cls", "lloyd", "final"))}},
           "down": {"counts": 4 * C, "cdf": cdf, "centres": float(red[7] / N), "mixture": mix, "chol_codes": chol},
           "broadcast_copy": 4 * C + cdf + (iters + 1) * C * K * (4 * D if raw else D + 4) + mix,
           "final_cells_mean": float(cells[0] / N), "final_cells_s2_mean": float(cells[1] / N),
           "s2_row_cover": float(cells[2] / n.sum())}
    rec["total_mean"] = rec["up_mean"] + rec["down_mean"]
    self.bootstrap_bytes = {"up": rec["up_mean"], "down": rec["down_mean"]}
    self.codec_bytes = rec
    print(f"KM-copula K={K}: kept clusters {kept}/{C * K}", flush=True)
    print("KM2_BYTES " + json.dumps(rec), flush=True)
