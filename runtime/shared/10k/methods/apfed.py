"""APFed — Almansour et al., Sci. Rep. 15:35604, 2025 (papers/apfed.pdf), Eq. (5)-(10).

Model w = (w_B base, w_C classifier); here base = DAGSNet up to the hidden layer, classifier = head.5 (knowledge/dagsnet.md
§5). Client i keeps its previous personalised model W̃_i and an element-wise fusion weight θ_i ∈ [0, 1] over the base.
Round t, client i:
  1. adaptive personalised update (Eq. 5-8): w_B = W̃_B + θ ⊙ (W_B^g − W̃_B), w_C = W_C^g;
  2. θ learned on local data, batch by batch, with W^g and W̃ frozen (Eq. 9-10): θ ← clip(θ − α (W_B^g − W̃_B) ⊙ ∇_w L, 0, 1),
     w_B recomputed after every batch;
  3. local training of w (the protocol's epoch) → the new W̃_i, uploaded; server FedAvg (Eq. 1).
The paper gives no α / θ init / data share for step 2; APFed builds on FedALA (its ref. 47), so FedALA's defaults are used:
θ⁰ = 1, α = 1. Step 2 is one pass over all local data (FedALA: a random 80 %, and until convergence in its first ALA round);
it is skipped while W̃ = W^g (round 1: every model is θ⁰). BN running statistics stay local (FedALA fuses parameters only).
Deviations: DAGSNet instead of LDwCBN (protocol); sample-weighted FedAvg (paper Eq. 1). θ (K × base) lives in pinned host
memory and is moved per group (with W̃ on the GPU it would not fit beside the data at W = 1); checkpointed as fp16 1 − θ.
Evaluation: W̃_i after local training on client i's test ("client", headline); W^g on the full test ("global").
"""
from pathlib import Path
import struct
import zlib

import numpy as np
import torch

from core import local
from methods import fedavg

ALPHA = 1.0
_CHECKPOINT_ROWS = 4
_CHECKPOINT_CODEC = "apfed-shuffle-zlib-v1"


def _pack_rows(rows, across_clients):
    """Reorder bytes before lossless compression; never modify floating-point values."""
    width = rows.dtype.itemsize
    if across_clients:
        words = rows.view(np.dtype(f"<u{width}"))
        delta = words.copy()
        delta[1:] = words[1:] ^ words[:-1]
        rows = delta
    planes = rows.view(np.uint8).reshape(*rows.shape, width)
    axes = (2, 1, 0) if across_clients else (2, 0, 1)
    return zlib.compress(planes.transpose(axes).tobytes(), level=1)


def _unpack_rows(compressed, shape, dtype, across_clients):
    width = dtype.itemsize
    raw = zlib.decompress(compressed)
    if len(raw) != shape[0] * shape[1] * width:
        raise ValueError("APFed checkpoint block size mismatch")
    if across_clients:
        planes = np.frombuffer(raw, dtype=np.uint8).reshape(width, shape[1], shape[0])
        words = planes.transpose(2, 1, 0).copy().view(np.dtype(f"<u{width}")).reshape(shape)
        np.bitwise_xor.accumulate(words, axis=0, out=words)
        return words.view(dtype)
    planes = np.frombuffer(raw, dtype=np.uint8).reshape(width, *shape)
    return planes.transpose(1, 2, 0).copy().view(dtype).reshape(shape)


class _Theta:
    """local_epoch optimizer for step 2: updates θ from the gradient at w, rewrites the base of w; no AdamW, no clip."""

    def __init__(self, theta, w0, diff, alpha):
        self.theta, self.w0, self.diff, self.alpha = theta, w0, diff, alpha

    def step(self, flat, grad, lr, active):
        if self.theta.shape[0] != flat.shape[0]:
            self.theta, self.w0, self.diff = (local.pad_rows(t, flat.shape[0]) for t in (self.theta, self.w0, self.diff))
        Pb = self.theta.shape[1]
        ok = active & torch.isfinite(grad).all(1)
        new = (self.theta - self.alpha * self.diff * grad[:, :Pb]).clamp_(0, 1)
        self.theta = torch.where(ok[:, None], new, self.theta)
        flat[:, :Pb] = self.w0 + self.theta * self.diff
        return None, ok


class Method(fedavg.Method):
    name = "apfed"
    per_client = True

    def __init__(self, env):
        super().__init__(env)
        self.alpha = env.hp.get("alpha", ALPHA)
        classifier = {"tabm": ["weight", "bias"], "sae": ["head"], "mlp": ["head"],
                      "cnn-bigru-attention": ["head"]}.get(env.cfg.get("model"), ["head.5"])
        head = env.lay.mask(classifier)
        self.Pb = env.lay.P - int(head.sum())
        assert bool(head[self.Pb:].all()), "classifier must be the last parameters"
        self.bank_p, self.bank_b = self.p.repeat(env.K, 1), self.b.repeat(env.K, 1)
        pin = env.dev.type == "cuda"
        self.theta = torch.ones(env.K, self.Pb, pin_memory=pin)
        self.fused = False                                            # W̃ = W^g until the first aggregation

    def round(self, r, lr):
        env, Pb = self.env, self.Pb
        acc_p, acc_b = torch.zeros_like(self.p), torch.zeros_like(self.b)
        loss = torch.zeros(env.K, device=env.dev)
        steps = torch.zeros(2, device=env.dev)
        th_mean = torch.zeros((), device=env.dev)
        for idx in env.groups_idx():
            Wt = self.bank_p[idx]
            flat = self.p.repeat(len(idx), 1)                          # w_C = W_C^g
            if self.fused:
                ic = idx.cpu()
                th = self.theta[ic].to(env.dev, non_blocking=True)
                diff = self.p[None, :Pb] - Wt[:, :Pb]
                flat[:, :Pb] = Wt[:, :Pb] + th * diff
                opt = _Theta(th, Wt[:, :Pb], diff, self.alpha)
                local.local_epoch(env.lay, flat, self.bank_b[idx].clone(), env.train, idx, env.cfg, env.hp, lr, env.gen,
                                  opt=opt)
                th = opt.theta[:len(idx)]
                th_mean += (th.mean(1) * env.n[idx]).sum()
                self.theta[ic] = th.cpu()
                del opt, diff
            bufs = self.bank_b[idx]
            st = local.local_epoch(env.lay, flat, bufs, env.train, idx, env.cfg, env.hp, lr, env.gen)
            self.bank_p[idx], self.bank_b[idx] = flat, bufs
            steps += torch.stack([st["applied"].sum(), st["skipped"].sum()])
            w = env.n[idx][:, None]
            acc_p += (w * flat).sum(0)
            acc_b += (w * bufs).sum(0)
            loss[idx] = st["loss"]
        tot = env.allreduce(env.n.sum().clone())
        self.p = env.allreduce(acc_p) / tot
        self.b = env.allreduce(acc_b) / tot
        self.fused = True
        steps = env.allreduce(steps)
        return {"train_loss": float(env.allreduce((loss * env.n).sum()) / tot),
                "skipped_frac": float(steps[1] / steps.sum().clamp_min(1)),
                "theta_mean": float(env.allreduce(th_mean) / tot)}

    def evaluate(self):
        env = self.env
        return {"client": env.eval_clients(self.bank_p, self.bank_b), "global": env.eval_global(self.p, self.b)}

    def small_state(self):
        # Filter before CPU copies: full client banks are excluded from round snapshots.
        state = super().state()
        for name in ("bank_p", "bank_b"):
            tensor = getattr(self, name)
            if tensor.numel() < 10_000_000:
                state[name] = tensor.cpu()
        if self.theta.numel() < 10_000_000:
            state["one_minus_theta"] = (1 - self.theta).half()
        return state

    def state(self):
        # 1 − θ in fp16: θ stays near 1 for most coordinates, where fp16 of θ itself would round small moves away; halves
        # the checkpoint (the resumed θ differs by < 1e-3 relative to 1 − θ). Row blocks: a full fp32 1 − θ temporary
        # (~4 GB/rank at W = 1) on top of the pinned θ and the bank copy exceeded Kaggle host RAM at the r50 save (30/10).
        omt = torch.empty(self.theta.shape, dtype=torch.float16)
        for i in range(0, len(self.theta), 256):
            omt[i:i + 256] = 1 - self.theta[i:i + 256]
        return {**super().state(), "bank_p": self.bank_p.cpu(), "bank_b": self.bank_b.cpu(),
                "one_minus_theta": omt, "fused": self.fused}

    def load_state(self, s):
        super().load_state(s)
        self.bank_p, self.bank_b = s["bank_p"].to(self.env.dev), s["bank_b"].to(self.env.dev)
        for i in range(0, len(self.theta), 256):
            self.theta[i:i + 256].copy_(1 - s["one_minus_theta"][i:i + 256].float())
        self.fused = s["fused"]

    def write_checkpoint_state(self, path):
        # Stream bounded chunks directly to disk. Full CPU copies of both banks
        # and theta can exceed host RAM with 10k clients.
        state = {**super().state(), "fused": self.fused, "external_tensors": {},
                 "external_codec": _CHECKPOINT_CODEC}
        for name, tensor in (("bank_p", self.bank_p), ("bank_b", self.bank_b),
                             ("one_minus_theta", self.theta)):
            sidecar = Path(f"{path}.{name}")
            tmp = sidecar.with_suffix(sidecar.suffix + ".tmp")
            dtype = torch.float16 if name == "one_minus_theta" else tensor.dtype
            with tmp.open("wb") as handle:
                for chunk in tensor.split(_CHECKPOINT_ROWS):
                    data = (1 - chunk).to(dtype) if name == "one_minus_theta" else chunk.cpu()
                    encoded = _pack_rows(data.contiguous().numpy(), name == "bank_p")
                    handle.write(struct.pack("<I", len(encoded)))
                    handle.write(encoded)
            tmp.replace(sidecar)
            state["external_tensors"][name] = (tuple(tensor.shape), str(dtype).split(".")[-1])
            print(f"APFed checkpoint {sidecar.name}: {sidecar.stat().st_size} bytes", flush=True)
        return state

    def read_checkpoint_state(self, state, path):
        external = state["external_tensors"]
        codec = state.get("external_codec")
        if codec not in (None, _CHECKPOINT_CODEC):
            raise ValueError(f"Unknown APFed checkpoint codec: {codec}")
        super().load_state(state)
        for name, (shape, dtype) in external.items():
            target = self.theta if name == "one_minus_theta" else getattr(self, name)
            if tuple(target.shape) != tuple(shape):
                raise ValueError(f"APFed checkpoint shape mismatch: {name}")
            sidecar = f"{path}.{name}"
            if codec is None:
                source = torch.from_file(sidecar, size=target.numel(),
                                         dtype=getattr(torch, dtype)).view(shape)
                for dst, src in zip(target.split(256), source.split(256)):
                    dst.copy_(1 - src.float() if name == "one_minus_theta" else src)
                continue
            with open(sidecar, "rb") as handle:
                for dst in target.split(_CHECKPOINT_ROWS):
                    header = handle.read(4)
                    if len(header) != 4:
                        raise EOFError(f"Truncated APFed checkpoint header: {name}")
                    (length,) = struct.unpack("<I", header)
                    encoded = handle.read(length)
                    if len(encoded) != length:
                        raise EOFError(f"Truncated APFed checkpoint block: {name}")
                    src = torch.from_numpy(_unpack_rows(encoded, tuple(dst.shape), np.dtype(dtype),
                                                        name == "bank_p"))
                    dst.copy_(1 - src.float() if name == "one_minus_theta" else src)
                if handle.read(1):
                    raise ValueError(f"Trailing data in APFed checkpoint: {name}")
        self.fused = state["fused"]
        return [f"{path}.{name}" for name in external]
