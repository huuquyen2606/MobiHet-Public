"""Reconstruct an inference model from a released checkpoint."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

RUNTIME = Path(__file__).resolve().parent
CENTRAL_NAMES = {"cnn-bigru": "cnn-bigru-attention", "sae": "sae-ce"}


def _use_engine(path):
    core = sys.modules.get("core")
    if core is not None and Path(core.__file__).resolve().parent != path / "core":
        raise RuntimeError("Use a separate Python process for another scenario implementation")
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


class _PrototypeModel(torch.nn.Module):
    def __init__(self, layout, cfg, p, b, proto, has, etf, project):
        super().__init__()
        self.layout, self.cfg = layout, cfg
        self.project = project
        for name, value in (("p", p), ("b", b), ("proto", proto), ("has", has), ("etf", etf)):
            self.register_buffer(name, value)

    def forward(self, features):
        from core import grouped

        params = self.layout.params(self.p[None])
        logits, hidden, _ = grouped.forward(params, self.layout.bufs(self.b[None]),
                                             features[None], self.cfg, hidden=True)
        if self.project is not None:
            hidden = F.normalize(self.project(params, hidden).float(), dim=-1)
            if self.etf is not None:
                return (hidden @ self.etf)[0]
            return (hidden @ F.normalize(self.proto.float(), dim=1).T)[0].masked_fill(~self.has, -2.0)
        if self.proto is not None:
            return -torch.cdist(hidden[0].float(), self.proto.float()).masked_fill(~self.has, float("inf"))
        return logits[0]


def load_model(scale, checkpoint, client_id=None, *, view=None):
    """Build a CPU PyTorch model in eval mode. Use one engine per process."""
    if scale not in ("5k", "10k"):
        raise ValueError("Scale must be 5k or 10k")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    scenario = state["scenario"]
    has_prototypes = "prototype" in state
    if view is not None and not has_prototypes:
        raise ValueError("This checkpoint supplies a single inference view")
    if has_prototypes and "client_ids" not in state:
        raise ValueError("A prototype checkpoint requires client IDs")
    if "model_state" in state:
        if client_id is not None:
            raise ValueError("A centralized checkpoint has no client ID")
        _use_engine(RUNTIME / "shared" / scale)
        from core.central_backbones import build_model

        model = build_model(CENTRAL_NAMES.get(scenario, scenario))
        model.load_state_dict(state["model_state"])
        return model.eval()

    engine = RUNTIME / "shared" / scale
    if scenario == "bert":
        engine = RUNTIME / "engines" / scale / "bert" / "implementation"
    _use_engine(engine)
    from core.flat import Layout

    if "client_ids" in state:
        if client_id is None:
            raise ValueError("A personalized checkpoint requires --client-id")
        matches = torch.where(state["client_ids"] == client_id)[0]
        if matches.numel() != 1:
            raise ValueError(f"Client {client_id} does not occur exactly once in this shard")
        row = matches.item()
        p, b = state["p"][row], state["b"][row]
    else:
        if client_id is not None:
            raise ValueError("A global checkpoint has no client ID")
        p, b = state["p"], state["b"]

    cfg = state["cfg"]
    layout = Layout(cfg)
    if has_prototypes:
        method = state["method"]
        view = view or ("client" if method == "v2x_htfl" else "client_proto")
        if view not in ("client", "client_proto"):
            raise ValueError("Prototype checkpoints support client and client_proto views")
        project = etf = proto = has = None
        if method == "v2x_htfl":
            from methods import v2x_htfl

            factory = v2x_htfl.V2XNet
            if scenario != "bert":
                factory = {"tabm": v2x_htfl.TabMV2X, "sae": v2x_htfl.SAEV2X}.get(cfg.get("model"))
                if factory is None:
                    factory = v2x_htfl.projected_model(layout.make)
            layout = Layout(cfg, make=factory)
            project = v2x_htfl.project
            if view == "client":
                etf = v2x_htfl.etf(cfg["head_hidden"], state["seed"] + 11, p.device)
        if view == "client_proto":
            proto, has = state["prototype"], state["prototype_mask"]
            if proto.ndim == 3:
                proto, has = proto[row], has[row]
    if p.shape != (layout.P,) or b.shape != (layout.B,):
        raise ValueError("Checkpoint dimensions do not match the model configuration")
    if has_prototypes:
        return _PrototypeModel(layout, cfg, p, b, proto, has, etf, project).eval()
    model = layout.make(cfg)
    weights = layout.state_dict(p, b)
    # Only running statistics are used by BatchNorm in inference mode.
    weights.update({k: v for k, v in model.named_buffers() if k.endswith(".num_batches_tracked")})
    model.load_state_dict(weights)
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=("5k", "10k"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--client-id", type=int)
    parser.add_argument("--view", choices=("client", "client_proto"),
                        help="Select an inference view when the checkpoint supplies both")
    parser.add_argument("--features", type=Path, required=True, help="Scaled features in a NumPy array of shape (N, 77)")
    parser.add_argument("--out", type=Path, required=True, help="Output NumPy array of predicted class indices")
    args = parser.parse_args()
    model = load_model(args.scale, args.checkpoint, args.client_id, view=args.view)
    features = np.load(args.features, allow_pickle=False)
    if features.ndim != 2 or features.shape[1] != 77:
        parser.error("--features must contain an array of shape (N, 77)")
    with torch.inference_mode():
        logits = model(torch.as_tensor(features, dtype=torch.float32))
        scores = logits.softmax(-1).mean(1) if logits.ndim == 3 else logits
        np.save(args.out, scores.argmax(-1).numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
