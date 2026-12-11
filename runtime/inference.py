"""Reconstruct an inference model from a released checkpoint."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

RUNTIME = Path(__file__).resolve().parent
CENTRAL_NAMES = {"cnn-bigru": "cnn-bigru-attention", "sae": "sae-ce"}


def _use_engine(path):
    core = sys.modules.get("core")
    if core is not None and Path(core.__file__).resolve().parent != path / "core":
        raise RuntimeError("Use a separate Python process for another scenario implementation")
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def load_model(scale, checkpoint, client_id=None):
    """Build a CPU PyTorch model in eval mode. Use one engine per process."""
    if scale not in ("5k", "10k"):
        raise ValueError("Scale must be 5k or 10k")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    scenario = state["scenario"]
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
        p, b = state["p"][matches.item()], state["b"][matches.item()]
    else:
        if client_id is not None:
            raise ValueError("A global checkpoint has no client ID")
        p, b = state["p"], state["b"]

    cfg = state["cfg"]
    layout = Layout(cfg)
    if p.shape != (layout.P,) or b.shape != (layout.B,):
        raise ValueError("Checkpoint dimensions do not match the model configuration")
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
    parser.add_argument("--features", type=Path, required=True, help="Scaled features in a NumPy array of shape (N, 77)")
    parser.add_argument("--out", type=Path, required=True, help="Output NumPy array of predicted class indices")
    args = parser.parse_args()
    model = load_model(args.scale, args.checkpoint, args.client_id)
    features = np.load(args.features, allow_pickle=False)
    if features.ndim != 2 or features.shape[1] != 77:
        parser.error("--features must contain an array of shape (N, 77)")
    with torch.inference_mode():
        logits = model(torch.as_tensor(features, dtype=torch.float32))
        scores = logits.softmax(-1).mean(1) if logits.ndim == 3 else logits
        np.save(args.out, scores.argmax(-1).numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
