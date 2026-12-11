"""Count client/server payload bytes using the experiment repository's unicast convention."""
import numpy as np
import torch


PROTOTYPES = ("fedproto", "fedtgp", "tinyproto", "v2x_htfl")


def support_counts(env, method, assignment, models):
    """Count observed (client, class) pairs on train+val once before training."""
    if method not in PROTOTYPES:
        return {}
    labels = env.train.Y.cpu().numpy()
    offsets = env.train.off.cpu().numpy()
    groups = {model: i for i, model in enumerate(models)}
    totals = [0] * len(models)
    for i, cid in enumerate(env.ids):
        totals[groups[assignment[int(cid)]]] += np.count_nonzero(
            np.bincount(labels[offsets[i]:offsets[i+1]], minlength=16)
        )
    totals = env.allreduce(torch.tensor(totals, device=env.dev, dtype=torch.int64))
    return dict(zip(models, totals.tolist(), strict=True))


def communication(config, row, round_number):
    """Return the per-round payload plus any bootstrap paid in that round."""
    method = config["method"]
    clients = len(config["clients"])
    payload = config["payload_bytes"]
    down_bootstrap = up_bootstrap = 0
    if method == "mobihet":
        up = round(row["bytes_up"] * clients)
        down = round(row["bytes_down"] * clients)
        if round_number == 1:
            up_bootstrap = round(payload["bootstrap"]["up"] * clients)
            down_bootstrap = round(payload["bootstrap"]["down"] * clients)
    else:
        down = clients * payload["down"]
        if method == "pfedes":
            up = clients * payload["up"]
        else:
            # Only present classes are uploaded. V2X-HtFL does not use counts.
            bytes_per_class = payload["down"] // 16 + (4 if method == "fedproto" else 0)
            up = bytes_per_class * sum(config["class_support"].values())
    return {"comm_uplink_B": up, "comm_downlink_B": down,
            "comm_bootstrap_uplink_B": up_bootstrap, "comm_bootstrap_downlink_B": down_bootstrap}
