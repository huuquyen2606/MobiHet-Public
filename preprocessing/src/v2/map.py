"""Map plausibility of the CLAIMED sender position and heading against the public InTAS road network.

The net is the one VeReMi NextGen simulated on (`Generator/.../sumo/ingolstadt.net.xml`, git blob e197631b at commit acda994);
a vehicle carries such a map, so these features are observable. Lane shape point order is the driving direction.
Per row: distance to the nearest vehicle lane centreline, cos(claimed heading − that lane's direction), and distances to the
nearest same-direction (cos > 0.7) and opposite-direction (cos < −0.7) lane points; CAP_M when none lies within CAP_M.
Method from mobihet archive Build15 (`scripts/map_lane_features.py`). Heading is a compass angle: 0 deg = +y, clockwise.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

NET_BLOB = "e197631b94769777d0e3e62de972ee16fde64aa3"
FEATURES = ["map_lane_dist", "map_lane_cos", "map_same_dist", "map_opp_dist"]
CAP_M = 60.0
SAME, OPPOSITE = 0.7, -0.7
VEHICLE = {"passenger", "private", "taxi", "bus", "coach", "delivery", "truck", "trailer", "emergency", "evehicle",
           "motorcycle", "moped"}


def lanes(net: str) -> tuple[np.ndarray, np.ndarray]:
    """Points (n, 2) every <= 1 m along vehicle lanes and the unit driving direction (n, 2) at each."""
    pts, dirs = [], []
    for _, el in ET.iterparse(net, events=("end",)):
        if el.tag != "lane":
            if el.tag == "edge":
                el.clear()
            continue
        allow, disallow = el.get("allow"), el.get("disallow")
        ok = bool(VEHICLE & set(allow.split())) if allow else not (disallow and VEHICLE <= set(disallow.split()))
        if not ok:
            continue
        s = np.array([[float(v) for v in p.split(",")[:2]] for p in el.get("shape").split()])
        for a, b in zip(s[:-1], s[1:]):
            seg = b - a
            length = float(np.hypot(*seg))
            if length < 1e-6:
                continue
            n = max(1, int(math.ceil(length)))
            pts.append(a + ((np.arange(n) + 0.5) / n)[:, None] * seg)
            dirs.append(np.repeat((seg / length)[None], n, 0))
    return np.concatenate(pts), np.concatenate(dirs)


class Map:
    def __init__(self, net: str):
        points, dirs = lanes(net)
        sector = (np.degrees(np.arctan2(dirs[:, 0], dirs[:, 1])) % 360 // 45).astype(int)
        # one tree per 45-degree lane-direction sector, so the nearest same/opposite lane is found among all directions
        self.trees = [(cKDTree(points[sector == k]), dirs[sector == k]) for k in range(8)]

    def features(self, x: np.ndarray, y: np.ndarray, hed_deg: np.ndarray) -> dict[str, np.ndarray]:
        q = np.stack([x, y], 1)
        rad = np.radians(hed_deg)
        hv = np.stack([np.sin(rad), np.cos(rad)], 1)
        near, cos = np.full(len(x), CAP_M), np.zeros(len(x))
        same, opp = np.full(len(x), CAP_M), np.full(len(x), CAP_M)
        for tree, d in self.trees:
            dist, idx = tree.query(q, k=1, distance_upper_bound=CAP_M)
            ok = np.isfinite(dist)
            c = np.zeros(len(x))
            c[ok] = (d[idx[ok]] * hv[ok]).sum(-1)
            better = ok & (dist < near)
            near[better], cos[better] = dist[better], c[better]
            m = ok & (c > SAME)
            same[m] = np.minimum(same[m], dist[m])
            m = ok & (c < OPPOSITE)
            opp[m] = np.minimum(opp[m], dist[m])
        return dict(zip(FEATURES, (near, cos, same, opp)))
