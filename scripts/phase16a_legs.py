"""How well `overstride.legs` finds wrong legs, on AthleticsPose (TUNE set).

The dataset ships the generic COCO detections beside the true 2D joints, so
each frame has an answer. The limits in `overstride/legs.py` were chosen on
these same clips, so this describes the check; it is not a held-out test of it.

    .venv/Scripts/python.exe scripts/phase16a_legs.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from overstride import legs as L  # noqa: E402

DATA = REPO / "data/athleticspose/data/AthleticsPoseDataset"
DET, GT = DATA / "det_markers2d_by_cam_coco", DATA / "gt_markers2d_by_cam"
SIDE_ON_MAX, BAD, GOOD, SWAP = 0.28, 0.35, 0.15, 0.20    # trunk lengths
ANK = [L.LEGS["l"][2], L.LEGS["r"][2]]


def dist(a, b):
    return np.linalg.norm(a - b, axis=-1)


def main() -> int:
    if not DET.exists():
        raise SystemExit(f"missing {DET}")
    out = {"what": __doc__.split("\n")[0], "role": "tune set; limits chosen here",
           "limits": {k: getattr(L, k) for k in (
               "BACKWARD_KNEE_DEG", "SHANK_LONG", "SHANK_SHORT",
               "ANKLES_TOGETHER", "LOCAL_S")},
           "frame_definitions_in_trunk_lengths": {
               "bad": f"worst ankle error > {BAD}", "good": f"< {GOOD}",
               "swap": f"bad, but < {SWAP} once left and right are exchanged"},
           "by_fps": {}}
    for step in (1, 2, 4):
        c = dict.fromkeys(("clips", "frames", "swap", "swap_flagged",
                           "other_bad", "other_bad_flagged", "good",
                           "good_flagged", "true_joints_flagged"), 0)
        subjects = set()
        for act in ("running", "sprint"):
            for f in sorted((DET / act).rglob("*.npy")):
                g = GT / f.relative_to(DET)
                if not g.exists():
                    continue
                d, t = np.load(f)[::step], np.load(g)[::step]
                n = min(len(d), len(t))
                d, t = d[:n, :, :2].astype(float), t[:n, :, :2].astype(float)
                if n < 60 / step or not np.isfinite(t).all():
                    continue
                trunk = dist(t[:, 8], t[:, 0])
                if np.median(dist(t[:, 1], t[:, 4]) / trunk) > SIDE_ON_MAX:
                    continue
                T = np.median(trunk)
                e = dist(d[:, ANK], t[:, ANK]).max(1) / T
                ex = dist(d[:, ANK[::-1]], t[:, ANK]).max(1) / T
                det = np.abs(d).sum((1, 2)) > 0
                flag = np.logical_or(*L.leg_errors(d, det, 100 / step))
                truth = np.logical_or(*L.leg_errors(t, np.ones(n, bool),
                                                    100 / step))
                swap = (e > BAD) & (ex < SWAP)
                other, good = (e > BAD) & ~swap, e < GOOD
                subjects.add(f.relative_to(DET).parts[1])
                for k, v in (("clips", 1), ("frames", n), ("swap", swap.sum()),
                             ("swap_flagged", (swap & flag).sum()),
                             ("other_bad", other.sum()),
                             ("other_bad_flagged", (other & flag).sum()),
                             ("good", good.sum()),
                             ("good_flagged", (good & flag).sum()),
                             ("true_joints_flagged", truth.sum())):
                    c[k] += int(v)
        c["subjects"] = len(subjects)
        out["by_fps"][f"{100 / step:g}"] = c
        print(f"{100 / step:g} fps", c)
    p = REPO / "results" / "phase16a_legs.json"
    p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("wrote", p.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
