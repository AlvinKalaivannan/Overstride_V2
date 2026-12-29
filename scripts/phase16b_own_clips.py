"""Phase 16B, second part: how much of the project's own phone footage is read.

There is no motion capture behind these clips, so NO ERROR FIGURE is possible
and none is computed. This counts the frames in which the tool found the runner
and could tell the legs apart, on saved whole-frame detections.

The footage is private and stays out of the repo: only durations and shares are
written. A downloaded stock clip (a beach run) is left out because it is not the
project's own footage. Clips the tool refuses are kept in.

Run: .venv/Scripts/python.exe scripts/phase16b_own_clips.py DETECTIONS_DIR RATES
     (one CLIP_STRETCH_full.npz per stretch, with `kp` in H36M-17 order;
     RATES is JSON, {"CLIP": fps})
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from overstride.checks import (check_legs, check_length,  # noqa: E402
                               estimate_view_ratio)
from overstride.legs import leg_errors  # noqa: E402

OUT = REPO / "results" / "phase16b_own_clips.json"


def main() -> int:
    src, rates = Path(sys.argv[1]), json.loads(sys.argv[2])
    rows = []
    for f in sorted(src.glob("*_full.npz")):
        name = f.stem.removesuffix("_full")
        if name.split("_")[0] not in rates:
            continue
        kp, fps = np.load(f)["kp"], rates[name.split("_")[0]]
        det = np.abs(kp[..., :2]).sum((1, 2)) > 0
        joint, side = leg_errors(kp, det, fps)
        rows.append({"clip": name, "seconds": round(len(kp) / fps, 2),
                     "fps": round(fps), "frames": len(kp),
                     "runner_found": round(float(det.mean()), 3),
                     "unusable": round(float((~det | joint | side).mean()), 3),
                     "leg_misplaced": int(joint.sum()),
                     "legs_swapped": int(side.sum()),
                     "view_ratio": round(float(estimate_view_ratio(kp)), 3),
                     "length_check": check_length(len(kp), fps).status,
                     "leg_check": check_legs(kp, det, fps).status})
        print(rows[-1])
    n = sum(r["frames"] for r in rows)
    out = {"what": "Share of frames the tool can read on the project's own "
                   "iPhone clips. No reference exists: not an accuracy.",
           "stretches": len(rows), "frames": n,
           "runner_found": round(sum(r["runner_found"] * r["frames"]
                                     for r in rows) / n, 3),
           "unusable_pooled": round(sum(r["unusable"] * r["frames"]
                                        for r in rows) / n, 3),
           "rows": rows}
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print({k: v for k, v in out.items() if k != "rows"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
