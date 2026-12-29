"""Phase 16A: what whole-frame detection does to the lab error figures.

The sealed test detected on a crop that tracks the runner. torchvision enlarges
that crop back to the working resolution, and on close phone footage the legs
were then lost. Whole-frame detection was chosen on phone clips, by the leg
check, BEFORE this script was run. This script reports what the change does to
the measured error. It selects nothing.

NOT a held-out test: these are the five sealed subjects, already spent. The
sealed result file is read and never written.

Run: .venv/Scripts/python.exe scripts/phase16a_fullframe.py
     (--subjects A B --part P.json runs a share; --merge P1.json P2.json joins)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import phase15_sealed_run as sealed  # noqa: E402
from phase12_scan import subject_bootstrap_ci  # noqa: E402

OUT = REPO / "results" / "phase16a_fullframe.json"
QUANTITIES = ("knee_from_segments", "thigh", "trunk")


def measure(subjects) -> dict:
    cropped = sealed.detect_coco17
    sealed.detect_coco17 = lambda frames, crop, model: cropped(
        frames, crop=False, model=model)
    model = sealed.load_model(sealed.CKPT_FOR["coco"], "base")
    if model is None:
        raise SystemExit("checkpoint missing")
    mats = {p.stem.split("_v3d_")[-1]: p
            for p in sorted(sealed.MOCAP.glob("F_v3d_*.mat"))}
    return {s: sealed.run_subject(model, s, mats[s]) for s in subjects}


def report(rows: dict) -> dict:
    if set(rows) != set(sealed.SEALED):
        raise SystemExit(f"need all of {sealed.SEALED}, have {sorted(rows)}")
    old = json.loads(sealed.OUT.read_text(encoding="utf-8"))
    pooled, paired = {}, {}
    for q in QUANTITIES:
        pooled[q], paired[q] = {}, {}
        for limb in ("near", "far"):
            p = sealed.pool(rows, "detected", q, limb)
            was = old["pooled"]["detected"][q][limb]["per_subject"]
            d = [p["per_subject"][s] - was[s] for s in sealed.SEALED]
            lo, hi = subject_bootstrap_ci(d)
            pooled[q][limb] = {k: p[k] for k in
                               ("mae", "ci95", "bias", "n_subjects")}
            paired[q][limb] = {"delta": float(np.mean(d)), "ci95": [lo, hi],
                               "subjects_worse": int(sum(x > 0 for x in d)),
                               "n_subjects": len(d)}
            print(f"  {q:<20}{limb:<5} {p['mae']:.3f} "
                  f"[{p['ci95'][0]:.3f}, {p['ci95'][1]:.3f}]   minus crop "
                  f"{np.mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    return {"what": "The five sealed MoVi subjects, re-run with whole-frame "
                    "detection. Nothing else in the pipeline changed.",
            "role": "NOT held-out: the subjects were already spent. The "
                    "setting was chosen on phone clips before this ran.",
            "pooled": {"detected": pooled},
            "paired_minus_crop": paired,
            "frames_detected": int(sum(r["n_frames_detected"]
                                       for r in rows.values())),
            "frames": int(sum(r["n_frames"] for r in rows.values()))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", default=list(sealed.SEALED))
    ap.add_argument("--part", type=Path)
    ap.add_argument("--merge", type=Path, nargs="+")
    args = ap.parse_args()
    if args.merge:
        rows = {}
        for p in args.merge:
            rows.update(json.loads(p.read_text(encoding="utf-8")))
    else:
        rows = measure(args.subjects)
    if args.part:
        args.part.write_text(json.dumps(rows), encoding="utf-8")
        return 0
    OUT.write_text(json.dumps(report(rows), indent=2), encoding="utf-8")
    print(f"wrote {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
