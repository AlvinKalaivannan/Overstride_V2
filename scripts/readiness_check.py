"""Pre-filming readiness check: the full CLI on synthetic phone-like clips.

For each clip from `scripts/phone_clips.py` this records what the FILE is
(ffprobe: codec, coded size, rotation flag, nominal and average rate, frame
timestamps) and then runs `scripts/overstride_analyze.py`'s own `main()`
twice:

  real      the shipped Keypoint R-CNN. On a rendered figure it may not find
            a person -- that is a fact about the art, recorded as found.
  stand-in  `phone_clips.marker_detect`, which reads the joints from the
            pixels of exactly the frames the CLI decoded, rotated and resized.
            Everything downstream -- checks, lifter, strides, report -- is
            the shipped code.

No dataset frame or value is involved anywhere.

    .venv/Scripts/python.exe scripts/readiness_check.py CLIP_DIR [--modes real,stand-in]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts"),
                str(REPO / "data" / "athleticspose" / "repo")]


def ffprobe(path: Path) -> dict:
    exe = shutil.which("ffprobe")
    if not exe:
        return {"error": "ffprobe not on PATH"}
    q = subprocess.run(
        [exe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames"
         ":stream_side_data=rotation", "-of", "json", str(path)],
        capture_output=True, text=True)
    st = json.loads(q.stdout)["streams"][0]
    t = subprocess.run(
        [exe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "frame=pts_time", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True).stdout.split()
    ts = np.array(sorted(float(x.strip(",")) for x in t
                         if x.strip(",").strip()))
    dt = np.diff(ts)
    rot = next((sd.get("rotation") for sd in st.get("side_data_list", [])
                if "rotation" in sd), None)
    return {"codec": st.get("codec_name"),
            "coded": f"{st.get('width')}x{st.get('height')}",
            "rotation_flag": rot,
            "r_frame_rate": st.get("r_frame_rate"),
            "avg_frame_rate": st.get("avg_frame_rate"),
            "n_frames": int(ts.size),
            "true_mean_fps": round(float((ts.size - 1) / (ts[-1] - ts[0])), 3),
            "dt_ms_min_median_max": [round(float(dt.min()) * 1e3, 2),
                                     round(float(np.median(dt)) * 1e3, 2),
                                     round(float(dt.max()) * 1e3, 2)]}


def run_cli(clip: Path, out: Path, stand_in: bool) -> dict:
    import overstride_analyze as cli
    import video_kinematics
    from phone_clips import marker_detect

    real = video_kinematics.detect_coco17
    if stand_in:
        video_kinematics.detect_coco17 = marker_detect
    buf = io.StringIO()
    t0 = time.perf_counter()
    try:
        with contextlib.redirect_stdout(buf):
            code = cli.main([str(clip), "--near-side", "left",
                             "--out", str(out)])
    except SystemExit as e:                      # the CLI's own refusals
        code = f"SystemExit({e.code})"
    finally:
        video_kinematics.detect_coco17 = real
    text = buf.getvalue()
    return {"exit": code, "seconds": round(time.perf_counter() - t0, 1),
            "report": str(out) if out.exists() else None,
            "log": [ln for ln in text.splitlines() if ln.strip()]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("clip_dir", type=Path)
    ap.add_argument("--modes", default="real,stand-in")
    ap.add_argument("--only", default=None)
    args = ap.parse_args(argv)
    clips = sorted(args.clip_dir.glob("*.mp4"))
    if args.only:
        clips = [c for c in clips if c.name[0] in args.only.split(",")]
    out = {}
    for c in clips:
        row = {"file": ffprobe(c)}
        for mode in args.modes.split(","):
            rep = args.clip_dir / f"report_{c.stem}_{mode}.html"
            rep.unlink(missing_ok=True)
            row[mode] = run_cli(c, rep, stand_in=(mode == "stand-in"))
            print(f"{c.name} [{mode}] exit={row[mode]['exit']} "
                  f"{row[mode]['seconds']} s", flush=True)
        out[c.name] = row
    dest = args.clip_dir / "readiness.json"
    prev = json.loads(dest.read_text()) if dest.exists() else {}
    prev.update(out)
    dest.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
