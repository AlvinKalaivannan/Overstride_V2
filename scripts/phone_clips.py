"""Synthetic phone-like clips for the pre-filming readiness check.

**Every pixel is generated here. No frame, value or texture comes from any
dataset.** The kinematics are `synthetic_clip.skeleton` (procedural forward
kinematics, known angles); the body is drawn as filled limbs over a generated
backdrop, because the real detector has to find a person in it -- a 7 px stick
figure is not a person to Keypoint R-CNN.

Five clips, each mimicking one property phone footage has and lab footage
does not:

    a  1920x1080, 60 fps, H.264 .mp4, landscape
    b  the same scene held in PORTRAIT: stored 1920x1080 with a display-matrix
       rotation flag, upright only if the decoder honours the flag
    c  30 fps
    d  variable frame rate: jittered timestamps plus a stretch at half rate,
       as phones do in low light; each frame is drawn at its own timestamp
    e  a static camera the runner enters and leaves

    .venv/Scripts/python.exe scripts/phone_clips.py OUT_DIR [--only a,b]

Needs `ffmpeg` on PATH (H.264, the rotation flag and VFR timestamps cannot be
written through OpenCV's VideoWriter).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from synthetic_clip import H36M, skeleton  # noqa: E402

# limb widths as a fraction of the drawn body height
# (roughly human side-view proportions; thinner limbs score below the
# detector's 0.5 person threshold)
WIDTH = {"thigh": 0.095, "shank": 0.066, "upper_arm": 0.052, "forearm": 0.042,
         "torso": 0.17, "neck": 0.05}
# Desaturated on purpose (HSV saturation < 0.4) so that nothing on the body
# or the backdrop can be mistaken for a joint marker, which are fully saturated.
SKIN = (120, 150, 196)            # BGR
SHIRT = (128, 112, 96)
SHORTS = (52, 48, 46)
SHOE = (70, 70, 96)

# ---- joint markers, for the pixel-based stand-in detector ---------------
# One small dot per COCO-17 joint, coded by hue (9 values, 40 deg apart) and
# brightness (2 levels), drawn on top of the body. `marker_detect` reads them
# back from whatever frames the CLI hands its detector -- after decoding,
# rotation and resizing -- so a sideways or mis-scaled frame still shows up.
COCO = ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder",
        "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip",
        "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle")
MARKER_CODES = [(20 * (i % 9), 255 if i < 9 else 150) for i in range(17)]
MARKER_R = 0.014                  # radius, fraction of drawn body height
SIDE_SHADE = {"near": 1.0, "far": 0.72}
# a livelier run than the example report's default: knee to 95 deg, thigh
# -20 to 44 deg, elbows bent -- running as a photo-trained detector knows it
RUN_GAIT = {"thigh_mean": 12.0, "thigh_amp": 32.0, "knee_mean": 50.0,
            "knee_amp": 45.0, "elbow_deg": 85.0}


def _bg(w: int, h: int, offset_px: float, rng) -> np.ndarray:
    """A wall, a floor and a lane line. Texture moves with the camera pan."""
    img = np.empty((h, w, 3), np.uint8)
    horizon = int(0.70 * h)
    ramp = np.linspace(205, 180, horizon)[:, None]
    img[:horizon] = np.stack([ramp + 8, ramp + 4, ramp], -1).astype(np.uint8)
    img[horizon:] = (118, 132, 140)
    # vertical wall panels and floor marks scroll with the pan
    step = max(w // 8, 60)
    for x in range(-step, w + step, step):
        xx = int(x - offset_px % step)
        cv2.line(img, (xx, 0), (xx, horizon), (170, 172, 176), 3)
        cv2.line(img, (xx, horizon + int(0.12 * h)),
                 (xx + step // 3, horizon + int(0.12 * h)), (220, 220, 220), 4)
    noise = rng.normal(0, 4, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def _capsule(img, a, b, width, colour):
    """A limb drawn as a lit cylinder: a dark rim, then lighter concentric
    strokes offset toward the light, so it reads as round rather than flat."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = b - a
    n = np.array([-d[1], d[0]]) / (np.hypot(*d) + 1e-9)   # across the limb
    light = n if n @ np.array([-0.6, -0.8]) > 0 else -n    # toward upper left
    steps = 7
    for i in range(steps):
        f = 1.0 - i / steps                                 # width fraction
        k = 0.55 + 0.6 * (i / (steps - 1)) ** 0.8           # brightness
        off = light * width * 0.18 * (i / steps)
        w = max(int(width * f), 2)
        c = tuple(int(min(255, ch * k)) for ch in colour)
        pa = tuple(int(v) for v in np.round(a + off))
        pb = tuple(int(v) for v in np.round(b + off))
        cv2.line(img, pa, pb, c, w, cv2.LINE_AA)
        cv2.circle(img, pa, max(w // 2, 1), c, -1, cv2.LINE_AA)
        cv2.circle(img, pb, max(w // 2, 1), c, -1, cv2.LINE_AA)


def _shade(colour, k):
    return tuple(int(c * k) for c in colour)


def draw_body(img, p, body_h):
    """Far limbs first, then trunk, then near limbs, so occlusion is right.
    The left side is the near side (`synthetic_clip.NEAR_SIDE`)."""
    J = H36M

    def limbs(side, k):
        hip, knee, ank = (p[J[f"{side}_{n}"]] for n in ("hip", "knee", "ankle"))
        sh, el, wr = (p[J[f"{side}_{n}"]] for n in
                      ("shoulder", "elbow", "wrist"))
        _capsule(img, sh, el, WIDTH["upper_arm"] * body_h, _shade(SHIRT, k))
        _capsule(img, el, wr, WIDTH["forearm"] * body_h, _shade(SKIN, k))
        _capsule(img, hip, knee, WIDTH["thigh"] * body_h, _shade(SKIN, k))
        # shorts over the upper third of the thigh
        _capsule(img, hip, hip + 0.4 * (knee - hip), WIDTH["thigh"] * body_h
                 * 1.15, _shade(SHORTS, k))
        _capsule(img, knee, ank, WIDTH["shank"] * body_h, _shade(SKIN, k))
        # a shoe: a short capsule forward of the ankle
        fwd = np.array([-1.0, 0.0])          # the runner travels leftward
        _capsule(img, ank, ank + fwd * 0.07 * body_h + [0, 0.012 * body_h],
                 WIDTH["shank"] * body_h * 0.9, _shade(SHOE, k))

    limbs("r", SIDE_SHADE["far"])
    pelvis, thorax = p[J["pelvis"]], p[J["thorax"]]
    # a torso that tapers from chest to waist, plus a hip mass under it
    _capsule(img, pelvis + 0.35 * (thorax - pelvis), thorax,
             WIDTH["torso"] * body_h * 1.05, SHIRT)
    _capsule(img, pelvis, pelvis + 0.5 * (thorax - pelvis),
             WIDTH["torso"] * body_h * 0.92, SHIRT)
    _capsule(img, pelvis + [0, 0.01 * body_h], pelvis - [0, 0.04 * body_h],
             WIDTH["torso"] * body_h * 0.95, SHORTS)
    _capsule(img, thorax, p[J["neck"]], WIDTH["neck"] * body_h, SKIN)
    head = p[J["head"]]

    def pt(v):
        return tuple(int(x) for x in np.round(v))

    r = 0.068 * body_h
    # a head in left profile: skull, hair at the back, nose, ear, eye
    _capsule(img, head + [0.004 * body_h, -0.005 * body_h],
             head + [-0.006 * body_h, 0.02 * body_h], 2 * r, SKIN)
    cv2.ellipse(img, pt(head + [0.012 * body_h, -0.018 * body_h]),
                (int(0.95 * r), int(0.75 * r)), 0, 160, 380, (40, 40, 52), -1,
                cv2.LINE_AA)
    nose = np.array([[-0.95 * r, -0.05 * r], [-1.25 * r, 0.25 * r],
                     [-0.9 * r, 0.32 * r]]) + head
    cv2.fillPoly(img, [nose.round().astype(np.int32)], _shade(SKIN, 0.9),
                 cv2.LINE_AA)
    cv2.ellipse(img, pt(head + [0.15 * r, 0.05 * r]), (int(0.18 * r),
                int(0.28 * r)), 0, 0, 360, _shade(SKIN, 0.75), -1, cv2.LINE_AA)
    cv2.circle(img, pt(head + [-0.6 * r, -0.08 * r]), max(int(0.1 * r), 1),
               (30, 30, 30), -1, cv2.LINE_AA)
    limbs("l", SIDE_SHADE["near"])
    cv2.circle(img, pt(p[J["l_wrist"]]), int(0.03 * body_h), SKIN, -1,
               cv2.LINE_AA)
    return {"nose": head + [-1.15 * r, 0.2 * r],
            "l_eye": head + [-0.6 * r, -0.08 * r],
            "r_eye": head + [-0.5 * r, -0.16 * r],
            "l_ear": head + [0.15 * r, 0.05 * r],
            "r_ear": head + [0.3 * r, -0.02 * r],
            **{f"{sd}_{j}": p[J[f"{sd}_{j}"]] for sd in ("l", "r")
               for j in ("shoulder", "elbow", "wrist", "hip", "knee",
                         "ankle")}}


def draw_markers(img, coco_pts: dict, body_h: float) -> None:
    r = max(int(MARKER_R * body_h), 4)
    for i, name in enumerate(COCO):
        hue, val = MARKER_CODES[i]
        bgr = cv2.cvtColor(np.uint8([[[hue, 255, val]]]),
                           cv2.COLOR_HSV2BGR)[0, 0]
        c = tuple(int(v) for v in np.round(coco_pts[name]))
        cv2.circle(img, c, r, tuple(int(v) for v in bgr), -1, cv2.LINE_AA)


def marker_detect(frames, crop: bool = True, model=None):
    """A stand-in for `video_kinematics.detect_coco17`: same signature, same
    return shape, keypoints read from the joint markers' PIXELS.

    Used only by the readiness harness, on clips this file generated. It is
    not a pose estimator and is never used on real footage.
    """
    kp = np.zeros((len(frames), 17, 3))
    found = np.zeros(len(frames), bool)
    for f, img in enumerate(frames):
        hsv = cv2.cvtColor(np.asarray(img), cv2.COLOR_BGR2HSV)
        h, s_, v = (hsv[..., k].astype(int) for k in range(3))
        sat = s_ > 150
        for i in range(17):
            hue, val = MARKER_CODES[i]
            dh = np.minimum(np.abs(h - hue), 180 - np.abs(h - hue))
            vband = (v > 205) if val == 255 else ((v > 95) & (v <= 205))
            mask = (sat & (dh <= 7) & vband).astype(np.uint8)
            n, _lab, stats, cents = cv2.connectedComponentsWithStats(mask)
            if n <= 1:
                continue
            big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            if stats[big, cv2.CC_STAT_AREA] < 4:
                continue
            kp[f, i, :2] = cents[big]
            kp[f, i, 2] = 0.9
        found[f] = (kp[f, :, 2] > 0).sum() >= 13
        if not found[f]:
            kp[f] = 0.0
    h0, w0 = np.asarray(frames[0]).shape[:2]
    meta = {"frames_with_person": int(found.sum()), "frames_crowded": 0,
            "frames_on_crop": 0, "full_frame_redetections": 0,
            "detector_min_size": int(min(h0, w0)),
            "stand_in": "marker_detect (pixel markers, readiness harness)"}
    return kp, meta


def render(t: np.ndarray, w: int, h: int, *, pan: bool, seed: int = 0,
           enter_exit: bool = False) -> list[np.ndarray]:
    """Render the runner at times `t` (seconds) into w x h frames.

    `pan=True`: the camera follows the runner, as a hand-held phone would.
    `enter_exit=True`: a static camera; the runner enters right, leaves left.
    """
    rng = np.random.default_rng(seed)
    # forward kinematics sampled at the requested (possibly uneven) times
    fps_hi = 600.0
    n_hi = int(np.ceil(t.max() * fps_hi)) + 2
    kp_hi = skeleton(n_hi, fps_hi, period=0.72, speed_mm_s=0.0, gait=RUN_GAIT)
    idx = np.clip(np.round(t * fps_hi).astype(int), 0, n_hi - 1)
    kp = kp_hi[idx]                                    # (T, 17, 3), mm

    body_mm = 1750.0
    body_h = (0.62 if h <= w else 0.42) * h            # drawn height, px
    s = body_h / body_mm
    speed_mm_s = 3000.0                                # jogging, ~3 m/s
    out = []
    for f, ti in enumerate(t):
        if enter_exit:
            dur = float(t.max())
            # runner crosses from x = 1.25 w to -0.25 w over the middle 60%
            x0 = w * (1.25 - 1.5 * (ti - 0.2 * dur) / (0.6 * dur))
            offset = 0.0
        else:
            x0 = 0.5 * w
            offset = speed_mm_s * ti * s
        img = _bg(w, h, offset, rng)
        p = np.empty((17, 2))
        p[:, 0] = x0 + s * kp[f, :, 0]
        p[:, 1] = 0.70 * h + 0.04 * h - s * (kp_hi[:, :, 1].max()
                                             - kp[f, :, 1]) - 0.01 * h
        # a soft contact shadow under the runner
        gy = int(0.73 * h)
        cv2.ellipse(img, (int(p[0, 0]), gy), (int(0.16 * body_h),
                    int(0.02 * body_h)), 0, 0, 360, (96, 106, 112), -1,
                    cv2.LINE_AA)
        draw_markers(img, draw_body(img, p, body_h), body_h)
        out.append(img)
    return out


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise SystemExit("ffmpeg is not on PATH")
    return exe


def write_cfr(frames, fps: float, path: Path, rotation: int | None = None):
    """H.264 yuv420p, as phones write it. `rotation`: the display-matrix
    rotation in degrees counter-clockwise (a portrait phone writes -90).

    The flag is attached in a SECOND, stream-copy pass: given it on the input
    of a transcode, ffmpeg auto-rotates the pixels and drops the flag, which
    produces an ordinary portrait file and tests nothing.
    """
    h, w = frames[0].shape[:2]
    enc = path if rotation is None else path.with_suffix(".norot.mp4")
    cmd = [_ffmpeg(), "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
           "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           str(enc)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fr in frames:
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise SystemExit(f"ffmpeg failed writing {enc}")
    if rotation is not None:
        q = subprocess.run([_ffmpeg(), "-y", "-loglevel", "error",
                            "-display_rotation", str(rotation), "-i", str(enc),
                            "-c", "copy", "-movflags", "+faststart",
                            str(path)])
        enc.unlink(missing_ok=True)
        if q.returncode != 0:
            raise SystemExit(f"ffmpeg failed flagging {path}")


# Variable frame rate, as a phone writes it: 60 fps nominal, a stretch at
# 30 fps (low light), and +/-0.5 ms jitter. Timestamps are a function of the
# frame index N alone, so the SAME formula renders each frame at its own time
# (`vfr_times`) and rewrites the packet timestamps (`write_vfr`, via ffmpeg's
# `setts` filter). Ticks of a 90 kHz clock.
VFR_SLOW = (240, 285)             # frames N in [a, b) are 1/30 s apart
VFR_TICK = 90000


def _vfr_expr() -> str:
    a, b = VFR_SLOW
    base = (f"if(lt(N,{a}),N*1500,if(lt(N,{b}),{a}*1500+(N-{a})*3000,"
            f"{a}*1500+({b}-{a})*3000+(N-{b})*1500))")
    return f"{base}+45*sin(N*2.3)"


def vfr_times(duration: float) -> np.ndarray:
    """Seconds, per frame, by the same formula as `_vfr_expr`."""
    a, b = VFR_SLOW
    out, n = [], 0
    while True:
        base = (n * 1500 if n < a else
                a * 1500 + (n - a) * 3000 if n < b else
                a * 1500 + (b - a) * 3000 + (n - b) * 1500)
        t = (base + 45 * np.sin(n * 2.3)) / VFR_TICK
        if t >= duration:
            return np.asarray(out)
        out.append(t)
        n += 1


def write_vfr(frames, t: np.ndarray, path: Path):
    """One pass: `settb` to a 90 kHz clock, then `setpts` to `_vfr_expr`
    (= `t`), and `-fps_mode passthrough` so ffmpeg keeps those timestamps
    instead of resampling to a constant rate."""
    h, w = frames[0].shape[:2]
    # commas separate filters in a filtergraph, so escape the expression's
    expr = _vfr_expr().replace(",", "\\,")
    vf = f"settb=1/{VFR_TICK},setpts={expr}"
    cmd = [_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "60", "-i", "-",
           "-vf", vf, "-fps_mode", "passthrough", "-c:v", "libx264",
           "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-video_track_timescale", str(VFR_TICK), "-movflags", "+faststart",
           str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fr in frames:
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise SystemExit(f"ffmpeg failed writing {path}")


CLIPS = {
    "a": dict(name="a_1080p60_landscape.mp4", fps=60.0, w=1920, h=1080),
    "b": dict(name="b_1080p60_portrait_flag.mp4", fps=60.0, w=1080, h=1920,
              rotation=-90),
    "c": dict(name="c_1080p30_landscape.mp4", fps=30.0, w=1920, h=1080),
    "d": dict(name="d_1080p_vfr.mp4", fps=None, w=1920, h=1080),
    "e": dict(name="e_1080p60_enter_exit.mp4", fps=60.0, w=1920, h=1080,
              enter_exit=True),
}
DURATION_S = 12.0


def make(key: str, out_dir: Path, duration: float = DURATION_S) -> Path:
    spec = CLIPS[key]
    path = out_dir / spec["name"]
    if spec["fps"] is None:
        t = vfr_times(duration)
        write_vfr(render(t, spec["w"], spec["h"], pan=True), t, path)
    else:
        t = np.arange(int(duration * spec["fps"])) / spec["fps"]
        frames = render(t, spec["w"], spec["h"], pan=not spec.get("enter_exit"),
                        enter_exit=bool(spec.get("enter_exit")))
        if spec.get("rotation") is not None:
            # a portrait phone stores the sensor's landscape frame and flags
            # the rotation: rotate the upright portrait scene INTO storage
            frames = [cv2.rotate(f, cv2.ROTATE_90_COUNTERCLOCKWISE)
                      for f in frames]
        write_cfr(frames, spec["fps"], path, rotation=spec.get("rotation"))
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--only", default="a,b,c,d,e")
    ap.add_argument("--duration", type=float, default=DURATION_S)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for k in args.only.split(","):
        p = make(k.strip(), args.out_dir, args.duration)
        print(json.dumps({"clip": k, "path": str(p),
                          "bytes": p.stat().st_size}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
