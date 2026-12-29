"""The annotated clip: skeleton, two angles per leg, and the knee trace.

Only a clip that passed the checks reaches this module. Excluded frames are
shown without a skeleton and without an angle, and say so. Every figure drawn
is from `AnalysisResult.angles`; the error beside it is the sealed-test figure
from the budget, which was not measured on phone video, and the caption says so.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from overstride.strides import display

FONT = cv2.FONT_HERSHEY_SIMPLEX
COLOURS = {"l": (70, 70, 255), "r": (90, 220, 70)}          # BGR: red, green
LIMBS = {"l": ((0, 4, 5, 6), (8, 11, 12, 13)),
         "r": ((0, 1, 2, 3), (8, 14, 15, 16))}
MIN_SHORT_SIDE = 1080      # small clips are enlarged for drawing only
SPINE = (235, 235, 235)
SIDE_NAME = {"l": "Left", "r": "Right"}
SHOWN = (("knee_from_segments", "Knee flexion"), ("thigh", "Thigh incline"))


def scale_keypoints(kp2d, from_height: int, to_height: int) -> np.ndarray:
    """Move keypoints from the detector's resized frame to the shown frame."""
    out = np.array(kp2d, dtype=float, copy=True)
    out[:, :, :2] *= float(to_height) / float(from_height)
    return out


def _dashed(img, a, b, colour, width: int, dash: float) -> None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    length = float(np.hypot(*(b - a)))
    if length < 1:
        return
    step = (b - a) / length
    for d in np.arange(0.0, length, 2 * dash):
        p, q = a + step * d, a + step * min(d + dash, length)
        cv2.line(img, tuple(int(round(v)) for v in p),
                 tuple(int(round(v)) for v in q), colour, width, cv2.LINE_AA)


def _skeleton(img, kp, s: float, near_side: str = "r") -> None:
    """Left side dashed red, right side solid green, nearer side on top.

    The dash carries the side as well as the colour does, so it reads without
    telling red from green. Face joints are left out: nothing uses them.
    """
    pts = [tuple(int(round(v)) for v in p[:2]) for p in kp]
    width = max(2, round(5 * s))
    cv2.line(img, pts[0], pts[8], SPINE, max(1, round(3 * s)), cv2.LINE_AA)
    far = "l" if near_side == "r" else "r"
    for side in (far, near_side):
        for chain in LIMBS[side]:
            for a, b in zip(chain[:-1], chain[1:]):
                if side == "l":
                    _dashed(img, pts[a], pts[b], COLOURS[side], width, 13 * s)
                else:
                    cv2.line(img, pts[a], pts[b], COLOURS[side], width,
                             cv2.LINE_AA)
            for k in chain:
                if k in (0, 8):
                    continue
                r = max(3, round(8 * s))
                cv2.circle(img, pts[k], r, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(img, pts[k], r, COLOURS[side],
                           max(1, round(3 * s)), cv2.LINE_AA)


def _strip_height(h: int, w: int) -> int:
    return int(round(230 * min(h, w) / 1080.0)) // 2 * 2


def _shade(img, x0, y0, x1, y1) -> None:
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi * 0.35).astype(np.uint8)


def annotate(frame, i: int, result, kp, budget, measured_camera=False,
             refused=False):
    """One annotated copy of `frame`. `kp` is already in its coordinates.

    A refused clip shows what the detector drew, wrong frames marked, and no
    angle: it is there to show WHY, not to be read.
    """
    img = np.ascontiguousarray(frame).copy()
    h, w = img.shape[:2]
    s = min(h, w) / 1080.0
    ok = bool(result.usable[i])

    def text(t, x, y, size=0.8, colour=(255, 255, 255)):
        cv2.putText(img, t, (int(x), int(y)), FONT, size * s, colour,
                    max(1, round(2 * s)), cv2.LINE_AA)

    if ok or (refused and result.detected[i]):
        _skeleton(img, kp[i], s, result.near_side)
    if refused:
        m = 24 * s
        _shade(img, int(m), int(m), min(w, int(m + 700 * s)), int(m + 105 * s))
        text("CLIP REFUSED: no angles reported", 2 * m, m + 42 * s)
        text(f"t = {i / result.fps:.2f} s"
             + ("" if ok else "   this frame is misread"), 2 * m, m + 84 * s,
             0.7, (255, 255, 255) if ok else (90, 200, 255))
        return img

    quotes = {(q.quantity, q.side): q for q in
              budget.quotes(near_side=result.near_side, fps=result.fps)}
    m, row = 24 * s, 40 * s
    _shade(img, int(m), int(m), min(w, int(m + 700 * s)), int(m + 6.4 * row))
    y = m + row
    for q, label in SHOWN:
        for side in ("l", "r"):
            v = float(display(result.series(side, q), q)[i])
            value = f"{v:4.0f} deg" if np.isfinite(v) else "excluded"
            cell = quotes[(q, side)].cell
            err = f"(lab error {cell.value:.1f})" if cell else ""
            text(f"{SIDE_NAME[side]} {label.lower()}", 2 * m, y,
                 colour=COLOURS[side])
            text(value, 2 * m + 350 * s, y)
            text(err, 2 * m + 490 * s, y, 0.55, (200, 200, 200))
            y += row
    text(f"t = {i / result.fps:.2f} s" + ("" if ok else "   FRAME EXCLUDED"),
         2 * m, y, 0.7)
    y += row
    text("Error measured on lab video." if measured_camera else
         "Error on phone video: UNMEASURED", 2 * m, y, 0.7)

    # the knee trace so far, on a strip BELOW the picture so it hides no foot
    strip = _strip_height(h, w)
    img = np.vstack([img, np.full((strip, w, 3), 24, np.uint8)])
    x0, x1, y0, y1 = int(m), int(w - m), h, int(h + strip - 10 * s)
    text("Knee flexion (deg)", x0 + m, y0 + 34 * s, 0.7)
    tr = {sd: np.asarray(display(result.series(sd, SHOWN[0][0]), SHOWN[0][0]),
                         float) for sd in ("l", "r")}
    vals = np.concatenate(list(tr.values()))
    vals = vals[np.isfinite(vals)]
    if vals.size:
        lo, hi = float(vals.min()), float(max(vals.max(), vals.min() + 1))
        n = max(result.n_frames - 1, 1)
        left, top, bot = x0 + 90 * s, y0 + 52 * s, y1 - 18 * s
        text(f"{hi:.0f}", x0 + 18 * s, top + 10 * s, 0.6)
        text(f"{lo:.0f}", x0 + 18 * s, bot, 0.6)
        for sd, arr in tr.items():
            prev = None
            for j in range(i + 1):
                if not np.isfinite(arr[j]):
                    prev = None
                    continue
                p = (int(left + (x1 - m - left) * j / n),
                     int(bot - (bot - top) * (arr[j] - lo) / (hi - lo)))
                if prev:
                    cv2.line(img, prev, p, COLOURS[sd], max(1, round(3 * s)),
                             cv2.LINE_AA)
                prev = p
    return img


def write_video(path, frames, result, budget, measured_camera=False,
                slow: float = 1.0, refused: bool = False) -> Path:
    """Write the annotated clip. H.264 through ffmpeg if present, else mp4v."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fh, fw = frames[0].shape[:2]
    up = max(1.0, MIN_SHORT_SIDE / min(fh, fw))
    h, w = (int(round(d * up)) // 2 * 2 for d in (fh, fw))  # H.264 needs even
    fps = result.fps / slow
    out_h = h if refused else h + _strip_height(h, w)
    kp = scale_keypoints(result.kp2d, result.height, h)
    imgs = (annotate(cv2.resize(f, (w, h), interpolation=cv2.INTER_CUBIC)
                     if (h, w) != (fh, fw) else f,
                     i, result, kp, budget, measured_camera, refused)
            for i, f in enumerate(frames))
    exe = shutil.which("ffmpeg")
    if exe:
        p = subprocess.Popen(
            [exe, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{w}x{out_h}", "-r", f"{fps:.6f}", "-i", "-", "-an",
             "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE)
        for img in imgs:
            p.stdin.write(np.ascontiguousarray(img).tobytes())
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError("ffmpeg could not write the annotated video")
        return path
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                          (w, out_h))
    if not out.isOpened():
        raise RuntimeError(f"cannot write {path}")
    for img in imgs:
        out.write(img)
    out.release()
    return path
