"""The side view: five poses, and both legs' angles over the same frames.

Drawn in the plane the angles are measured in (`sagittal_basis`), so the
picture and the numbers cannot disagree. Nothing here is drawn from image
pixels, and nothing is averaged: every pose is one real frame.
"""

from __future__ import annotations

import html
from dataclasses import dataclass

import numpy as np

from overstride.analyze import EST_UP
from overstride.budget import ROW_B_FPS, UNMEASURED
from overstride.legs import LEGS, PELVIS, THORAX
from overstride.strides import display, segment

N_POSES = 5
MAX_MOMENT_S = 1.0
MOVING_DEG = 30.0     # a knee that swings less than this is not running
SIDE_NAME = {"l": "left", "r": "right"}
SHOWN = (("knee_from_segments", "Knee flexion"),
         ("thigh", "Thigh inclination"))
W, H, PAD = 168.0, 214.0, 12.0


@dataclass(frozen=True)
class Moments:
    kind: str                    # "stride" | "moments" | "none"
    lo: int = 0
    hi: int = 0                  # inclusive
    frames: tuple = ()
    reason: str = ""


def choose_moments(result) -> Moments:
    """One real near-leg stride, or a run of consecutive usable frames."""
    ok = np.asarray(result.usable, bool)
    st = segment(result.angles, result.fps, detected=ok)
    if st.ok:
        near = st.used[result.near_side]
        typical = float(np.median([b - a for a, b in near]))
        clean = [(a, b) for a, b in near
                 if ok[a:b + 1].all() and b - a >= N_POSES]
        if clean:
            a, b = min(clean, key=lambda s: abs(s[1] - s[0] - typical))
            idx = tuple(int(round(a + f * (b - a)))
                        for f in (0.0, 0.2, 0.4, 0.6, 0.8))
            return Moments("stride", a, b, idx)
        why = "no stride was free of excluded frames"
    else:
        why = "strides could not be segmented reliably in this clip"
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    runs = list(zip(edges[::2], edges[1::2] - 1))
    if not runs or max(b - a + 1 for a, b in runs) < N_POSES:
        return Moments("none", reason=f"{why}, and no {N_POSES} usable frames "
                                      f"in a row exist to draw instead")
    knee = np.asarray(result.series(result.near_side, "knee_from_segments"))
    # a runner standing before the start gives the longest clean run of all
    moving = [(a, b) for a, b in runs if b - a + 1 >= N_POSES
              and np.ptp(knee[a:b + 1]) >= MOVING_DEG]
    a, b = max(moving or runs, key=lambda r: r[1] - r[0])
    span = int(round(MAX_MOMENT_S * result.fps))
    if b - a > span:
        a = a + (b - a - span) // 2
        b = a + span
    idx = tuple(int(round(v)) for v in np.linspace(a, b, N_POSES))
    return Moments("moments", int(a), int(b), idx, why)


def side_points(result, frames) -> dict:
    """joint index -> (n, 2) points: x forward, y up, the pelvis at (0, 0)."""
    from phase15d_segments import sagittal_basis
    kp = np.asarray(result.est3d, float)
    fwd, up = (v[list(frames)] for v in sagittal_basis(kp, EST_UP))
    kp = kp[list(frames)]
    rel = kp - kp[:, PELVIS:PELVIS + 1]
    want = [PELVIS, THORAX] + [j for c in LEGS.values() for j in c]
    return {j: np.stack([(rel[:, j] * fwd).sum(1), (rel[:, j] * up).sum(1)], 1)
            for j in want}


def _arc(cx, cy, r, a0, a1) -> str:
    """An arc from a0 to a1, degrees anterior of straight down."""
    def at(a):
        return (cx + r * np.sin(np.radians(a)), cy + r * np.cos(np.radians(a)))
    (x0, y0), (x1, y1) = at(a0), at(a1)
    return (f'M{x0:.1f} {y0:.1f} A{r:.1f} {r:.1f} 0 '
            f'{int(abs(a1 - a0) > 180)} {int(a1 < a0)} {x1:.1f} {y1:.1f}')


def _whole(v: float) -> str:
    return f"{int(round(v))}°".replace("-", "−")


def _clear_spot(joint, tries, width: float, bones) -> tuple:
    """The first offset whose label box no bone passes through."""
    f = np.linspace(0.0, 1.0, 60)[:, None]
    pts = np.concatenate([np.asarray(a) * (1 - f) + np.asarray(b) * f
                          for a, b in bones])
    best, fewest = None, None
    for dx, dy in tries:
        x, y = joint[0] + dx, joint[1] + dy
        inside = ((pts[:, 0] > x - 3) & (pts[:, 0] < x + width + 3)
                  & (pts[:, 1] > y - 12) & (pts[:, 1] < y + 3)).sum()
        fits = 0 <= x and x + width <= W
        if fits and inside == 0:
            return x, y
        if fits and (fewest is None or inside < fewest):
            best, fewest = (x, y), inside
    return best or (joint[0] + tries[0][0], joint[1] + tries[0][1])


def pose_svg(points: dict, i: int, near: str, knee: float, thigh: float,
             scale: float, origin: tuple, label: str) -> str:
    ox, oy = origin

    def P(j):
        x, y = points[j][i]
        return ox + scale * x, oy - scale * y

    def line(a, b, cls):
        return (f'<line class="{cls}" x1="{a[0]:.1f}" y1="{a[1]:.1f}" '
                f'x2="{b[0]:.1f}" y2="{b[1]:.1f}"/>')

    far = "r" if near == "l" else "l"
    body = [line(P(PELVIS), P(THORAX), "torso")]
    for side, limb in ((far, "far"), (near, "near")):
        root, k, a = (P(j) for j in LEGS[side])
        c = f"limb {limb} s{'lr'.index(side)}"
        dots = "".join(f'<circle class="joint {limb} s{"lr".index(side)}" '
                       f'cx="{p[0]:.1f}" cy="{p[1]:.1f}" '
                       f'r="{3.4 if limb == "near" else 2.2}"/>'
                       for p in (root, k, a))
        guides = ""
        if limb == "near":
            t = np.hypot(k[0] - root[0], k[1] - root[1])
            s = np.hypot(a[0] - k[0], a[1] - k[1])
            rad = np.radians(thigh)
            beyond = (k[0] + 0.62 * s * np.sin(rad), k[1] + 0.62 * s * np.cos(rad))
            guides = (line(root, (root[0], root[1] + 0.8 * t), "guide")
                      + line(k, beyond, "guide")
                      + f'<path class="arc" d="{_arc(*root, 0.55 * t, 0, thigh)}"/>'
                      + f'<path class="arc" d="'
                        f'{_arc(*k, 0.42 * s, thigh, thigh - knee)}"/>')
        body.append(guides + line(root, k, c) + line(k, a, c) + dots)
    root, k, _a = (P(j) for j in LEGS[near])
    bones = [(P(r), P(kn)) for r, kn, _ in LEGS.values()]
    bones += [(P(kn), P(an)) for _, kn, an in LEGS.values()]
    bones.append((P(PELVIS), P(THORAX)))
    for joint, value, tries in (
            (root, thigh, ((11, -3), (11, -12), (-38, -3))),
            (k, knee, ((10, 1), (10, -9), (10, 14), (28, 1), (-38, -4)))):
        text = _whole(value)
        x, y = _clear_spot(joint, tries, 7.6 * len(text), bones)
        body.append(f'<text class="deg" x="{x:.1f}" y="{y:.1f}">{text}</text>')
    return (f'<svg viewBox="0 0 {W:.0f} {H:.0f}" role="img" '
            f'aria-label="{html.escape(label)}">{"".join(body)}</svg>')


def _trace(result, m: Moments, quantity: str, label: str) -> str:
    w, h, left, right, top, bot = 430, 176, 38, 10, 20, 32
    near = result.near_side
    data = {s: display(result.series(s, quantity), quantity)[m.lo:m.hi + 1]
            for s in ("l", "r")}
    vals = np.concatenate(list(data.values()))
    vals = vals[np.isfinite(vals)]
    lo, hi = float(vals.min()), float(vals.max())
    pad = max(0.08 * (hi - lo), 1.0)
    lo, hi = lo - pad, hi + pad
    n = m.hi - m.lo

    def X(j):
        return left + (w - left - right) * j / n

    def Y(v):
        return top + (h - top - bot) * (hi - v) / (hi - lo)

    out = []
    for v in np.linspace(lo, hi, 4):
        out.append(f'<line class="grid" x1="{left}" y1="{Y(v):.1f}" '
                   f'x2="{w - right}" y2="{Y(v):.1f}"/>'
                   f'<text class="tick" x="{left - 5}" y="{Y(v) + 3:.1f}" '
                   f'text-anchor="end">{v:.0f}</text>')
    for k, f in enumerate(m.frames, start=1):
        x = X(f - m.lo)
        out.append(f'<line class="moment" data-frame="{f}" x1="{x:.1f}" '
                   f'y1="{top}" x2="{x:.1f}" y2="{h - bot}"/>'
                   f'<text class="tick" x="{x:.1f}" y="{top - 6}" '
                   f'text-anchor="middle">{k}</text>')
    for s in sorted(data, key=lambda s: s == near):
        pts = " ".join(f"{X(j):.1f},{Y(v):.1f}"
                       for j, v in enumerate(data[s]) if np.isfinite(v))
        limb = "near" if s == near else "far"
        out.append(f'<polyline class="trace {limb} s{"lr".index(s)}" '
                   f'points="{pts}"/>')
    dur = n / result.fps
    for t in np.linspace(0, dur, 5):
        out.append(f'<text class="tick" x="{X(t * result.fps):.1f}" '
                   f'y="{h - bot + 13}" text-anchor="middle">{t:.2f}</text>')
    what = "stride" if m.kind == "stride" else "window"
    out.append(f'<text class="axlabel" x="{(left + w - right) / 2:.0f}" '
               f'y="{h - 5}" text-anchor="middle">seconds from the start of '
               f'the {what}</text>')
    return (f'<figure class="chart"><figcaption>{label}, degrees</figcaption>'
            f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{label} of '
            f'both legs over the {what}, with the five poses marked">'
            f'{"".join(out)}</svg></figure>')


def section(result, quotes: dict) -> str:
    """The report section, or an empty string when there is nothing to draw."""
    m = choose_moments(result)
    if m.kind == "none" or result.est3d is None:
        return ""
    pts, near = side_points(result, m.frames), result.near_side
    xy = np.concatenate(list(pts.values()))
    # one scale and one pelvis position for all five
    x0, x1 = float(xy[:, 0].min()), float(xy[:, 0].max())
    y0, y1 = float(xy[:, 1].min()), float(xy[:, 1].max())
    room = 34.0                                  # for the knee's number
    scale = min((W - 2 * PAD - room) / (x1 - x0), (H - 2 * PAD) / (y1 - y0))
    origin = (PAD + (W - 2 * PAD - room - scale * (x1 - x0)) / 2 - scale * x0,
              PAD + scale * y1)
    figs = []
    for i, f in enumerate(m.frames):
        knee, thigh = (float(display(result.series(near, q), q)[f])
                       for q, _l in SHOWN)
        t = (f - m.lo) / result.fps
        label = (f"Pose {i + 1} of {N_POSES}, {t:.2f} seconds in. "
                 f"{SIDE_NAME[near].capitalize()} leg, nearer the camera: knee "
                 f"flexion {_whole(knee)}, thigh {_whole(abs(thigh))} "
                 f"{'ahead of' if thigh >= 0 else 'behind'} vertical.")
        figs.append(f'<figure class="pose" data-frame="{f}">'
                    + pose_svg(pts, i, near, knee, thigh, scale, origin, label)
                    + f'<figcaption><b>{i + 1}</b> {t:.2f} s</figcaption>'
                      f'</figure>')

    errs = []
    for q, label in SHOWN:
        for s in ("l", "r"):
            c = quotes[(q, s)].cell
            errs.append(f'<li>{label}, {SIDE_NAME[s]} leg: ' + (
                f'typical error <b>{c.value:.2f}°</b> on independent lab footage '
                f'at {ROW_B_FPS:.0f} fps, 95% interval [{c.ci[0]:.2f}, '
                f'{c.ci[1]:.2f}]' if c else UNMEASURED) + '</li>')
    if m.kind == "stride":
        title = "The stride, from the side"
        chosen = ("One real stride of the leg nearer the camera, chosen "
                  "automatically as the one closest to the median duration. "
                  "Stride detection failed its own count check in validation, "
                  "so the start and end may be off.")
    else:
        title = "The legs, from the side"
        chosen = (f"Five consecutive moments, not one stride: "
                  f"{html.escape(m.reason)}.")
    far = "r" if near == "l" else "l"
    key = "".join(
        f'<span class="legkey {limb} s{"lr".index(s)}">'
        f'<svg viewBox="0 0 26 8" aria-hidden="true"><line class="trace {limb} '
        f's{"lr".index(s)}" x1="1" y1="4" x2="25" y2="4"/></svg>'
        f'{SIDE_NAME[s]} leg, {"nearer" if limb == "near" else "further from"} '
        f'the camera</span>' for s, limb in ((near, "near"), (far, "far")))
    return (
        f'<section id="side-view"><h2>{title}</h2><p>{chosen}</p>'
        f'<p class="legkeys">{key}</p><div class="poses">{"".join(figs)}</div>'
        f'<p class="note">Upper number: thigh from the vertical. Lower number: '
        f'knee flexion, zero for a straight leg. Both are for the leg nearer '
        f'the camera. The runner is always drawn facing right, whichever way '
        f'the clip shows. The gray line is the trunk, drawn for orientation, '
        f'not measured here. The leg ends at the ankle because the skeleton '
        f'has no heel or toe. The drawing has no real-world scale.</p>'
        f'<div class="charts">'
        + "".join(_trace(result, m, q, label) for q, label in SHOWN)
        + f'</div><ul class="errs">{"".join(errs)}</ul>'
        f'<p class="note">A side view shows forward and backward motion only. '
        f'It does not show pelvic drop, knees moving inward, step width or '
        f'rotation.</p></section>')


CSS = """
/* the side view: color is left or right, weight is near or far */
.poses{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
  gap:.4rem;margin:.6rem 0 0}
.pose{margin:0}
.pose svg{display:block;width:100%;max-width:210px;height:auto}
.pose figcaption{font-family:var(--mono);font-size:.74rem;color:var(--soft)}
.pose figcaption b{color:var(--ink)}
.torso{stroke:var(--soft);stroke-width:1.4;opacity:.7}
.limb{stroke-linecap:round}
.limb.near{stroke-width:5.5} .limb.far{stroke-width:2}
.limb.s0,.trace.s0,.arc.s0{stroke:var(--accent)}
.limb.s1,.trace.s1,.arc.s1{stroke:var(--accent-2)}
.joint{fill:var(--paper);stroke-width:1.6}
.joint.s0{stroke:var(--accent)} .joint.s1{stroke:var(--accent-2)}
.guide{stroke:var(--soft);stroke-width:1;stroke-dasharray:3 3}
.arc{fill:none;stroke:var(--ink);stroke-width:1.2}
.deg{font-family:var(--mono);font-size:12.5px;fill:var(--ink);
  stroke:var(--paper);stroke-width:3.5;paint-order:stroke}
.trace{fill:none;stroke-linejoin:round}
.trace.near{stroke-width:2.6}
.trace.far{stroke-width:1.4;stroke-dasharray:5 3}
.moment{stroke:var(--soft);stroke-width:.8;opacity:.75}
.legkeys{font-size:.84rem;color:var(--soft)}
.legkey{margin-right:1.4em;white-space:nowrap}
.legkey svg{width:26px;height:8px;margin-right:.4em;vertical-align:.12em}
.errs{font-size:.84rem;color:var(--soft);padding-left:1.1rem;margin:.8rem 0}
.errs b{font-family:var(--mono);font-weight:500;color:var(--ink)}
"""
