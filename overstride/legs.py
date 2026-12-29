"""Which frames have a leg the detector got wrong, from the detected 2D alone.

Two failures, both seen on the first real clips, neither visible to the person
check because a person WAS found:

* **misplaced** -- one joint is on the wrong leg, so the leg has a shape no leg
  has: a knee bent backwards, a shank far too long or short, or both ankles on
  one foot.
* **swapped** -- both legs are well drawn, and their left/right labels have
  traded places. Only the motion shows it: each leg is followed at constant
  velocity, and a frame is flagged when its labelling disagrees with most of
  the second around it. The comparison is LOCAL on purpose: against the whole
  clip, one tracking slip (a runner turning round) inverts everything after it.
  So a swap lasting longer than about half a second is not found.

Limits set on AthleticsPose (tune set), side-on running and sprint clips, against
its true 2D joints (`scripts/phase16a_legs.py`, results/phase16a_legs.json).

**This only flags.** It never edits a keypoint: the lifter still receives exactly
what the detector produced, which is the condition the error budget measured.
"""

from __future__ import annotations

import numpy as np

BACKWARD_KNEE_DEG = -20.0       # 2D flexion below this: bent the wrong way
SHANK_LONG, SHANK_SHORT = 1.5, 0.5   # against the clip's median shank
ANKLES_TOGETHER = 0.08          # ankle separation, in trunk lengths
LOCAL_S = 1.0                   # what counts as the frames around a frame
MIN_FACING_DEG = 5.0            # median flexion needed to know which way is back

# H36M-17: (leg root, knee, ankle)
LEGS = {"l": (4, 5, 6), "r": (1, 2, 3)}
PELVIS, THORAX = 0, 8


def _flexion(kp, chain):
    a, b, c = (kp[:, j, :2] for j in chain)

    def ang(d):
        return np.degrees(np.arctan2(d[:, 0], d[:, 1]))
    return (ang(b - a) - ang(c - b) + 180.0) % 360.0 - 180.0


def _around(values, ok, fps) -> np.ndarray:
    """The median of `values` over the usable frames within LOCAL_S."""
    half = max(int(round(LOCAL_S * fps / 2)), 2)
    out = np.zeros(len(values))
    for t in range(len(values)):
        a, b = max(t - half, 0), t + half + 1
        v = values[a:b][ok[a:b]]
        out[t] = np.median(v) if v.size else 0.0
    return out


def misplaced(kp2d, detected, fps: float) -> np.ndarray:
    kp, ok = np.asarray(kp2d, float), np.asarray(detected, bool)
    bad = np.zeros(len(kp), bool)
    if not ok.any():
        return bad
    trunk = float(np.median(np.linalg.norm(
        kp[ok, THORAX, :2] - kp[ok, PELVIS, :2], axis=1)))
    shank = np.array([np.linalg.norm(kp[:, a, :2] - kp[:, k, :2], axis=1)
                      for _r, k, a in LEGS.values()])
    typical = float(np.median(shank[:, ok]))
    if trunk <= 0 or typical <= 0:
        return bad
    bad |= (shank > SHANK_LONG * typical).any(0)
    bad |= (shank < SHANK_SHORT * typical).any(0)
    ankles = np.linalg.norm(kp[:, LEGS["l"][2], :2] - kp[:, LEGS["r"][2], :2],
                            axis=1)
    bad |= ankles < ANKLES_TOGETHER * trunk
    flex = np.array([_flexion(kp, c) for c in LEGS.values()])
    facing = _around(flex.mean(0), ok, fps)
    bad |= ((flex * np.sign(facing) < BACKWARD_KNEE_DEG).any(0)
            & (np.abs(facing) >= MIN_FACING_DEG))
    return bad & ok


def swapped(kp2d, trusted, fps: float) -> np.ndarray:
    kp, ok = np.asarray(kp2d, float), np.asarray(trusted, bool)
    p = kp[:, :, :2] - kp[:, PELVIS:PELVIS + 1, :2]
    legs = np.stack([p[:, list(LEGS[s][1:])] for s in ("l", "r")], axis=1)
    turned = np.zeros(len(kp), bool)
    seen: list = []                                # the last two (frame, legs)
    for t in np.flatnonzero(ok):
        x = legs[t]
        if seen:
            t1, x1 = seen[-1]
            guess = x1
            if len(seen) == 2:
                t0, x0 = seen[0]
                guess = x1 + (x1 - x0) * (t - t1) / (t1 - t0)
            keep = np.linalg.norm(x - guess, axis=-1).sum()
            turn = np.linalg.norm(x[::-1] - guess, axis=-1).sum()
            if turn < keep:
                turned[t], x = True, x[::-1]
        seen = (seen + [(t, x)])[-2:]
    usual = _around(turned.astype(float), ok, fps)
    return ok & (np.abs(turned - usual) > 0.5)


def leg_errors(kp2d, detected, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """(misplaced, swapped), both (T,) bool. Undetected frames are neither."""
    detected = np.asarray(detected, bool)
    bad = misplaced(kp2d, detected, fps)
    return bad, swapped(kp2d, detected & ~bad, fps)
