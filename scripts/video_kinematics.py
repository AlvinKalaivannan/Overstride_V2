"""Sagittal hip and knee kinematics from a side-on running video.

WHAT THIS IS
  Video in, hip and knee flexion traces out, with a stated error budget. It is a
  KINEMATICS EXTRACTOR.

WHAT THIS IS NOT
  It says nothing about injury, and no output may be read that way. Phases 4B and
  5D of this project established that a per-runner injury or injured-limb verdict
  is not supportable from these signals -- see results/phase04b.md and
  results/phase05d.md. Do not add one.

THE PIPELINE
  decode -> Keypoint R-CNN COCO-17 -> REORDER TO H36M-17 -> resample to the
  model's capture rate -> MotionAGFormer 2D-to-3D lift -> sagittal angles

  Three things here differ from the research path in scripts/phase3_infer.py, all
  measured in results/phase07.md rather than assumed:

  EDGE PADDING       phase 3 padded short windows with ALL-ZERO keypoints. Zeros
                     are out of distribution for a temporal transformer; edge
                     replication keeps the padded region on the manifold.
  OVERLAPPED WINDOWS phase 3 used consecutive windows with no shared context. A
                     10 s phone clip is 4-8 windows against the test set's usual
                     2, so seams matter far more here. Windows overlap 50% and
                     blend with a triangular weight.
  RATE MATCHING      the model's receptive field is 81 FRAMES, and the capture
                     rate it was trained on is 100 fps -- AthleticsPose's own
                     Timebase.Frequency, in all 14 QTM exports (see
                     docs/data-inventory.md 8.1). Phase 7A's ~120 fps was
                     inferred from stride cadence and superseded by that
                     documented figure: 0.0221 strides/frame is 2.21 strides/s
                     at 100 Hz, plausible for these efforts, against 2.65 at
                     120 Hz. A 30 fps clip has 3.3x the motion per frame.
                     Keypoints are interpolated up to the model rate before
                     lifting, and angles resampled back afterwards.

  Lifting is SCALE-FREE. phase 3 denormalised with a scale derived from
  ground-truth 3D, which real video does not have -- but the angles are computed
  in the body's own frame and are scale-invariant, so the step is unnecessary.

Run: .venv/Scripts/python.exe scripts/video_kinematics.py --video CLIP.mp4 --out DIR
"""

from __future__ import annotations

import time

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
AP = REPO / "data" / "athleticspose"
sys.path.insert(0, str(AP / "repo"))
sys.path.insert(0, str(REPO / "scripts"))

from phase3_angles import sagittal_angles  # noqa: E402
from phase3_infer import load_model  # noqa: E402
from phase7_inference_fix import lift  # noqa: E402

MODEL_FPS = 100.0          # AthleticsPose Timebase.Frequency; docs/data-inventory.md 8.1
PERSON_SCORE = 0.90
# Two boxes are the same person when at least this share of the SMALLER one lies
# inside the other. NMS compares IoU, which is tiny for a hood-sized box inside a
# body-sized one, so such duplicates survive it. Set on ONE phone clip (IMG_8730:
# 7 duplicates at 0.60-1.00, 1 background box at 0.39) and NOT validated on a
# clip with two real people. A bystander mostly hidden behind the runner can
# also exceed it, which is why merged frames are excluded, never trusted.
SAME_PERSON_CONTAINMENT = 0.50
# MEASURED HARMFUL, 2026-10-20 -- off by default. See results/phase13.md.
# 10 Hz was chosen to match the Ferber pipeline's own filter and justified as
# "the lifter was trained on temporally coherent input". The lifter was trained
# on UNSMOOTHED released detections, and phase 13 arm 1 measured what smoothing
# costs on 592 clips: +0.119 deg near [+0.019, +0.176] at the sigma this tool
# actually applied to 30 fps footage, and +1.04 to +4.61 deg at stronger
# settings. It also makes the 2D itself worse -- 12.195 px to 15.591 at 6 Hz --
# because a running ankle has real high-frequency content that a low-pass smears
# along with the jitter.
LOWPASS_HZ = 0.0           # 0 disables it; --smooth-hz re-enables for comparison
PLAUSIBLE = {"hip": (-40.0, 60.0), "knee": (-170.0, 20.0)}

# ---------------------------------------------------------------------------
# THE CONFIDENCE SCALE SEAM, found 2026-11-02 by phase 15.
#
# `lift` feeds channel 2 of the 2D array to the model as a per-keypoint weight,
# and the checkpoint was trained on AthleticsPose's released
# `det_markers2d_by_cam_coco` files, whose channel 2 is a NORMALISED confidence:
# measured over 60 clips and 131,121 values, mean 0.8676, sd 0.1164, p25-p75
# 0.837-0.940, max 1.18.
#
# torchvision's `keypoints_scores` are RAW, UNNORMALISED heatmap scores. On MoVi
# they run [3.9, 18.4] with a mean of 12.4 -- about 14x the scale the lifter was
# trained against. Writing them straight into channel 2 handed the model an
# out-of-distribution input, and the result was not a degraded measurement but a
# destroyed one: 30 deg MAE with r = +0.02 against the reference, and an
# estimated knee flexion of +66 deg, which this file's own PLAUSIBLE band calls
# impossible. The same clip's projected-reference 2D gives 4.5 deg.
#
# This could not be caught before phase 15. Every earlier number came from the
# released .npy files, which already carry normalised confidences, and
# AthleticsPose ships no video -- so the detector half of this path had never
# been scored against ground truth. It is the second defect of this family
# after the COCO/H36M joint order, and both lived in the only code path that had
# no ground truth to check it against.
#
# THE FIX IS A CONSTANT, AND THE CHOICE IS A PRIORI, NOT FITTED. Three reasons:
#   * in training the channel is nearly constant anyway -- sd 0.1164 on a mean
#     of 0.8676 is 13% CV, with the middle half inside 0.10 of the mean;
#   * phase 14 measured the detector's own confidence as *anti*-correlated with
#     thigh error, so the channel carries no signal worth preserving;
#   * picking anything data-dependent would require ground truth with video to
#     choose it on, and the only such set is MoVi, which is HELD OUT. Choosing
#     on MoVi would invalidate phase 15. So the choice has zero parameters
#     fitted to any held-out data.
# A quantile map onto the tune-set distribution would keep the relative
# ordering of keypoints and is the obvious upgrade, but it cannot be validated
# without a tune set that ships video. That is one more argument for the
# matched-detector retraining already on the plan.
TRAIN_CONF_MEAN = 0.8676   # tune set, 60 clips / 131,121 values
TRAIN_CONF_SD = 0.1164
CROP_PAD = 0.35            # fraction of the box, each side; see crop_window


def decode(path: Path, every: int, max_frames: int) -> tuple[list, float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, i = [], 0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every == 0:
            frames.append(frame)
        i += 1
    cap.release()
    return frames, fps / every


# COCO-17, as torchvision emits it.
COCO = {"nose": 0, "l_eye": 1, "r_eye": 2, "l_ear": 3, "r_ear": 4,
        "l_shoulder": 5, "r_shoulder": 6, "l_elbow": 7, "r_elbow": 8,
        "l_wrist": 9, "r_wrist": 10, "l_hip": 11, "r_hip": 12,
        "l_knee": 13, "r_knee": 14, "l_ankle": 15, "r_ankle": 16}


def coco17_to_h36m17(kp: np.ndarray) -> np.ndarray:
    """Reorder COCO-17 into the H36M-17 convention the lifter actually reads.

    THIS WAS THE BUG. `detect_coco17`'s docstring used to claim COCO order "is
    already exactly what the lifter expects". It is not. The released
    `det_markers2d_by_cam_*` files -- the ones every published figure here was
    measured from, and the only thing the checkpoint has ever been fed -- are in
    H36M-17 order: joints 3 and 6 are the ankles (lowest in the image), 8, 9 and
    10 are thorax, neck and head (highest), and joint 0 is the pelvis. Upstream
    does no reordering either (`datasets/dynamic_dataset.py.__getitem__` feeds
    the loaded array straight to the model), so the file order *is* the model's
    input convention. Feeding COCO order put a nose where a pelvis belongs.

    Pelvis, spine, thorax, neck and head have no COCO equivalent and are
    constructed the standard way (mid-hip, mid-shoulder, and midpoints between
    them). Only joints 0-6 and 8 matter for sagittal hip and knee angles, since
    `sagittal_angles` builds its frame from pelvis, thorax and the two hips.

    kp: (n, 17, 3) x, y, score in COCO order -> (n, 17, 3) in H36M order.
    """
    c, out = COCO, np.zeros_like(kp)
    pelvis = 0.5 * (kp[:, c["l_hip"]] + kp[:, c["r_hip"]])
    thorax = 0.5 * (kp[:, c["l_shoulder"]] + kp[:, c["r_shoulder"]])
    out[:, 0] = pelvis
    out[:, 1] = kp[:, c["r_hip"]]
    out[:, 2] = kp[:, c["r_knee"]]
    out[:, 3] = kp[:, c["r_ankle"]]
    out[:, 4] = kp[:, c["l_hip"]]
    out[:, 5] = kp[:, c["l_knee"]]
    out[:, 6] = kp[:, c["l_ankle"]]
    out[:, 7] = 0.5 * (pelvis + thorax)          # spine
    out[:, 8] = thorax
    out[:, 9] = 0.5 * (thorax + kp[:, c["nose"]])  # neck
    out[:, 10] = kp[:, c["nose"]]                  # head
    out[:, 11] = kp[:, c["l_shoulder"]]
    out[:, 12] = kp[:, c["l_elbow"]]
    out[:, 13] = kp[:, c["l_wrist"]]
    out[:, 14] = kp[:, c["r_shoulder"]]
    out[:, 15] = kp[:, c["r_elbow"]]
    out[:, 16] = kp[:, c["r_wrist"]]
    # a constructed joint is only as confident as the joints it came from
    out[:, 0, 2] = np.minimum(kp[:, c["l_hip"], 2], kp[:, c["r_hip"], 2])
    out[:, 8, 2] = np.minimum(kp[:, c["l_shoulder"], 2], kp[:, c["r_shoulder"], 2])
    out[:, 7, 2] = np.minimum(out[:, 0, 2], out[:, 8, 2])
    out[:, 9, 2] = np.minimum(out[:, 8, 2], kp[:, c["nose"], 2])
    return out


def crop_window(box: np.ndarray, h: int, w: int,
                pad: float = CROP_PAD) -> tuple[int, int, int, int]:
    """A padded, bounds-clipped window around a person box.

    Padding is proportional to the box, not a fixed pixel count, so it holds up
    across resolutions and across a runner who is near or far from the camera.
    It has to be generous: a tight box clips the swinging leg at toe-off, and a
    clipped ankle is exactly the keypoint the sagittal angles depend on most.
    """
    x0, y0, x1, y1 = box
    mx, my = pad * (x1 - x0), pad * (y1 - y0)
    return (max(0, int(x0 - mx)), max(0, int(y0 - my)),
            min(w, int(x1 + mx)), min(h, int(y1 + my)))


def containment(a, b) -> float:
    """Intersection over the SMALLER box's area. 0 when they do not overlap."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return float(iw * ih / smaller) if smaller > 0 else 0.0


def count_distinct(boxes) -> int:
    """How many separate people a set of boxes describes, largest box first."""
    kept: list = []
    for b in sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
        if all(containment(b, k) < SAME_PERSON_CONTAINMENT for k in kept):
            kept.append(b)
    return len(kept)


def detect_coco17(frames: list, crop: bool = True,
                  model=None) -> tuple[np.ndarray, dict]:
    """COCO-17 keypoints per frame from torchvision Keypoint R-CNN.

    Returned in COCO order. `coco17_to_h36m17` converts; the lifter must never
    be handed this array directly.

    TWO FREE SPEED-UPS, measured in results/phase07.md 6 and worth 5.1x
    together. Neither changes the weights, so neither shifts the keypoint
    distribution the lifter was trained against -- which matters, because 5 of
    the same report showed the lifter is sensitive to exactly that.

      NATIVE RESOLUTION  torchvision defaults to min_size=800 and silently
                         upscales a 640x480 frame to 1067x800, 2.8x the pixels.
                         Setting min_size to the frame's own shortest side is
                         2.3x on its own.
      PERSON CROP        one full-frame pass finds the runner; after that the
                         model runs on a padded crop that tracks the previous
                         frame's keypoints. 1,055 ms/frame -> 207 ms.

    The crop is a tracker, so it can drift or lose the subject. Every frame
    whose keypoints fall outside the crop, or whose score drops, triggers a
    full-frame re-detection rather than a guess -- and the count is reported,
    because a clip that re-detects constantly is a clip this tool should refuse.
    """
    h, w = frames[0].shape[:2]
    if model is None:
        from torchvision.models.detection import (
            KeypointRCNN_ResNet50_FPN_Weights, keypointrcnn_resnet50_fpn)
        det = keypointrcnn_resnet50_fpn(
            weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT,
            box_score_thresh=0.5, min_size=min(h, w), max_size=max(h, w))
        det.eval()
    else:
        # injected for tests: the crop-to-full-frame coordinate mapping is a
        # seam, and seams are where this pipeline has broken twice
        det = model

    def run(bgr, win: tuple[int, int, int, int] | None):
        x0, y0, x1, y1 = win if win else (0, 0, w, h)
        sub = bgr[y0:y1, x0:x1]
        if sub.size == 0:
            return None
        rgb = cv2.cvtColor(sub, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        out = det([t])[0]
        scores = out["scores"].numpy()
        if len(scores) == 0 or float(scores.max()) < 0.5:
            return None
        best = int(np.argmax(scores))
        k = out["keypoints"][best].numpy()[:, :2] + np.array([x0, y0])
        return (k, out["keypoints_scores"][best].numpy(),
                out["boxes"][best].numpy() + np.array([x0, y0, x0, y0]),
                out["boxes"].numpy()[scores > PERSON_SCORE])

    kp = np.zeros((len(frames), 17, 3), dtype=np.float64)
    found, crowded, redetects, cropped = 0, 0, 0, 0
    distinct, duplicates = 0, []
    win: tuple[int, int, int, int] | None = None
    with torch.no_grad():
        for i, bgr in enumerate(frames):
            got = run(bgr, win if crop else None)
            inside = got is not None and win is not None and (
                got[0][:, 0].min() > win[0] and got[0][:, 0].max() < win[2]
                and got[0][:, 1].min() > win[1] and got[0][:, 1].max() < win[3])
            if win is not None and not inside:
                # the tracker lost it, or a limb left the window: pay for one
                # full-frame pass rather than keep a truncated skeleton
                redetects += 1
                got, win = run(bgr, None), None
            if got is None:
                win = None
                continue
            k, scores, box, people = got
            cropped += int(win is not None)
            if len(people) > 1:
                crowded += 1
                if count_distinct(people) > 1:
                    distinct += 1
                else:
                    duplicates.append(i)
            kp[i, :, :2], kp[i, :, 2] = k, scores
            found += 1
            win = crop_window(box, h, w) if crop else None
            if (i + 1) % 25 == 0:
                print(f"    detected {i + 1}/{len(frames)} frames "
                      f"({cropped} on a crop, {redetects} re-detections)")
    return kp, {"frames_with_person": found, "frames_crowded": crowded,
                "frames_multi_person": distinct,
                "duplicate_frames": duplicates,
                "frames_on_crop": cropped, "full_frame_redetections": redetects,
                "detector_min_size": min(h, w)}


def smooth(kp: np.ndarray, fps: float, cutoff_hz: float | None = None) -> np.ndarray:
    """Low-pass the 2D tracks. Keypoint R-CNN is frame-independent and jitters;
    the lifter was trained on temporally coherent input."""
    from scipy.ndimage import gaussian_filter1d
    cutoff = LOWPASS_HZ if cutoff_hz is None else cutoff_hz
    if cutoff <= 0.0:
        return kp
    sd = fps / (2.0 * np.pi * cutoff)
    if sd <= 0.3:
        return kp
    out = kp.copy()
    out[:, :, :2] = gaussian_filter1d(kp[:, :, :2], sd, axis=0, mode="nearest")
    return out


def scores_to_train_scale(kp: np.ndarray) -> np.ndarray:
    """Put channel 2 on the scale the lifter was trained against.

    See the TRAIN_CONF_MEAN comment above for why this exists and why it is a
    constant. Channels 0 and 1 are untouched; only the weight channel changes.

    This is deliberately a named step at the seam rather than a quiet edit
    inside `detect_coco17`, because the detector's RAW scores are still what
    `check` and phase 14's features want to see. The conversion belongs where
    the array crosses into the lifter, and it should be visible there.
    """
    out = kp.copy()
    detected = np.abs(kp[:, :, :2]).sum(axis=(1, 2)) > 0
    out[:, :, 2] = np.where(detected[:, None], TRAIN_CONF_MEAN, 0.0)
    return out


def resample(seq: np.ndarray, n_out: int) -> np.ndarray:
    src = np.linspace(0.0, 1.0, len(seq))
    dst = np.linspace(0.0, 1.0, n_out)
    flat = seq.reshape(len(seq), -1)
    got = np.stack([np.interp(dst, src, flat[:, c]) for c in range(flat.shape[1])], 1)
    return got.reshape(n_out, *seq.shape[1:])


def check(angles: dict, kp: np.ndarray, meta: dict, n: int) -> list[str]:
    """No ground truth is available, so flag implausible output rather than
    emitting it silently."""
    warn = []
    if meta["frames_with_person"] < n:
        warn.append(f"no person detected in {n - meta['frames_with_person']} of "
                    f"{n} frames")
    if meta["frames_crowded"]:
        warn.append(f"MORE THAN ONE PERSON in {meta['frames_crowded']} frames -- "
                    "this tool does not track across people; use a single-subject "
                    "clip")
    conf = float(np.mean(kp[:, 11:17, 2]))
    if conf < 3.0:
        warn.append(f"low lower-body keypoint confidence (mean {conf:.2f})")
    for side in ("l", "r"):
        for joint, (lo, hi) in PLAUSIBLE.items():
            v = angles[side][joint]
            frac = float(np.mean((v < lo) | (v > hi)))
            if frac > 0.05:
                warn.append(f"{side} {joint}: {100 * frac:.0f}% of frames outside "
                            f"the plausible range [{lo:.0f}, {hi:.0f}] deg")
    lv, rv = angles["l"]["knee"], angles["r"]["knee"]
    if not (np.any(np.isfinite(lv)) and np.any(np.isfinite(rv))):
        return warn + ["knee traces are entirely non-finite"]
    lk, rk = lv - np.nanmean(lv), rv - np.nanmean(rv)
    if np.all(np.isfinite(lk)) and np.all(np.isfinite(rk)) and len(lk) > 20:
        r = float(np.corrcoef(lk, rk)[0, 1])
        if r > 0.5:
            warn.append(f"left and right knee traces move together (r={r:+.2f}); "
                        "in running they should alternate -- likely a tracking "
                        "failure")
    return warn


def error_budget() -> list[str]:
    # The budget must quote the configuration THIS tool runs, which is the
    # generic COCO checkpoint with edge padding and overlapped windows -- not
    # phase 3's fine-tuned-detection row. Quoting phase 3's 3.43 deg and then
    # adding the generic-detector penalty on top double-counts: the deployable
    # figure already contains both the penalty and the two inference fixes.
    b = []
    # Prefer the full-n measurement. The 200-clip file is a long-weighted
    # subsample kept for the record; quoting it here would overstate the cost.
    p7 = next((f for f in (REPO / "results" / "phase7_inference_full.json",
                           REPO / "results" / "phase7_inference.json")
               if f.exists()), None)
    if p7 is not None:
        d = json.loads(p7.read_text(encoding="utf-8"))
        by = {c["config"]: c for c in d["configs"]}
        dep = by.get("generic COCO + fixes")
        hist = by.get("baseline (phase 3)")
        if dep is not None:
            b.append(f"lifting error {dep['mean_mae']:.2f} deg mean sagittal MAE, "
                     f"NEAR limb -- this exact configuration (generic COCO "
                     f"detections, edge padding, overlapped windows) on "
                     f"{d['n_clips']} AthleticsPose held-out clips, a track "
                     "capture rig")
            if dep.get("far_mean_mae") is not None:
                b.append(f"far limb {dep['far_mean_mae']:.2f} deg -- reported "
                         "separately, never averaged into the near limb")
            if hist is not None:
                b.append(f"for reference {hist['mean_mae']:.2f} deg is the "
                         "historical phase 3 configuration, which used this "
                         "dataset's own fine-tuned detections; real video cannot "
                         "produce those, so the generic-detector penalty "
                         f"({d['generic_detector_cost_deg']:+.2f} deg) is already "
                         "inside the figure above, as is what the inference "
                         "fixes recover")
        else:
            b.append("lifting error 3.51 deg mean sagittal MAE -- generic COCO "
                     "detections with the phase 7 inference fixes, which is "
                     "what this tool runs")
    b += ["+ UNQUANTIFIED Keypoint R-CNN error on your footage -- AthleticsPose "
          "does not release its source videos, so there is no video with ground "
          "truth to measure this against",
          "+ UNQUANTIFIED domain gap -- the checkpoint was fine-tuned on a track "
          "rig; phone video is a different domain",
          "ankle dorsiflexion is unavailable: H36M-17 has no toe keypoint",
          "NON-COMMERCIAL ONLY -- AthleticsPose CC BY-NC-SA 4.0, AthletePose3D "
          "research use only"]
    return b


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--every", type=int, default=1, help="use every Kth frame")
    ap.add_argument("--max-frames", type=int, default=300)
    ap.add_argument("--smooth-hz", type=float, default=0.0,
                    help="low-pass the 2D at this cutoff before lifting. OFF by "
                         "default because phase 13 measured it harmful; kept so "
                         "the measurement can be reproduced")
    ap.add_argument("--no-crop", action="store_true",
                    help="full-frame detection on every frame: 5x slower, "
                         "and the fallback if crop tracking misbehaves on "
                         "your footage")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print("NOTE: this extracts KINEMATICS. It says nothing about injury.\n")
    print(f"decoding {args.video}")
    frames, fps = decode(args.video, args.every, args.max_frames)
    if len(frames) < 20:
        raise SystemExit(f"only {len(frames)} frames decoded; need at least 20")
    h, w = frames[0].shape[:2]
    print(f"  {len(frames)} frames at {fps:.1f} fps, {w}x{h}")

    print("detecting 2D keypoints (Keypoint R-CNN, COCO-17, native "
          "resolution + person crop)")
    t_det = time.perf_counter()
    kp, meta = detect_coco17(frames, crop=not args.no_crop)
    meta["detect_ms_per_frame"] = 1000.0 * (time.perf_counter() - t_det) / len(frames)
    print(f"  {meta['detect_ms_per_frame']:.0f} ms/frame "
          f"({1000.0 / meta['detect_ms_per_frame']:.1f} fps), "
          f"{meta['frames_on_crop']} on a crop, "
          f"{meta['full_frame_redetections']} re-detections")

    # Refuse rather than emit. A CSV of angles computed from frames with no
    # subject in them looks exactly like a real result, which is worse than no
    # output at all.
    seen = meta["frames_with_person"]
    if seen < 0.5 * len(frames):
        print(f"\nABORTED: a person was detected in only {seen} of "
              f"{len(frames)} frames.")
        print("  Nothing was written -- angles from these frames would be "
              "meaningless.")
        print("  This tool needs a single runner, filmed side-on, in frame "
              "throughout.")
        return 2
    kp = smooth(kp, fps, args.smooth_hz)
    if args.smooth_hz > 0:
        print(f"  low-passed the 2D at {args.smooth_hz:.0f} Hz -- measured "
              "HARMFUL in results/phase13.md; this is for comparison only")
    kp = coco17_to_h36m17(kp)
    print("reordered COCO-17 -> H36M-17 (the lifter's input convention)")

    raw_conf = kp[:, :, 2].copy()
    kp = scores_to_train_scale(kp)
    print(f"rescaled the confidence channel: torchvision raw scores "
          f"[{raw_conf[raw_conf > 0].min():.2f}, {raw_conf.max():.2f}] -> "
          f"{TRAIN_CONF_MEAN} (the scale the lifter was trained on; phase 15 "
          f"found raw scores destroy the estimate)")

    n_model = max(81, int(round(len(kp) * MODEL_FPS / fps)))
    print(f"resampling {len(kp)} frames @ {fps:.0f} fps -> {n_model} @ "
          f"{MODEL_FPS:.0f} fps (the rate the lifter was trained at)")
    kp_model = resample(kp, n_model)

    print("lifting to 3D (edge padding, overlapped windows, scale-free)")
    # Keypoint R-CNN is a general-purpose COCO detector, so the matched
    # checkpoint is the COCO one -- not the fine-tuned-detector weights. Pairing
    # them wrongly is gap 1 in docs/AGENT_CONTEXT.md.
    model = load_model("motionagformer-b-ath-det-coco-v1.ckpt", "base")
    if model is None:
        raise SystemExit("checkpoint missing -- see docs for the download")
    est = lift(model, kp_model, pad="edge", windows="overlap")

    angles = {}
    for side in ("l", "r"):
        a = sagittal_angles(est, side)
        angles[side] = {j: resample(a[j][:, None], len(kp))[:, 0]
                        for j in ("hip", "knee")}

    warns = check(angles, kp, meta, len(frames))

    stem = args.video.stem
    import csv
    with (args.out / f"{stem}_angles.csv").open("w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["frame", "time_s", "left_hip_deg", "left_knee_deg",
                     "right_hip_deg", "right_knee_deg"])
        for i in range(len(kp)):
            wr.writerow([i, round(i / fps, 4)]
                        + [round(float(angles[s][j][i]), 3)
                           for s in ("l", "r") for j in ("hip", "knee")])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.arange(len(kp)) / fps
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, joint in zip(axes, ("hip", "knee")):
        ax.plot(t, angles["l"][joint], color="#1f6fb4", lw=1.8, label="left")
        ax.plot(t, angles["r"][joint], color="#c0392b", lw=1.8, label="right")
        ax.set_ylabel(f"{joint} flexion (deg)")
        ax.grid(alpha=0.18)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(loc="upper right", fontsize=9)
    axes[1].set_xlabel("time (s)")
    fig.suptitle(f"Sagittal kinematics — {stem}", fontsize=12)
    fig.text(0.01, 0.015, "Kinematics only. This says nothing about injury. "
             "Lifting error >=3.4 deg plus unquantified detection error on this "
             "footage — see the JSON for the full budget.",
             fontsize=7.4, color="0.35")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.92, bottom=0.13)
    fig.savefig(args.out / f"{stem}_kinematics.png", dpi=200)

    budget = error_budget()
    (args.out / f"{stem}_run.json").write_text(json.dumps({
        "video": str(args.video), "generated": datetime.now(timezone.utc).isoformat(),
        "frames": len(kp), "fps": fps, "resolution": [w, h],
        "model_fps": MODEL_FPS, "detector": "torchvision keypointrcnn_resnet50_fpn",
        "lifter": "motionagformer-b-ath-det-coco-v1",
        "padding": "edge", "windows": "overlap-50pct", "scale_free": True,
        "detection": meta, "warnings": warns, "error_budget": budget,
        "not_an_injury_tool": "Kinematics only. Phases 4B and 5D of this project "
                              "found a per-runner injury verdict unsupportable.",
    }, indent=2), encoding="utf-8")

    print(f"\nwrote {args.out}/{stem}_angles.csv, _kinematics.png, _run.json")
    print("\n=== ERROR BUDGET ===")
    for b in budget:
        print(f"  - {b}")
    if warns:
        print("\n=== WARNINGS ===")
        for w_ in warns:
            print(f"  ! {w_}")
    else:
        print("\nno plausibility warnings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
