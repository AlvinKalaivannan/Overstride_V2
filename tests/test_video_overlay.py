"""The annotated video: joints land on the shown frame, excluded frames stay bare."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from overstride.budget import load_budget
from overstride.video import annotate, scale_keypoints, write_video


def _result(n=4, height=300):
    kp = np.full((n, 17, 3), 1.0)
    kp[:, :, 0] = np.linspace(280, 320, 17)
    kp[:, :, 1] = np.linspace(100, 150, 17)
    angles = {s: {"knee_from_segments": -np.linspace(10, 60, n),
                  "thigh": np.linspace(-20, 20, n)} for s in "lr"}
    det = np.ones(n, bool)
    det[1] = False
    for s in "lr":
        for q in angles[s]:
            angles[s][q][1] = np.nan
    return SimpleNamespace(fps=30.0, n_frames=n, height=height, near_side="r",
                           kp2d=kp, detected=det, usable=det, angles=angles,
                           series=lambda s, q: angles[s][q])


def test_keypoints_scale_to_the_original_frame():
    kp = scale_keypoints(_result().kp2d, 300, 600)
    assert kp[0, 0, :2] == pytest.approx([560, 200])
    assert kp[0, 0, 2] == 1.0


def test_an_excluded_frame_has_no_skeleton():
    r, frame = _result(), np.zeros((600, 1066, 3), np.uint8)
    kp = scale_keypoints(r.kp2d, 300, 600)
    region = (slice(195, 305), slice(555, 645))
    assert annotate(frame, 0, r, kp, load_budget())[region].any()
    assert not annotate(frame, 1, r, kp, load_budget())[region].any()


def test_the_video_has_every_frame_and_slows_down(tmp_path):
    r = _result()
    frames = [np.zeros((600, 1067, 3), np.uint8)] * 4      # odd width
    p = write_video(tmp_path / "v.mp4", frames, r, load_budget(), slow=2)
    cap = cv2.VideoCapture(str(p))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 4
    assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(15, abs=0.1)
    cap.release()
