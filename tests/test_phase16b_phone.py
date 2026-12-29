"""Phase 16B: the timing method must recover known answers, and must not see
the quantity it is used to score."""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))


@pytest.fixture(scope="module")
def p():
    try:
        import phase16b_phone
    except Exception as e:                      # torch/cv2/data absent in CI
        pytest.skip(f"phase16b_phone not importable: {e}")
    return phase16b_phone


@pytest.mark.parametrize("offset", [40.0, 123.4])
@pytest.mark.parametrize("rate", [1.0, 1.0003])
def test_align_recovers_a_known_offset(p, offset, rate):
    rng = np.random.default_rng(0)
    y = np.convolve(rng.normal(size=1500), np.ones(5) / 5, "same")
    i = np.arange(900)
    x = np.interp(i * rate + offset, np.arange(1500), y)
    x = x + rng.normal(scale=0.2, size=900)
    got, r, second = p.align(x, y, np.ones(900, bool), rate)
    assert abs(got - offset) < 0.3
    assert r - second > p.MIN_LEAD


def test_unrelated_recordings_do_not_pass_the_lead_rule(p):
    rng = np.random.default_rng(1)
    _, r, second = p.align(rng.normal(size=900), rng.normal(size=1500),
                           np.ones(900, bool), 1.0)
    assert r - second < p.MIN_LEAD


def test_timing_uses_no_joint_angle_or_mocap_value(p):
    src = inspect.getsource(p.timing) + inspect.getsource(p.picture_motion)
    for banned in ("angle", "kp", "marker_location", "to_h36m", "detect_"):
        assert banned not in src.split('"""')[-1], banned


def test_development_subject_never_enters_the_test_set(p):
    assert p.DEV not in p.TEST
    f = REPO / "results" / "phase16b_phone.json"
    if not f.exists():
        pytest.skip("phase 16B not reported yet")
    d = json.loads(f.read_text(encoding="utf-8"))
    assert p.DEV not in d["test_subjects"]
    n = len(d["test_subjects"])
    assert all(c["phone"]["n"] == n for c in d["pooled"].values())


def test_recording_details_stay_out_of_the_repo():
    f = REPO / "results" / "phase16b_phone.json"
    if not f.exists():
        pytest.skip("phase 16B not reported yet")
    d = json.loads(f.read_text(encoding="utf-8"))
    for row in d["timing"].values():
        assert "offset" not in row and "rate" not in row
