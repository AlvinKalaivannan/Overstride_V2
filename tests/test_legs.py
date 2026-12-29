"""Misread legs are found; well-read ones are left alone."""
import numpy as np
import pytest

from overstride.checks import PASS, REFUSE, WARN, check_legs
from overstride.legs import LEGS, leg_errors
from synthetic_clip import skeleton, project

L, R = LEGS["l"], LEGS["r"]


@pytest.fixture(params=[25.0, 60.0])
def kp(request):
    return project(skeleton(120, fps=request.param))


ALL = np.ones(120, bool)
FPS = 30.0


def test_a_clean_run_is_not_flagged(kp):
    assert not np.logical_or(*leg_errors(kp, ALL, FPS)).any()
    assert check_legs(kp, ALL, FPS).status == PASS


def test_a_runner_facing_the_other_way_is_not_flagged(kp):
    kp = kp.copy()
    kp[:, :, 0] = 800 - kp[:, :, 0]
    assert not np.logical_or(*leg_errors(kp, ALL, FPS)).any()


def test_both_ankles_on_one_foot_is_misplaced(kp):
    kp = kp.copy()
    kp[40, L[2]] = kp[40, R[2]]
    joint, side = leg_errors(kp, ALL, FPS)
    assert np.flatnonzero(joint).tolist() == [40] and not side.any()


def test_swapped_legs_are_found_and_nothing_else(kp):
    kp = kp.copy()
    want = [30, 31, 32, 70]
    for i in want:
        kp[i, L + R] = kp[i, R + L]
    joint, side = leg_errors(kp, ALL, FPS)
    assert np.flatnonzero(side).tolist() == want and not joint.any()


def test_a_few_warn_and_many_refuse(kp):
    kp = kp.copy()
    kp[40, L[2]] = kp[40, R[2]]
    assert check_legs(kp, ALL, FPS).status == WARN
    kp[::4, L[2]] = kp[::4, R[2]]
    assert check_legs(kp, ALL, FPS).status == REFUSE


def test_undetected_frames_are_not_called_misread(kp):
    kp, det = kp.copy(), ALL.copy()
    kp[50], det[50] = 0.0, False
    assert not np.logical_or(*leg_errors(kp, det, FPS)).any()


def test_a_runner_who_turns_round_is_not_flagged_for_the_rest_of_the_clip():
    """On lab footage a turn made one tracking slip, and judging against the
    whole clip then flagged every frame after it."""
    kp = project(skeleton(240, fps=30.0))
    kp[120:, :, 0] = 800 - kp[120:, :, 0]
    kp[120:, L + R] = kp[120:, R + L]            # and the labels slip there
    flagged = np.logical_or(*leg_errors(kp, np.ones(240, bool), FPS))
    away = np.r_[0:105, 136:240]
    assert not flagged[away].any()
