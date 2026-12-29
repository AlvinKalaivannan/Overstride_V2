"""The side view: the picture, the numbers and the traces are the same frames."""
import copy
import json
import re

import numpy as np
import pytest

from overstride import poses
from overstride.budget import load_budget
from overstride.legs import LEGS
from overstride.report import render
from overstride.strides import display
from synthetic_clip import synthetic_result


@pytest.fixture()
def res():
    return synthetic_result(n_frames=300, with_frames=False)[0]


def _quotes(res, budget=None):
    return {(q.quantity, q.side): q for q in (budget or load_budget()).quotes(
        near_side=res.near_side, fps=res.fps)}


def _section(res, budget=None):
    return poses.section(res, _quotes(res, budget))


def _tilt(a, b):
    d = b - a                                    # degrees ahead of straight down
    return np.degrees(np.arctan2(d[:, 0], -d[:, 1]))


@pytest.mark.parametrize("side", ["l", "r"])
def test_angles_from_the_drawn_points_are_the_reported_ones(res, side):
    m = poses.choose_moments(res)
    p = poses.side_points(res, m.frames)
    root, knee, ankle = (p[j] for j in LEGS[side])
    f = list(m.frames)
    thigh = _tilt(root, knee)
    assert thigh == pytest.approx(res.series(side, "thigh")[f], abs=1e-6)
    assert thigh - _tilt(knee, ankle) == pytest.approx(
        display(res.series(side, "knee_from_segments"),
                "knee_from_segments")[f], abs=1e-6)


def test_the_ankle_is_drawn_behind_a_bent_knee(res):
    q = "knee_from_segments"
    f = int(np.nanargmax(display(res.series("l", q), q)))
    p = poses.side_points(res, [f])
    assert p[LEGS["l"][2]][0, 0] < p[LEGS["l"][1]][0, 0]


def test_a_runner_going_the_other_way_is_drawn_the_same(res):
    from overstride.analyze import EST_UP
    from phase15d_segments import segment_angles
    turned = copy.copy(res)
    turned.est3d = res.est3d * np.array([-1.0, 1.0, -1.0])    # half turn
    turned.angles = {s: segment_angles(turned.est3d, s, EST_UP) for s in "lr"}
    f = poses.choose_moments(res).frames
    a, b = poses.side_points(res, f), poses.side_points(turned, f)
    for j in a:
        assert a[j] == pytest.approx(b[j], abs=1e-6)
    for s in "lr":
        assert turned.angles[s]["thigh"] == pytest.approx(
            res.angles[s]["thigh"], abs=1e-6)


def test_the_near_side_sets_weight_and_order_but_not_color(res):
    def limbs(r):
        svg = re.search(r'<figure class="pose".*?</svg>', _section(r), re.S)[0]
        return re.findall(r'class="limb (near|far) (s\d)"', svg)
    assert limbs(res) == [("far", "s1")] * 2 + [("near", "s0")] * 2
    other = copy.copy(res)
    other.near_side, other.far_side = "r", "l"
    assert limbs(other) == [("far", "s0")] * 2 + [("near", "s1")] * 2


def test_poses_and_both_traces_use_the_same_frames(res):
    html, want = _section(res), list(poses.choose_moments(res).frames)
    assert len(want) == 5
    assert [int(f) for f in re.findall(
        r'class="pose" data-frame="(\d+)"', html)] == want
    assert [int(f) for f in re.findall(
        r'class="moment" data-frame="(\d+)"', html)] == want * 2


def test_an_excluded_frame_is_never_drawn(res):
    first = poses.choose_moments(res)
    res.detected[first.frames[2]] = False
    m = poses.choose_moments(res)
    assert res.usable[m.lo:m.hi + 1].all()
    res.legs_ok = np.ones(res.n_frames, bool)
    res.legs_ok[m.frames[1]] = False             # found, but the legs misread
    m = poses.choose_moments(res)
    assert res.usable[m.lo:m.hi + 1].all()


def test_the_fallback_says_it_is_not_a_stride(res):
    for s in "lr":                               # a knee that never swings
        res.angles[s]["knee_from_segments"] = np.full(res.n_frames, -20.0)
    m = poses.choose_moments(res)
    assert m.kind == "moments"
    assert (m.hi - m.lo) / res.fps <= poses.MAX_MOMENT_S + 1e-9
    html = _section(res)
    assert "consecutive moments, not one stride" in html
    assert "The stride, from the side" not in html


def test_with_too_few_frames_the_section_is_left_out(res):
    res.detected[:] = np.arange(res.n_frames) % 5 != 0       # runs of four
    m = poses.choose_moments(res)
    assert m.kind == "none" and "5 usable frames" in m.reason
    assert _section(res) == ""
    assert 'id="side-view"' not in render(res)


def test_the_error_text_follows_the_result_file(res, tmp_path):
    import shutil

    from overstride import budget as B
    folder = tmp_path / "results"
    folder.mkdir()
    for f in B.RESULTS.glob("phase1*.json"):
        shutil.copy(f, folder)
    p = folder / "phase16a_fullframe.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["pooled"]["detected"]["knee_from_segments"]["near"]["mae"] = 9.87
    p.write_text(json.dumps(d), encoding="utf-8")
    html = _section(res, B.load_budget(folder))
    assert "9.87°" in html and "8.53°" not in html


def test_it_names_no_banned_joint_and_draws_no_foot(res):
    html = _section(res)
    assert not re.search(r"\bhips?\b", html, re.I)
    assert "typical error" in html and "±" not in html
    assert html.count('class="joint') == 5 * 6   # root, knee, ankle, twice


def test_the_fallback_prefers_running_to_standing_still(res):
    """On the first phone clip the longest clean run was the runner waiting."""
    for s in "lr":
        k = np.full(res.n_frames, -5.0)                  # standing
        k[200:230] = -np.linspace(5.0, 80.0, 30)         # one swing
        res.angles[s]["knee_from_segments"] = k
    res.detected[199] = res.detected[230] = False
    m = poses.choose_moments(res)
    assert m.kind == "moments" and 200 <= m.lo < m.hi < 230
