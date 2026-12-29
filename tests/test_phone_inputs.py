"""Phone-footage properties, through the CLI's own probe and decode.

From the pre-filming readiness check (2026-11-10). Each clip here is a few
generated frames written by ffmpeg exactly as a phone would write them; no
dataset pixel is involved. Skipped where ffmpeg is not installed.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from overstride.checks import (PASS, WARN, check_frame_timing,  # noqa: E402
                               verdict)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None,
                                  reason="ffmpeg not installed")


# ----------------------------------------------- the timing check alone ---

def test_constant_frame_rate_passes():
    r = check_frame_timing(np.arange(120) * 1000 / 60)
    assert r.status == PASS and "60.0 fps" in r.message


def test_a_stretch_at_half_rate_warns_and_names_it():
    dt = np.r_[np.full(100, 1000 / 60), np.full(30, 1000 / 30),
               np.full(100, 1000 / 60)]
    r = check_frame_timing(np.r_[0, np.cumsum(dt)])
    assert r.status == WARN
    assert "variable frame rate" in r.message and "30 fps" in r.message


def test_small_jitter_is_not_variable_rate():
    rng = np.random.default_rng(0)
    dt = (1000 / 60) * (1 + rng.normal(0, 0.03, 300))
    assert check_frame_timing(np.r_[0, np.cumsum(dt)]).status == PASS


def test_unreadable_timestamps_warn_rather_than_pass():
    assert check_frame_timing([]).status == WARN
    assert check_frame_timing([0.0, 0.0, 0.0]).status == WARN


def test_a_timing_warning_never_refuses_the_clip():
    dt = np.r_[np.full(50, 1000 / 60), np.full(50, 1000 / 20)]
    assert verdict([check_frame_timing(np.r_[0, np.cumsum(dt)])]) == WARN


# --------------------------------------- real files, the CLI's own path ---

def _frames(w, h, n, upright_mark=False):
    out = []
    for i in range(n):
        f = np.full((h, w, 3), 60 + (i % 7) * 5, np.uint8)
        if upright_mark:
            f[: h // 4] = 240                     # the top of the scene is bright
        out.append(f)
    return out


@needs_ffmpeg
def test_a_portrait_rotation_flag_is_honoured(tmp_path):
    """Stored 160x96 with a -90 display matrix, as a portrait phone writes
    it. Probe and decode must both see the UPRIGHT 96x160 picture."""
    import cv2
    from overstride.preprocess import probe
    from overstride_analyze import decode
    from phone_clips import write_cfr

    upright = _frames(96, 160, 30, upright_mark=True)
    stored = [cv2.rotate(f, cv2.ROTATE_90_COUNTERCLOCKWISE) for f in upright]
    clip = tmp_path / "portrait.mp4"
    write_cfr(stored, 30.0, clip, rotation=-90)

    info = probe(clip)
    assert (info.width, info.height) == (96, 160)
    frames, fps, _ts = decode(clip, 0, info.n_frames)
    assert frames[0].shape[:2] == (160, 96)
    top = frames[0][:40].mean()
    bottom = frames[0][-40:].mean()
    assert top > bottom + 100, "decoded frame is not upright"


@needs_ffmpeg
def test_variable_frame_rate_is_seen_by_decode_and_flagged(tmp_path):
    from overstride_analyze import decode
    from phone_clips import VFR_SLOW, write_vfr

    n = VFR_SLOW[1] + 30
    clip = tmp_path / "vfr.mp4"
    write_vfr(_frames(64, 48, n), None, clip)
    frames, fps, ts = decode(clip, 0, n)
    assert len(frames) == n
    dt = np.diff(ts)
    assert dt.max() == pytest.approx(1000 / 30, abs=1.0)
    assert np.median(dt) == pytest.approx(1000 / 60, abs=1.0)
    assert check_frame_timing(ts).status == WARN


@needs_ffmpeg
def test_constant_frame_rate_files_pass_the_timing_check(tmp_path):
    from overstride_analyze import decode
    from phone_clips import write_cfr

    clip = tmp_path / "cfr.mp4"
    write_cfr(_frames(64, 48, 60), 60.0, clip)
    _f, _fps, ts = decode(clip, 0, 60)
    assert check_frame_timing(ts).status == PASS


# --------------------------------------------- --window obeys the length bar

def _info(n=600, fps=60.0):
    from overstride.preprocess import ClipInfo
    return ClipInfo("x.mp4", 1920, 1080, fps, n, n / fps)


def test_a_short_window_of_a_long_clip_is_refused(monkeypatch, tmp_path, capsys):
    import overstride_analyze as cli
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    monkeypatch.setattr(cli, "probe", lambda p: _info())
    monkeypatch.setattr(cli, "decode",
                        lambda *a: pytest.fail("decoded a refused window"))
    out = tmp_path / "r.html"
    argv = [str(clip), "--near-side", "right", "--out", str(out)]
    assert cli.main(argv + ["--window", "130", "165"]) == 2
    assert "0.6 s is below 3 s" in capsys.readouterr().out
    # past the end of the clip: judged on the frames that exist
    assert cli.main(argv + ["--window", "500", "9999"]) == 2
    assert not out.exists()


def test_a_window_outside_the_clip_is_an_error():
    from overstride_analyze import choose_window
    for bad in ([700, 900], [200, 100], [-5, 300]):
        with pytest.raises(SystemExit):
            choose_window(_info(), bad)
    assert choose_window(_info(), [0, 400]) == (0, 400)
    assert choose_window(_info(n=300)) == (0, 300)


def test_threads_sets_the_thread_count_and_rejects_zero(tmp_path):
    import overstride_analyze as cli
    import torch
    before = torch.get_num_threads()
    clip = str(tmp_path / "missing.mov")
    try:
        with pytest.raises(SystemExit, match="no such clip"):
            cli.main([clip, "--near-side", "left", "--threads", "3"])
        assert torch.get_num_threads() == 3
        with pytest.raises(SystemExit):
            cli.main([clip, "--near-side", "left", "--threads", "0"])
        assert torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(before)
