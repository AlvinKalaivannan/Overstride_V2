"""The committed results carry per-subject error of the METHOD, and nothing
that describes a MoVi participant or recording (rule of 2026-11-10, applied by
`scripts/redact_movi_per_subject.py`).

The phase-15 scripts that wrote these files are frozen and still emit the
removed fields, so a re-run would quietly restore them. This test is what
stops that reaching a commit. Stdlib only, so it runs in CI without data.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import redact_movi_per_subject as R  # noqa: E402


def test_no_result_file_carries_participant_or_recording_values():
    assert R.main(["--check"]) == 0


def test_the_error_of_the_method_is_still_there():
    """Removing too much would also pass the test above."""
    d = json.loads((REPO / "results" / "phase15_sealed.json").read_text(
        encoding="utf-8"))
    per = d["pooled"]["detected"]["knee_from_segments"]["near"]
    assert len(per["per_subject"]) == 5
    assert len(per["per_subject_bias"]) == 5


def test_aggregates_never_name_a_subject_and_never_stand_in_at_small_n():
    for f in sorted((REPO / "results").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        block = d.get(R.BLOCK)
        if not block:
            continue
        assert not re.search(r"Subject_\d+", json.dumps(block)), f.name
        for path, entry in block["fields"].items():
            if entry["n_subjects"] < 3:
                assert isinstance(entry["aggregate"], str), (f.name, path)


def test_the_redactor_removes_only_inside_a_subject_subtree():
    doc = {"seconds": 9.0,                               # population: kept
           "per_subject": {"Subject_1": {"seconds": 4.0, "mae": 5.0,
                                         "viewpoint": {"PG1": {
                                             "view_ratio": 0.7,
                                             "n_frames_scored": 300}}}},
           "clips": [{"subject": "Subject_2", "ms_per_frame": 600.0,
                      "err": {"near": {"knee": {"mae": 7.0},
                                       "knee_gt_range_deg": [10, 90]}}}]}
    removed = R.redact(doc)
    assert doc["seconds"] == 9.0
    s1 = doc["per_subject"]["Subject_1"]
    assert s1 == {"mae": 5.0, "viewpoint": {"PG1": {"n_frames_scored": 300}}}
    assert doc["clips"][0] == {"subject": "Subject_2",
                               "err": {"near": {"knee": {"mae": 7.0}}}}
    assert len(removed) == 4
