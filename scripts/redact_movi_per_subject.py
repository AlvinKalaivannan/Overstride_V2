"""Remove MoVi per-subject values that describe the PARTICIPANT or the
RECORDING from `results/*.json`, keeping per-subject error of the METHOD.

The rule (operator decision, 2026-11-10):

* KEEP per-subject error of the method, keyed by MoVi subject number: MAE,
  bias, SD, r, n frames scored, and the pass/fail verdicts built from them.
  That is a result about the pipeline.
* REMOVE anything describing the participant or the recording: body or
  segment measurements, posture values, frame windows and indices, subject
  distance, marker gap counts, per-subject view ratio or azimuth, per-subject
  timings. Where a claim depends on one, the file keeps an AGGREGATE (n, min,
  median, max across subjects) instead, never keyed by subject, and only when
  n >= 3 -- at n < 3 a min and a max ARE the values.

Removal happens only inside a per-subject subtree (under a `Subject_N` key, or
in a list row tagged with one), so a population-level field of the same name
is untouched. Idempotent: a second run finds nothing to remove.

    .venv/Scripts/python.exe scripts/redact_movi_per_subject.py [--check]

`--check` changes nothing and exits 1 if anything would be removed; the test
suite runs it so a regenerated phase-15 file cannot quietly bring them back.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
SUBJ = re.compile(r"^Subject_\d+$")
BLOCK = "_per_subject_detail_removed"
DATE = "2026-11-10"

# (pattern on the subject-relative path, category, aggregate?)
# Frame indices and windows are never aggregated: a median frame index is
# meaningless, and the claim never rested on one.
RULES = (
    # the recording: length, windows, indices, protocol order
    (r"(^|/)n_markers$", "recording", True),
    (r"(^|/)n_frames_mocap$", "recording", True),
    (r"(^|/)n_frames_jogging_mocap$", "recording", True),
    (r"(^|/)motions_list$", "recording", False),
    (r"(^|/)jogging_index(_0based)?$", "frame window / index", False),
    (r"(^|/)excluded_running_in_spot_index_0based$", "frame window / index",
     False),
    (r"(^|/)jogging_frames$", "frame window / index", False),
    (r"(^|/)mocap_frames$", "frame window / index", False),
    (r"(^|/)video_meta/range_requested$", "frame window / index", False),
    (r"(^|/)video_meta/(n_frames_from_file|n_decoded)$", "recording", True),
    (r"(^|/)n_video_frames$", "recording", True),
    (r"(^|/)check5_sync/(median_flag_ratio|max_abs_dev_from_4)$",
     "recording", True),
    (r"(^|/)detector_meta/frames_crowded$", "recording", True),
    # marker gaps
    (r"(^|/)gap_sentinel/(n_frames|n_frames_with_a_gap_in_any_mapped_marker|"
     r"fraction_if_excluded_globally|gapped_frames_per_marker)$",
     "marker gaps", True),
    (r"(^|/)gap_sentinel/per_side_for_hip_and_knee/[lr]/"
     r"(n_excluded|fraction_excluded)$", "marker gaps", True),
    # body / segment geometry
    (r"(^|/)h36m_hip_vs_joint_centre_mm/(left|right)$", "body geometry",
     True),
    (r"(^|/)thorax_shift_mm$", "body geometry", True),
    (r"(^|/)THORAX_to_CLAV_mm$", "body geometry", True),
    # posture
    (r"(^|/)check2_convention/knee_flexion_deg$", "posture", True),
    (r"_gt_range_deg$", "posture", True),
    (r"(^|/)trunk_lean/(deg|sd_deg)$", "posture", True),
    (r"(^|/)h3/regressors$", "posture", False),
    # camera geometry relative to the subject
    (r"(^|/)viewpoint/PG\d/(view_ratio|travel_azimuth_deg|"
     r"travel_azimuth_iqr_deg|distance_to_subject_m)$",
     "view / distance", True),
    (r"(^|/)level_camera_error_deg$", "camera tilt", True),
    # timings
    (r"(^|/)seconds$", "timing", True),
    (r"(^|/)ms_per_frame$", "timing", True),
)
COMPILED = [(re.compile(p), cat, agg) for p, cat, agg in RULES]


def _gen(path: list[str]) -> str:
    return "/".join("<S>" if SUBJ.match(p) else ("[i]" if p.isdigit() else p)
                    for p in path)


def _numeric_leaves(node, prefix=""):
    """Flatten a removed node into (suffix, number) pairs. A 2-element list
    is a range and aggregates element-wise as lo / hi."""
    if isinstance(node, bool) or node is None:
        return
    if isinstance(node, (int, float)):
        yield prefix, float(node)
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from _numeric_leaves(v, f"{prefix}/{k}" if prefix else k)
    elif isinstance(node, list) and len(node) == 2 and all(
            isinstance(x, (int, float)) and not isinstance(x, bool)
            for x in node):
        yield (f"{prefix}/lo" if prefix else "lo"), float(node[0])
        yield (f"{prefix}/hi" if prefix else "hi"), float(node[1])


def redact(doc) -> dict:
    """Remove in place. Returns {generalised path: [category, agg, values]}."""
    removed: dict = {}

    def visit(node, path, rel):
        # rel: the path INSIDE the current subject subtree, or None outside
        if isinstance(node, dict):
            tagged = any(isinstance(v, str) and SUBJ.match(v)
                         for v in node.values())
            if rel is None and tagged:
                rel = []
            for k in list(node):
                child_rel = ([] if rel is None and SUBJ.match(k)
                             else (None if rel is None else rel + [k]))
                if child_rel is not None:
                    r = "/".join(child_rel)
                    hit = next(((c, a) for rx, c, a in COMPILED
                                if r and rx.search(r)), None)
                    if hit:
                        g = _gen(path + [k])
                        entry = removed.setdefault(g, [hit[0], hit[1], []])
                        entry[2].append(node[k])
                        del node[k]
                        continue
                visit(node[k], path + [k], child_rel)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                visit(v, path + [str(i)], None if rel is None else rel + [str(i)])

    visit(doc, [], None)
    return removed


def aggregate(removed: dict) -> dict:
    fields = {}
    for g, (cat, agg, values) in sorted(removed.items()):
        entry = {"category": cat, "n_subjects": len(values)}
        if not agg:
            entry["aggregate"] = "not aggregated: frame indices / protocol"
        elif len(values) < 3:
            entry["aggregate"] = "not reported: n < 3, a range would be the values"
        else:
            cols: dict = {}
            for v in values:
                for suffix, x in _numeric_leaves(v):
                    cols.setdefault(suffix, []).append(x)
            entry["aggregate"] = {
                (s or "value"): {"min": round(min(xs), 4),
                                 "median": round(statistics.median(xs), 4),
                                 "max": round(max(xs), 4), "n": len(xs)}
                for s, xs in sorted(cols.items())}
        fields[g] = entry
    return fields


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    dirty = 0
    for f in sorted(RESULTS.glob("*.json")):
        text = f.read_text(encoding="utf-8")
        if not re.search(r"Subject_\d+", text):
            continue
        doc = json.loads(text)
        removed = redact(doc)
        if not removed:
            continue
        dirty += 1
        n = sum(len(v[2]) for v in removed.values())
        print(f"{f.name}: {n} values in {len(removed)} fields")
        for g in sorted(removed):
            print(f"    - {g}  [{removed[g][0]}]")
        if args.check:
            continue
        block = doc.setdefault(BLOCK, {
            "date": DATE,
            "rule": ("MoVi per-subject values describing the participant or "
                     "the recording were removed; per-subject error of the "
                     "method is kept. Aggregates are across subjects, never "
                     "keyed by one, and omitted at n < 3. See "
                     "scripts/redact_movi_per_subject.py."),
            "fields": {}})
        block["fields"].update(aggregate(removed))
        # the files' own format: indent 2, ASCII-escaped, no final newline
        f.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    if args.check and dirty:
        print(f"\n{dirty} file(s) carry per-subject participant/recording "
              f"values", file=sys.stderr)
        return 1
    if not dirty:
        print("clean: no per-subject participant or recording values")
    return 0


if __name__ == "__main__":
    sys.exit(main())
