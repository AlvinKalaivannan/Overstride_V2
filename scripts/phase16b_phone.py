"""Phase 16B: how accurate the tool is on iPhone footage.

MoVi filmed its participants with a hand-held iPhone 7 (CP1) while motion
capture ran. Phase 15 refused to score those clips because the phone has its
own clock. Here the phone is placed on the lab camera's clock by matching how
much the PICTURE moves, over the whole recording with the jogging removed. No
joint, no angle and no mocap value enters the timing. Rules, fixed before the
test clips were downloaded: `results/phase16b.md`.

NOT a held-out test: the people are spent, only their phone clips are new.

Run: .venv/Scripts/python.exe scripts/phase16b_phone.py --fetch
     ... --run --subjects 10 11 --cams CP1 PG1 --threads 7
     ... --report
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

import phase15_movi as movi  # noqa: E402
from phase12_scan import subject_bootstrap_ci  # noqa: E402
from phase15_checks import (angle_mask, camera_pose, to_camera,  # noqa: E402
                            to_h36m)
from phase15d_run import EST_UP, stats  # noqa: E402
from phase15d_segments import segment_angles  # noqa: E402
from phase3_angles import H36M  # noqa: E402

OUT = REPO / "results" / "phase16b_phone.json"
CACHE = REPO / "data" / "movi" / "phase16b"          # gitignored
QUANTITIES = ("knee_from_segments", "thigh")
WORLD_UP = np.array([0.0, 0.0, 1.0])

DEV = "1"                                            # the method was built here
TEST = ("10", "11", "12", "13", "15", "16", "17", "18", "19", "2")
# Dataverse file id and md5, from the dataset's public listing
CLIPS = {"10": (86029, "28fcc41be50017fb7bd20a6a05573a18"),
         "11": (85934, "d3f20d9f640bd347d412198801207332"),
         "12": (85877, "a21d7458e4479105696e9fbbe323dd4d"),
         "13": (85984, "40a226ba9494d0557c3ae53c80a7fce7"),
         "15": (86035, "54ff37ab906684cfa761b134b4c454be"),
         "16": (85986, "fa365ccd5c357a1445c767090e91a493"),
         "17": (85772, "1570eee1314a32d4749d1dc7b3dabe0c"),
         "18": (85885, "be291bec2f93dfe9caeae626aa040379"),
         "19": (85995, "1cc599d122cd7b9b2c6972cf538615b2"),
         "2": (85991, "3d429b095ecd77215cb1d6452fd49153")}

# Timing acceptance, fixed in results/phase16b.md
MIN_LEAD = 0.20          # best alignment's r minus the next best's
SEGMENT = 400            # frames; pieces that must agree with the whole
SEGMENT_TOL = 1.5        # frames
MIN_AGREE = 0.60         # share of pieces that must agree


def video(cam: str, s: str) -> Path:
    return movi.MOVI / (f"F_CP1_Subject_{s}.mp4" if cam == "CP1"
                        else f"F_{cam}_Subject_{s}_L.avi")


# ---- download ------------------------------------------------------------
def fetch_one(s: str) -> str:
    fid, md5 = CLIPS[s]
    dest = video("CP1", s)
    if dest.exists():
        return f"{dest.name}: already here"
    part, h = dest.with_suffix(".part"), hashlib.md5()
    req = urllib.request.Request(
        f"https://borealisdata.ca/api/access/datafile/{fid}",
        headers={"User-Agent": "python-client"})
    with urllib.request.urlopen(req, timeout=300) as r, open(part, "wb") as f:
        while b := r.read(1 << 20):
            f.write(b)
            h.update(b)
    if h.hexdigest() != md5:
        return f"{dest.name}: CHECKSUM MISMATCH, left as {part.name}"
    part.replace(dest)
    return f"{dest.name}: ok"


# ---- timing: picture motion only ------------------------------------------
def picture_motion(path: Path) -> tuple[np.ndarray, float]:
    """One number per frame: how much the picture changed since the last one."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps, prev, out = float(cap.get(cv2.CAP_PROP_FPS)), None, []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(f, (160, 120),
                                    interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            d = np.abs(g - prev)
            out.append(float(np.where(d > 8, d, 0).mean()))
        prev = g
    e = np.log(np.array([out[0]] + out) + 0.05)
    return e - np.convolve(e, np.ones(31) / 31, "same"), fps


def align(x: np.ndarray, y: np.ndarray, use: np.ndarray, rate: float):
    """Offset o maximizing corr(x[i], y[i * rate + o]) over i in `use`.

    Returns (offset with a parabolic sub-frame step, r, next-best r).
    """
    i = np.flatnonzero(use)
    lags = np.arange(-int(i[0] * rate), int(len(y) - 1 - i[-1] * rate))
    a = (x[i] - x[i].mean()) / x[i].std()
    r = np.empty(len(lags))
    grid = np.arange(len(y))
    for k, o in enumerate(lags):
        z = np.interp(i * rate + o, grid, y)
        r[k] = np.mean(a * (z - z.mean()) / (z.std() + 1e-9))
    k = int(np.argmax(r))
    step = 0.0
    if 0 < k < len(r) - 1:
        step = 0.5 * (r[k - 1] - r[k + 1]) / (r[k - 1] - 2 * r[k] + r[k + 1])
    rest = np.delete(r, np.arange(max(0, k - 8), min(len(r), k + 9)))
    return float(lags[k] + step), float(r[k]), float(rest.max())


def timing(s: str, cam: str = "CP1") -> dict:
    """Place `cam` on PG1's clock. The jogging window is never looked at."""
    f = CACHE / f"timing_{cam}_{s}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    v = movi.load_v3d(movi.MOCAP / f"F_v3d_Subject_{s}.mat")
    _, f30, _ = movi.jogging_window(v)
    x, fx = picture_motion(video("PG1", s))
    y, fy = picture_motion(video(cam, s))
    rate = fy / fx
    use = np.zeros(len(x), bool)
    use[int(v["flags30"].min()):int(v["flags30"].max())] = True
    use[int(f30[0]) - 5:int(f30[1]) + 6] = False
    o, r, second = align(x, y, use, rate)
    pieces = []
    idx = np.flatnonzero(use)
    for a in range(idx[0], idx[-1] - SEGMENT, SEGMENT // 2):
        w = np.zeros(len(x), bool)
        w[a:a + SEGMENT] = True
        if (w & ~use).any():
            continue
        # searched near the whole-recording answer: does this piece agree?
        near = np.arange(max(0, int(a * rate + o) - 60),
                         min(len(y), int((a + SEGMENT) * rate + o) + 60))
        po, _, _ = align(x[a:a + SEGMENT], y[near],
                         np.ones(SEGMENT, bool), rate)
        pieces.append(po + near[0] - a * rate - o)
    p = np.array(pieces)
    agree = float((np.abs(p) <= SEGMENT_TOL).mean())
    out = {"offset": o, "rate": rate, "r": r, "next_best_r": second,
           "pieces": p.tolist(), "agree": agree,
           "accepted": bool(r - second >= MIN_LEAD and agree >= MIN_AGREE)}
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out), encoding="utf-8")
    return out


# ---- the tool, unchanged ---------------------------------------------------
def run(s: str, cam: str, lifter) -> None:
    from overstride.analyze import analyze_frames
    from overstride.checks import post_detect_checks, verdict
    f = CACHE / f"{cam}_{s}.npz"
    if f.exists():
        return
    v = movi.load_v3d(movi.MOCAP / f"F_v3d_Subject_{s}.mat")
    _, f30, _ = movi.jogging_window(v)
    a, b = int(f30[0]), int(f30[1])
    if cam == "CP1":
        t = timing(s)
        if not t["accepted"]:
            print(f"  {s} {cam}: timing not accepted, not scored")
            return
        a, b = (int(round(k * t["rate"] + t["offset"])) for k in (a, b))
    frames, fps, _ = movi.decode_range(video(cam, s), a, b)
    # near side is only a label here; scoring takes it from geometry
    r = analyze_frames(frames, fps, lifter, "right")
    checks = post_detect_checks(r.kp2d, r.detected, r.detect_meta, fps)
    np.savez(f, kp=r.kp2d, est=r.est3d, det=r.detected, legs=r.legs_ok,
             start=a, wh=(r.width, r.height), verdict=verdict(checks),
             checks=json.dumps([[c.name, c.status] for c in checks]))
    print(f"  {s} {cam}: {len(frames)} frames, {verdict(checks)}", flush=True)


# ---- scoring ----------------------------------------------------------------
def fitted_depth(kp: np.ndarray, ref: np.ndarray, wh) -> np.ndarray:
    """Depth of every joint from a pinhole fit of detected 2D to the mocap 3D.

    The phone ships no calibration. This only labels which leg is nearer and
    how side-on the view is, and is tested on PG1, where the calibrated answer
    is known. Knees and ankles only: the detector's hip is not the mocap's hip.
    """
    import cv2
    cv2.setRNGSeed(0)
    J = [H36M[f"{a}_{b}"] for a in "lr" for b in ("knee", "ankle")]
    X = ref[:, J].reshape(-1, 3)
    x = kp[:, J, :2].reshape(-1, 2)
    ok = np.isfinite(X).all(1) & (np.abs(x).sum(1) > 0)
    X, x = X[ok].astype(np.float64), x[ok].astype(np.float64)
    best = None
    for f in np.linspace(0.6, 2.0, 15) * max(wh):
        K = np.array([[f, 0, wh[0] / 2], [0, f, wh[1] / 2], [0, 0, 1.0]])
        good, rv, tv, inl = cv2.solvePnPRansac(
            X, x, K, None, iterationsCount=500, reprojectionError=15,
            flags=cv2.SOLVEPNP_SQPNP)
        if not good or inl is None:
            continue
        rv, tv = cv2.solvePnPRefineLM(X[inl[:, 0]], x[inl[:, 0]], K, None,
                                      rv, tv)
        p = cv2.projectPoints(X, rv, tv, K, None)[0].reshape(-1, 2)
        e = np.median(np.linalg.norm(p - x, axis=1))
        if best is None or e < best[0]:
            best = (e, cv2.Rodrigues(rv)[0], tv.reshape(3))
    _, R, t = best
    return (ref @ R.T + t)[:, :, 2]


def left_nearer(depth: np.ndarray) -> np.ndarray:
    return depth[:, H36M["l_hip"]] < depth[:, H36M["r_hip"]]


def score(s: str, cam: str, shift: float = 0.0) -> dict | None:
    f = CACHE / f"{cam}_{s}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    v = movi.load_v3d(movi.MOCAP / f"F_v3d_Subject_{s}.mat")
    _, f30, f120 = movi.jogging_window(v)
    G = to_h36m(v)
    i = np.arange(len(z["est"])) + int(z["start"])
    if cam == "CP1":
        t = timing(s)
        i = (i + shift - t["offset"]) / t["rate"]
    # the nearest measured mocap frame (at most 4 ms away), never interpolated
    mk = np.round(f120[0] + movi.MOCAP_PER_VIDEO * (i - f30[0])).astype(int)
    inside = (mk >= 0) & (mk < len(G))
    ref = G[np.clip(mk, 0, len(G) - 1)]
    fd = fitted_depth(np.where(z["det"][:, None, None], z["kp"], 0),
                      np.where(inside[:, None, None], ref, np.nan), z["wh"])
    depth, agree = fd, None
    if cam == "PG1":
        R, tv, _ = camera_pose("PG1")
        depth = to_camera(ref, R, tv)[:, :, 2]
        ok = inside & np.isfinite(depth[:, H36M["l_hip"]]
                                  + depth[:, H36M["r_hip"]])
        agree = float((left_nearer(fd) == left_nearer(depth))[ok].mean())
    hips = ref[:, H36M["l_hip"]] - ref[:, H36M["r_hip"]]
    dz = depth[:, H36M["l_hip"]] - depth[:, H36M["r_hip"]]
    # 1 when the camera is exactly side-on to the hips, 0 when head-on
    side_on = np.abs(dz) / np.linalg.norm(hips, axis=1)
    out = {"frames": int(inside.sum()), "detected": int(z["det"].sum()),
           "side_on": float(np.nanmean(side_on[inside])),
           "near_label_agreement": agree,
           "legs_misread": float((~z["legs"]).mean()),
           "verdict": str(z["verdict"]), "checks": json.loads(str(z["checks"]))}

    diff, keep = {}, {}
    for side in "lr":
        e = segment_angles(z["est"], side, EST_UP)
        g = segment_angles(ref, side, WORLD_UP)
        keep[side] = inside & z["det"] & angle_mask(ref, side)
        diff[side] = {q: (e[q], g[q]) for q in QUANTITIES}
    ln = left_nearer(depth)
    # the frozen phases' rule, NaN handling included
    clip_near = ("l" if np.nanmean(depth[inside, H36M["l_hip"]])
                 < np.nanmean(depth[inside, H36M["r_hip"]]) else "r")
    clip_far = "r" if clip_near == "l" else "l"
    is_near = {"l": ln, "r": ~ln}

    def cell(rule, extra=True):
        """rule(side) -> frames in which that leg counts for this limb."""
        c = {}
        for q in QUANTITIES:
            e = np.concatenate([diff[x][q][0][keep[x] & rule(x) & extra]
                                for x in "lr"])
            g = np.concatenate([diff[x][q][1][keep[x] & rule(x) & extra]
                                for x in "lr"])
            c[q] = stats(e, g)
        return c

    out["near"] = cell(lambda x: is_near[x])
    out["far"] = cell(lambda x: ~is_near[x])
    out["near_legs_ok"] = cell(lambda x: is_near[x], z["legs"])
    out["far_legs_ok"] = cell(lambda x: ~is_near[x], z["legs"])
    out["near_whole_clip"] = cell(lambda x: np.full(len(ln), x == clip_near))
    out["far_whole_clip"] = cell(lambda x: np.full(len(ln), x == clip_far))
    return out


def summary(vals) -> dict:
    lo, hi = subject_bootstrap_ci(vals)
    return {"mean": float(np.mean(vals)), "ci95": [lo, hi], "n": len(vals)}


def report() -> dict:
    rows, excluded = {}, {}
    for s in (DEV,) + TEST:
        mat = movi.MOCAP / f"F_v3d_Subject_{s}.mat"
        ok, chk = movi.preregistered_checks(mat)
        t = timing(s)
        if not ok:
            excluded[s] = "; ".join(map(str, chk["failed_checks"].values()))
        elif not t["accepted"]:
            excluded[s] = "timing could not be recovered"
        else:
            rows[s] = {c: score(s, c) for c in ("CP1", "PG1")}
            missing = [c for c, r in rows[s].items() if r is None]
            if missing:
                raise SystemExit(f"Subject_{s}: not run yet: {missing}")
    test = [s for s in TEST if s in rows]
    if len(test) < 3:
        raise SystemExit(f"only {len(test)} subjects could be scored")
    out = {"what": "The demo pipeline, unchanged, on MoVi's hand-held iPhone 7 "
                   "(CP1) and on the lab camera (PG1), same jogging trials.",
           "role": "NOT held-out: spent participants, phone clips never opened "
                   "before the rules in results/phase16b.md were committed.",
           "test_subjects": test, "excluded": excluded,
           "pooled": {}, "phone_minus_lab": {}, "one_frame_shift": {},
           "legs_ok_only": {}, "accepted_by_tool": {}, "whole_clip_label": {}}
    accepted = [s for s in test if rows[s]["CP1"]["verdict"] != "refuse"]
    shifted = {d: {s: score(s, "CP1", d) for s in test} for d in (-1, 1)}
    for q in QUANTITIES:
        for limb in ("near", "far"):
            k = f"{q}/{limb}"
            get = lambda s, c, l=limb: rows[s][c][l][q]["mae"]  # noqa: E731
            cp = [get(s, "CP1") for s in test]
            out["pooled"][k] = {
                "phone": summary(cp) | {"bias": float(np.mean(
                    [rows[s]["CP1"][limb][q]["bias"] for s in test]))},
                "lab": summary([get(s, "PG1") for s in test])}
            d = [get(s, "CP1") - get(s, "PG1") for s in test]
            out["phone_minus_lab"][k] = summary(d) | {
                "phone_worse": int(sum(x > 0 for x in d))}
            out["one_frame_shift"][k] = {
                str(j): float(np.mean([shifted[j][s][limb][q]["mae"]
                                       for s in test])) for j in (-1, 1)}
            out["legs_ok_only"][k] = summary(
                [get(s, "CP1", limb + "_legs_ok") for s in test])
            out["whole_clip_label"][k] = {
                c: summary([get(s, c, limb + "_whole_clip") for s in test])
                for c in ("CP1", "PG1")}
            if accepted:
                out["accepted_by_tool"][k] = summary(
                    [get(s, "CP1") for s in accepted])
    out["accepted_subjects"] = accepted
    out["near_label_agreement_on_lab_camera"] = {
        s: rows[s]["PG1"]["near_label_agreement"] for s in rows}
    out["side_on"] = {c: float(np.mean([rows[s][c]["side_on"] for s in test]))
                      for c in ("CP1", "PG1")}
    # quality of the timing only: offsets and frame counts are recording
    # details and stay out of the repo
    out["timing"] = {s: {k: round(timing(s)[k], 3) for k in
                         ("r", "next_best_r", "agree")} for s in
                     (DEV,) + TEST}
    known = timing(DEV, "PG2")
    out["timing_known_answer_error_frames"] = round(known["offset"], 3)
    out["per_subject"] = rows
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--subjects", nargs="+", default=[DEV, *TEST])
    ap.add_argument("--cams", nargs="+", default=["CP1", "PG1"])
    ap.add_argument("--threads", type=int)
    a = ap.parse_args()
    if a.fetch:
        with ThreadPoolExecutor(4) as ex:
            for line in ex.map(fetch_one, [s for s in a.subjects if s in CLIPS]):
                print(line, flush=True)
    if a.timing:
        for s in a.subjects:
            t = timing(s)
            print(f"  {s}: r {t['r']:.2f}, next {t['next_best_r']:.2f}, "
                  f"pieces agree {t['agree']:.0%}, accepted {t['accepted']}",
                  flush=True)
    if a.run:
        import torch
        if a.threads:
            torch.set_num_threads(a.threads)
        from phase3_infer import load_model
        from phase7_inference_fix import CKPT_FOR
        lifter = load_model(CKPT_FOR["coco"], "base")
        for s in a.subjects:
            for c in a.cams:
                run(s, c, lifter)
    if a.report:
        r = report()
        OUT.write_text(json.dumps(r, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in r.items() if k != "per_subject"},
                         indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
