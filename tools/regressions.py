"""Backward-compatibility check: what an older model found that a newer one now misses, fruit by fruit.

    python3 -m tools.regressions runs/<old> runs/<new> [--split val] [--conf 0.5]

Both runs must be evaluated on the same split (eval step), so their gt.json and preds.json cover the same
frames; nothing is re-run. At the operating threshold --conf (default: the new run's eval.review_conf),
each ground-truth box is matched as in core/training/failures.py and counted as:
    kept     both models find it
    lost     the old model finds it, the new one misses it  (the regression)
    gained   the new model finds it, the old one missed it
plus each model's false positives. Printed overall and per slice (eval.slices), and written per frame,
most lost first, to <new>/eval/<split>/regressions_vs_<old>.csv for review in the OD viewer.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from core import load_cfg, runs
from core.dataprep import store
from core.training.failures import assign

COUNTS = ["boxes", "kept", "lost", "gained", "fp_old", "fp_new"]


def main():
    """Compare the two runs' detections frame by frame, print the totals and write the per-frame csv."""
    a = parse_args()
    cfg = load_cfg(runs.config_file(a.new))
    conf = a.conf if a.conf is not None else cfg["eval"]["review_conf"]
    gt, old, new = (load(r, a.split, f) for r, f in [(a.new, "gt"), (a.old, "preds"), (a.new, "preds")])
    rows = {int(r["id"]): r for r in store.read_frames(cfg["store"])}

    gts = boxes_by_frame(gt["annotations"])
    frames = {i: compare(gts[i], detections(old, conf)[i], detections(new, conf)[i])
              for i in (img["id"] for img in gt["images"])}
    report(frames, rows, cfg["eval"]["slices"], conf)
    out = runs.eval_dir(a.new, a.split) / f"regressions_vs_{Path(a.old).name}.csv"
    write_csv(out, frames, rows)
    print(f"\nper frame, most lost first -> {out}")


def compare(gt_boxes, old_dets, new_dets):
    """Counts of one frame: which gt boxes each model finds, and each model's false positives."""
    found_old, _, fp_old = assign(gt_boxes, old_dets)
    found_new, _, fp_new = assign(gt_boxes, new_dets)
    return {"boxes": len(gt_boxes), "kept": len(found_old & found_new), "lost": len(found_old - found_new),
            "gained": len(found_new - found_old), "fp_old": len(fp_old), "fp_new": len(fp_new)}


def report(frames, rows, slices, conf):
    """Print the totals overall and per slice value."""
    groups = {"overall": list(frames)}
    for col in slices:
        for i in frames:
            if rows[i][col]:
                groups.setdefault(f"{col}={rows[i][col]}", []).append(i)
    width = max(len(g) for g in groups) + 2
    print(f"at score >= {conf}, IoU 0.5 (lost = old found it, new misses it)")
    print(f"{'':{width}s}" + "".join(f"{c:>9s}" for c in COUNTS))
    for name, ids in groups.items():
        t = total(frames[i] for i in ids)
        print(f"{name:{width}s}" + "".join(f"{t[c]:>9d}" for c in COUNTS))


def total(counts):
    """Sum of per-frame counts."""
    t = defaultdict(int)
    for c in counts:
        for k, v in c.items():
            t[k] += v
    return t


def write_csv(path, frames, rows):
    """One row per frame, most lost boxes first, with the frame's recording and light."""
    keys = ["id", "recording", "light", "frame"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys + COUNTS)
        w.writeheader()
        for i, c in sorted(frames.items(), key=lambda kv: (-kv[1]["lost"], -kv[1]["fp_new"])):
            w.writerow({**{k: rows[i][k] for k in keys}, **c})


def load(run, split, name):
    """A run's saved gt.json or preds.json of one split."""
    p = runs.eval_dir(run, split) / f"{name}.json"
    if not p.exists():
        raise SystemExit(f"no {p}: run the eval step on {split!r} for {run} first")
    return json.loads(p.read_text())


def boxes_by_frame(annotations):
    """{image_id: [bbox, ...]} of the ground truth."""
    out = defaultdict(list)
    for a in annotations:
        out[a["image_id"]].append(a["bbox"])
    return out


def detections(preds, conf):
    """{image_id: [(bbox, score), ...]} of the detections at or above the threshold."""
    out = defaultdict(list)
    for p in preds:
        if p["score"] >= conf:
            out[p["image_id"]].append((p["bbox"], p["score"]))
    return out


def parse_args():
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("old", help="the run to stay compatible with (e.g. the deployed model)")
    p.add_argument("new", help="the candidate run")
    p.add_argument("--split", default="val", help="eval split both runs were scored on (default: val)")
    p.add_argument("--conf", type=float, help="operating threshold (default: the new run's eval.review_conf)")
    return p.parse_args()


if __name__ == "__main__":
    main()
