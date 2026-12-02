"""Score a trained model on a store part, overall and per slice.

eval.runtime picks what runs the model: pytorch (default) loads the trained checkpoint through the model
adapter's predictor, like helloSeg's test step; onnx runs <run>/export/model.onnx (export step first)
through core/training/runner.py, the way All-Deep's scorer does, so the numbers compare with its models.
Scored with pycocotools:
    AP50, AP50-95             the usual detection scores
    AP50 small/medium/large   by box size (COCO bins; inspect shows how many train boxes each bin has)
    recall @ precision >= p   how much fruit the model still finds when at most 1 - p of its detections
                              may be wrong (the attack-point operating point of TEV-10040), read from
                              COCO's interpolated precision at IoU 0.5.
    per slice                 the same scores for each value of each frames.csv column in eval.slices
                              (e.g. light: day / night), to see where the model fails, not only how much.
Writes metrics.json, pr50.png (precision vs recall), gt.json and preds.json (COCO results) into <run>/eval/<split>/, plus the failure
cases there (core/training/failures.py).

Iterate on val; score test once, on the model you finally pick. Choosing by test scores slowly fits
the model to test, and its score stops being honest.
"""
import contextlib
import io
import json

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from core import runs, timing
from core.dataprep import store
from core.dataprep.formats import coco
from core.training import failures, models
from core.training.runner import Detector, nms, read_rgb

CATEGORY = 1  # the export outputs one class: store class 0 = COCO category 1 (core/dataprep/formats/coco.py)


def run(cfg, run, split=None):
    """Score the run's model on one store part; save metrics, predictions and failure cases."""
    root, e = cfg["store"], cfg["eval"]
    split = split or e["split"]
    rows = store.by_part(store.read_frames(root))[split]
    if not rows:
        raise SystemExit(f"no frames in part {split!r}")
    gt_dict = coco.to_coco(root, rows, cfg["classes"])
    preds = predict(cfg, run, rows)
    out = runs.eval_dir(run, split)
    (out / "gt.json").write_text(json.dumps(gt_dict))
    (out / "preds.json").write_text(json.dumps(preds))

    gt = load_gt(gt_dict)
    dt = quiet(gt.loadRes, preds) if preds else None
    subsets = {"overall": [r["id"] for r in rows]}
    for col in e["slices"]:
        for value in sorted({r[col] for r in rows if r[col]}):
            subsets[f"{col}={value}"] = [r["id"] for r in rows if r[col] == value]
    evs = {name: evaluator(gt, dt, ids, e["max_dets"]) for name, ids in subsets.items()}
    results = {name: scores(gt, evs[name], ids, e["min_precision"]) for name, ids in subsets.items()}
    metrics = {"split": split, "overall": results.pop("overall"), "slices": results}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_pr(evs, e["min_precision"], out / "pr50.png")
    report(metrics, e["min_precision"])
    failures.run(root, rows, gt_dict, preds, e, out)
    return metrics


def predict(cfg, run, rows):
    """COCO results of the scored model (eval.runtime) on the rows; same threshold and NMS either way."""
    root, e = cfg["store"], cfg["eval"]
    detect = detector(cfg, run)
    preds = []
    for r in rows:
        for x, y, w, h, s in detect(read_rgb(store.image_file(root, r)), e["conf_thr"], e["nms_thr"]):
            preds.append({"image_id": int(r["id"]), "category_id": CATEGORY, "bbox": [x, y, w, h], "score": s})
    timing.log(f"{len(preds)} detections on {len(rows)} frames")
    return preds


def detector(cfg, run):
    """f(rgb, conf_thr, nms_thr) -> [(x, y, w, h, score)] for the checkpoint or the exported ONNX."""
    if cfg["eval"]["runtime"] == "onnx":
        if not runs.onnx_file(run).exists():
            raise SystemExit(f"no {runs.onnx_file(run)}: run the export step first, or set eval.runtime: pytorch")
        return Detector(runs.onnx_file(run))
    adapter = models.get(cfg["model"]["name"])
    predict_boxes = adapter.predictor(cfg, adapter.checkpoint(cfg, runs.model_dir(run)))

    def detect(rgb, conf_thr, nms_thr):
        """The checkpoint's detections of one frame, after the same NMS the ONNX path uses."""
        dets = predict_boxes(rgb, conf_thr)
        if not dets:
            return []
        xyxy = np.array([[x, y, x + w, y + h] for x, y, w, h, _ in dets], float)
        keep = nms(xyxy, np.array([d[4] for d in dets]), nms_thr)
        return [dets[k] for k in keep]
    return detect


def load_gt(gt_dict):
    """pycocotools ground truth from a COCO dict, without its console output."""
    gt = COCO()
    gt.dataset = gt_dict
    quiet(gt.createIndex)
    return gt


def evaluator(gt, dt, ids, max_dets):
    """pycocotools evaluation of one subset of frames; None when there are no detections at all."""
    if dt is None:
        return None
    ev = COCOeval(gt, dt, "bbox")
    ev.params.imgIds = [int(i) for i in ids]
    ev.params.catIds = [CATEGORY]
    ev.params.maxDets = [1, 10, max_dets]
    quiet(ev.evaluate)
    quiet(ev.accumulate)
    return ev


def scores(gt, ev, ids, min_precision):
    """AP and recall numbers of one subset of frames (all of a part, or one slice)."""
    n_boxes = len(gt.getAnnIds(imgIds=[int(i) for i in ids]))
    base = {"frames": len(ids), "boxes": n_boxes}
    if ev is None:
        return {**base, "ap50": 0.0, "ap50_95": 0.0}
    return {
        **base,
        "ap50": ap(ev, iou=0.5),
        "ap50_95": ap(ev),
        **{f"ap50_{a}": ap(ev, iou=0.5, area=a) for a in ("small", "medium", "large")},
        "max_recall50": float(ev.eval["recall"][0, 0, 0, -1]),
        f"recall50_at_p{min_precision:g}": recall_at_precision(ev, min_precision),
    }


def ap(ev, iou=None, area="all"):
    """Mean precision over COCO's 101 recall points; nan if the slice has no boxes of that kind."""
    p = ev.params
    t = slice(None) if iou is None else [int(np.argmin(np.abs(p.iouThrs - iou)))]
    prec = ev.eval["precision"][t, :, 0, p.areaRngLbl.index(area), -1]
    prec = prec[prec > -1]
    return float(prec.mean()) if prec.size else float("nan")


def recall_at_precision(ev, min_precision):
    """Highest recall at IoU 0.5 whose interpolated precision is still >= min_precision."""
    prec = ev.eval["precision"][0, :, 0, 0, -1]
    ok = np.nonzero(prec >= min_precision)[0]
    return float(ev.params.recThrs[ok[-1]]) if ok.size else 0.0


def plot_pr(evs, min_precision, path):
    """Precision vs recall at IoU 0.5, one curve per subset (overall and each slice); AP50 is the area under it."""
    import matplotlib
    matplotlib.use("Agg")  # files only, no window
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, ev in evs.items():
        if ev is None:
            continue
        prec = ev.eval["precision"][0, :, 0, 0, -1]
        keep = prec > -1
        ax.plot(ev.params.recThrs[keep], prec[keep], lw=2.5 if name == "overall" else 1.2,
                label=f"{name} (AP50 {ap(ev, iou=0.5):.3f})")
    ax.axhline(min_precision, ls="--", lw=0.8, color="grey", label=f"precision {min_precision:g}")
    ax.set(xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1.02), title="Precision vs recall, IoU 0.5")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def quiet(fn, *args):
    """pycocotools prints on every call; show it only with -v."""
    if timing.VERBOSE:
        return fn(*args)
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


def report(metrics, min_precision):
    """Print the metrics table: overall first, then each slice."""
    rap = f"recall50_at_p{min_precision:g}"
    cols = ["ap50", "ap50_95", "ap50_small", "ap50_medium", "ap50_large", rap]
    print(f"{'':22s} {'frames':>6s} {'boxes':>6s} " + " ".join(f"{c:>12s}" for c in cols))
    for name, s in [("overall", metrics["overall"]), *metrics["slices"].items()]:
        print(f"{name:22s} {s['frames']:6d} {s['boxes']:6d} " + " ".join(f"{s.get(c, float('nan')):12.3f}" for c in cols))
