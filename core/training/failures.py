"""Failure cases of a scored model: which fruit it missed and which detections are wrong, frame by frame.

A detection counts when its score >= eval.review_conf (the operating point you want to look at). It is
correct when it overlaps a not yet matched ground-truth box with IoU >= 0.5, highest score first, as
COCO matches. Writes into the eval folder:
    failures.csv   one row per frame, most errors first: boxes, misses, false positives, and the
                   frames.csv columns (recording, light) to see where the errors gather
    failures/      the eval.review_images frames with the most errors: ground truth green, missed fruit
                   orange, false positives red, correct detections blue
"""
import csv
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

from core.dataprep import store

IOU = 0.5
COLORS = {"gt": (0, 200, 0), "missed": (255, 150, 0), "false_positive": (255, 0, 0), "hit": (60, 120, 255)}
FIELDS = ["id", "recording", "light", "frame", "boxes", "detections", "missed", "false_positives"]


def run(root, rows, gt_dict, preds, e, out_dir):
    """Match each frame's detections to its boxes, write failures.csv and draw the worst frames."""
    gts, dets = defaultdict(list), defaultdict(list)
    for a in gt_dict["annotations"]:
        gts[a["image_id"]].append(a["bbox"])
    for p in preds:
        if p["score"] >= e["review_conf"]:
            dets[p["image_id"]].append((p["bbox"], p["score"]))

    frames = []
    for r in rows:
        i = int(r["id"])
        hits, missed, fps = match(gts[i], dets[i])
        frames.append((len(missed) + len(fps), r, hits, missed, fps))
    frames.sort(key=lambda f: -f[0])

    with open(out_dir / "failures.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for _, r, hits, missed, fps in frames:
            w.writerow({**{k: r[k] for k in FIELDS[:4]}, "boxes": len(gts[int(r["id"])]),
                        "detections": len(hits) + len(fps), "missed": len(missed), "false_positives": len(fps)})

    img_dir = out_dir / "failures"
    img_dir.mkdir(exist_ok=True)
    for n_err, r, hits, missed, fps in frames[:e["review_images"]]:
        if n_err:
            draw(root, r, gts[int(r["id"])], hits, missed, fps, img_dir)
    total = defaultdict(int)
    for _, _, hits, missed, fps in frames:
        total["missed"] += len(missed)
        total["false_positives"] += len(fps)
    print(f"failures at score >= {e['review_conf']}: {total['missed']} missed, "
          f"{total['false_positives']} false positives -> {out_dir / 'failures.csv'}")


def match(gt_boxes, dets):
    """Greedy matching of one frame. Returns (hit detections, missed gt boxes, false positive detections)."""
    taken, hits, fps = assign(gt_boxes, dets)
    return hits, [b for j, b in enumerate(gt_boxes) if j not in taken], fps


def assign(gt_boxes, dets):
    """Greedy matching of one frame, highest score first. Returns (indices of found gt boxes, hits, false positives)."""
    dets = sorted(dets, key=lambda d: -d[1])
    taken, hits, fps = set(), [], []
    ious = iou(np.array([d[0] for d in dets]).reshape(-1, 4), np.array(gt_boxes).reshape(-1, 4))
    for k, d in enumerate(dets):
        free = [j for j in np.argsort(-ious[k]) if j not in taken and ious[k, j] >= IOU] if len(gt_boxes) else []
        if free:
            taken.add(free[0])
            hits.append(d)
        else:
            fps.append(d)
    return taken, hits, fps


def iou(a, b):
    """IoU matrix of two (N, 4) and (M, 4) arrays of COCO boxes (x, y, w, h)."""
    ax2, ay2, bx2, by2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2) - np.maximum(a[:, 0, None], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2) - np.maximum(a[:, 1, None], b[:, 1]), 0, None)
    inter = iw * ih
    return inter / np.maximum((a[:, 2] * a[:, 3])[:, None] + b[:, 2] * b[:, 3] - inter, 1e-9)


def draw(root, row, gt_boxes, hits, missed, fps, out_dir):
    """Save the frame with its boxes coloured by outcome, named <errors>_<id>.jpg so the worst sort first."""
    img = Image.open(store.image_file(root, row)).convert("RGB")
    d = ImageDraw.Draw(img)
    rect = lambda b, c, w: d.rectangle([b[0], b[1], b[0] + b[2], b[1] + b[3]], outline=c, width=w)
    for b in gt_boxes:
        rect(b, COLORS["gt"], 1)
    for b in missed:
        rect(b, COLORS["missed"], 3)
    for b, _ in hits:
        rect(b, COLORS["hit"], 1)
    for b, s in fps:
        rect(b, COLORS["false_positive"], 3)
        d.text((b[0], max(b[1] - 10, 0)), f"{s:.2f}", fill=COLORS["false_positive"])
    img.save(out_dir / f"{len(missed) + len(fps):03d}_{store.stem(row['id'])}.jpg", quality=90)
