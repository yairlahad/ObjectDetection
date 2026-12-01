"""COCO detection format: one JSON per split listing images, boxes (x, y, w, h in pixels) and categories.

Category ids start at 1, as in COCO: store class i is category i + 1.
"""
import json

from core.dataprep import store
from core.dataprep.formats import link_images


def categories(classes):
    """COCO category list of the store's classes: ids from 1, so store class i is category i + 1."""
    return [{"id": i + 1, "name": n, "supercategory": "objects"} for i, n in enumerate(classes)]


def to_coco(root, rows, classes):
    """COCO dict of the given store rows; image id = store id, file_name = the store image's name."""
    images, anns = [], []
    for r in rows:
        w, h = int(r["width"]), int(r["height"])
        images.append({"id": int(r["id"]), "file_name": store.image_file(root, r).name, "width": w, "height": h})
        for box in store.read_boxes(root, r):
            x, y, bw, bh = store.to_pixels(box, w, h)
            anns.append({"id": len(anns) + 1, "image_id": int(r["id"]), "category_id": box[0] + 1,
                         "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 0})
    return {"images": images, "annotations": anns, "categories": categories(classes)}


def write_split(root, rows, classes, out_dir, json_name, extra_categories=()):
    """out_dir/ with the split's images and out_dir/<json_name>. extra_categories are added to the
    category list as given (e.g. a trainer's dummy id 0)."""
    out_dir = link_images(root, rows, out_dir)
    d = to_coco(root, rows, classes)
    d["categories"] = list(extra_categories) + d["categories"]
    (out_dir / json_name).write_text(json.dumps(d))
    return out_dir
