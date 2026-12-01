"""YOLO format: a .txt per image, one box per line "<class> <cx> <cy> <w> <h>", normalized to 0..1.

Two dataset layouts are read:
    data.yaml dataset   a data.yaml whose train / val (/ test) point at image folders; labels sit next to
                        the images, or in a labels/ folder mirroring images/
    CVAT task           what CVAT exports as YOLO 1.1: obj.names + obj_train_data/ with images and labels
"""
from pathlib import Path

import yaml

from core.dataprep.formats import SPLIT_NAMES, IMAGE_EXTS


def is_dataset(folder):
    """True for a data.yaml dataset or a CVAT YOLO 1.1 task (obj.names alone is not enough: Darknet
    leftovers sit next to CVAT XML eval sets too)."""
    folder = Path(folder)
    return (folder / "data.yaml").exists() or is_cvat_task(folder)


def is_cvat_task(folder):
    """True for a CVAT YOLO 1.1 export: obj.names plus obj_train_data/."""
    return (folder / "obj.names").exists() and (folder / "obj_train_data").is_dir()


def read(folder):
    """Samples of the dataset; every box counts, whatever its class (the store is single-class)."""
    folder = Path(folder)
    if is_cvat_task(folder):
        return [sample(img, "", folder.name) for img in images_under(folder / "obj_train_data")]
    spec = yaml.safe_load((folder / "data.yaml").read_text())
    out = []
    for key in ("train", "val", "test"):
        if spec.get(key):
            d = split_dir(folder, spec[key])
            out += [sample(img, SPLIT_NAMES[key], d.name) for img in images_under(d)]
    return out


def split_dir(folder, path):
    """data.yaml paths may be relative to the yaml, absolute from another machine, or just the folder name."""
    p = Path(path)
    for cand in (folder / p, p, folder / p.name):
        if cand.is_dir():
            return cand
    raise SystemExit(f"{folder}/data.yaml: split folder {path!r} not found")


def images_under(d):
    """Every image in a folder tree, sorted."""
    return sorted(p for p in Path(d).rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def label_of(img):
    """The image's .txt: next to it, or in the labels/ folder that mirrors images/."""
    side = img.with_suffix(".txt")
    if side.exists() or "images" not in img.parts:
        return side
    parts = list(img.parts)
    parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
    return Path(*parts).with_suffix(".txt")


def sample(img, split, group):
    """One sample: the image, the boxes of its label file, its split and group."""
    label = label_of(img)
    lines = label.read_text().splitlines() if label.exists() else []
    boxes = [tuple(map(float, line.split()[1:5])) for line in lines if len(line.split()) >= 5]
    return {"image": img, "boxes": boxes, "split": split, "group": group}
