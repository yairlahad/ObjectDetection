"""Label formats: how other tools and datasets lay out boxes, in both directions.

The store keeps one format (YOLO .txt per image, core/dataprep/store.py) and is the only source of truth.
    write   store rows -> a format a trainer or scorer reads; derived, never edited (the model adapter picks it)
    read    a dataset folder in a format -> samples for tools/import_data.py

    coco.py      one JSON per split: written for RF-DETR and pycocotools, read from COCO datasets
    yolo.py      a .txt per image: read from data.yaml datasets and CVAT task downloads (YOLO 1.1)
    cvat_xml.py  one XML for a folder of images: read from CVAT exports (e.g. the eval sets)

A sample is a dict: image (path), boxes [(cx, cy, w, h)] normalized to 0..1, split (train / val / test,
or "" when the dataset has none) and group (the dataset's own sub-unit: split folder or task).
"""
from pathlib import Path

from core.dataprep import store

SPLIT_NAMES = {"train": "train", "valid": "val", "val": "val", "test": "test"}  # dataset folder -> store part
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def link_images(root, rows, out_dir):
    """New out_dir/ with a symlink to each row's store image (no copies: the store stays the only data)."""
    root, out_dir = Path(root).resolve(), Path(out_dir)
    out_dir.mkdir(parents=True)
    for r in rows:
        src = store.image_file(root, r)
        (out_dir / src.name).symlink_to(src)
    return out_dir


def reader_of(folder):
    """The format module that can read this dataset folder, or None."""
    from core.dataprep.formats import coco, cvat_xml, yolo

    return next((m for m in (yolo, coco, cvat_xml) if m.is_dataset(Path(folder))), None)


def find_datasets(folder):
    """The folder itself if it is a dataset, else the datasets directly inside it."""
    folder = Path(folder)
    if reader_of(folder):
        return [folder]
    return sorted(d for d in folder.iterdir() if d.is_dir() and reader_of(d))


def images_in(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTS)
