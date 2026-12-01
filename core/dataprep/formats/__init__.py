"""Label formats: the store's boxes written in the layout another tool reads.

The store keeps one format (YOLO .txt per image, core/dataprep/store.py) and is the only source of truth.
Each module here converts store rows into one other format; the output is derived and never edited.
Which format a run needs is the model adapter's choice (core/training/models), since it depends on the trainer.

    coco.py   one JSON per split; read by RF-DETR, D-FINE and pycocotools (the eval step)

Shared by every format: link_images, which puts a split's images into its folder.
"""
from pathlib import Path

from core.dataprep import store


def link_images(root, rows, out_dir):
    """New out_dir/ with a symlink to each row's store image (no copies: the store stays the only data)."""
    root, out_dir = Path(root).resolve(), Path(out_dir)
    out_dir.mkdir(parents=True)
    for r in rows:
        src = store.image_file(root, r)
        (out_dir / src.name).symlink_to(src)
    return out_dir
