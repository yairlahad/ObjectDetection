"""Add one downloaded CVAT task to a fruit's store (layout: core/dataprep/store.py).

Download the task first with the service repo's downloader (branch TEV-10040), which writes
<output-dir>/<task_id>_<task_name>/ with obj.names + obj_train_data/ (images + YOLO 1.1 labels):

    python3 -m performance_test.cvat_downloader --task-id 1053 --output-dir <dir>   # in neural_network_service
    python3 -m tools.import_cvat <dir>/1053_<name> --fruit oranges --as-class orange [--recording R] [--light day] [--part test]

The task id comes from the folder name. One task is one recording (upload_recording_to_cvat.py cuts
each task from one video), so recording defaults to task<id>; pass --recording when a task mixes videos.
light defaults to Day / Night in the task name. A task already in the store is skipped.
Frames get no part here unless --part is given; the split step assigns the rest.
"""
import argparse
import re
import shutil
from pathlib import Path

from PIL import Image

from core.dataprep import store

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    a = parse_args()
    task_dir = Path(a.task_dir)
    task_id, _, task_name = task_dir.name.partition("_")
    root = store.root_of(a.data_root, a.fruit)
    rows = store.read_frames(root)
    if any(r["source"] == "cvat" and r["task"] == task_id for r in rows):
        raise SystemExit(f"task {task_id} is already in {root}")

    names = [n.strip() for n in (task_dir / "obj.names").read_text().splitlines() if n.strip()]
    remap = class_remap(root, [a.as_class] * len(names) if a.as_class else names)
    light = a.light or light_of(task_name)
    store.images_dir(root).mkdir(parents=True, exist_ok=True)
    next_id = max((int(r["id"]) for r in rows), default=0) + 1

    images = sorted(p for p in (task_dir / "obj_train_data").rglob("*") if p.suffix.lower() in EXTS)
    for i, img in enumerate(images, next_id):
        label = img.with_suffix(".txt")
        boxes = []
        for line in (label.read_text().splitlines() if label.exists() else []):
            c, *box = line.split()
            boxes.append((remap[int(c)], *map(float, box)))
        shutil.copy2(img, store.images_dir(root) / f"{store.stem(i)}{img.suffix.lower()}")
        store.write_boxes(root, i, boxes)
        with Image.open(img) as im:
            w, h = im.size
        rows.append({"id": i, "part": a.part or "", "source": "cvat", "task": task_id,
                     "recording": a.recording or f"task{task_id}", "light": light, "frame": img.name,
                     "width": w, "height": h, "date": "", "drone": ""})
    store.write_frames(root, rows)
    print(f"imported {len(images)} frames of task {task_id} ({light or 'light unknown'}) into {root}")


def class_remap(root, names):
    """Task class id -> store class id, by name. The first import sets the store's classes."""
    classes = store.read_classes(root)
    if not classes:
        classes = list(dict.fromkeys(names))
        store.write_classes(root, classes)
    missing = [n for n in names if n not in classes]
    if missing:
        raise SystemExit(f"classes {missing} are not in {store.classes_path(root)} {classes}")
    return {i: classes.index(n) for i, n in enumerate(names)}


def light_of(task_name):
    m = re.search(r"day|night", task_name, re.I)
    return m.group(0).lower() if m else ""


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task_dir", help="<task_id>_<task_name>/ from cvat_downloader")
    p.add_argument("--fruit", required=True)
    p.add_argument("--data-root", default="data")
    p.add_argument("--recording", help="default: task<id>")
    p.add_argument("--light", choices=["day", "night"], help="default: from the task name")
    p.add_argument("--as-class", help="store every task label as this one class (QA tasks label by fruit-variety)")
    p.add_argument("--part", choices=store.PARTS, help="fix the part now (e.g. test); default: the split step decides")
    return p.parse_args()


if __name__ == "__main__":
    main()
