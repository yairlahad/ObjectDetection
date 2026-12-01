"""Add labelled datasets to the store of the config's fruit (layout: core/dataprep/store.py).

    make data FROM=<folder> [PART=test]      (python -m tools.import_data <folder> [-c config] [--part test])

<folder> is one dataset or a folder of datasets, from anywhere: the 160 share (mounted), another machine
(copied or mounted), or local files. Each dataset's format is detected (core/dataprep/formats):
COCO, YOLO with a data.yaml, a CVAT YOLO 1.1 task download, or a CVAT XML export.
Datasets already in the store (same folder name) are skipped, so a folder can be imported again after adding to it.

Every box becomes the config's data.class. A frame keeps the split its dataset was made with (train /
valid / test folders); --part overrides it, and frames with neither get one from the split step.
Recording = <dataset>/<its split folder or task>, until datasets say which video a frame came from.
light = day / night when the split folder or file name says so, or a CVAT task's name (one video each);
not from other dataset names, which can mislead (nicola_night_dataset holds day frames too).
Eval sets (e.g. nicola_eval) must be imported with --part test, or they would be trained on.
"""
import argparse
import re
import shutil

from PIL import Image

from core import load_cfg
from core.dataprep import formats, store


def main():
    """Import every dataset found in the given folder."""
    a = parse_args()
    cfg = load_cfg(a.config)
    datasets = formats.find_datasets(a.folder)
    if not datasets:
        raise SystemExit(f"no dataset (COCO, YOLO, CVAT task or CVAT XML) in {a.folder}")
    for ds in datasets:
        import_dataset(cfg["store"], ds, cfg["data"]["class"], a.part)


def import_dataset(root, ds, cls, part):
    """Copy one dataset's images and labels into the store and add its frames.csv rows."""
    rows = store.read_frames(root)
    if any(r["source"] == ds.name for r in rows):
        print(f"skip {ds.name}: already in {root}")
        return
    reader = formats.reader_of(ds)
    samples = reader.read(ds)
    class_id = store_class(root, cls)
    task = re.match(r"\d+", ds.name)
    store.images_dir(root).mkdir(parents=True, exist_ok=True)
    next_id = max((int(r["id"]) for r in rows), default=0) + 1

    for i, s in enumerate(samples, next_id):
        img = s["image"]
        shutil.copy2(img, store.images_dir(root) / f"{store.stem(i)}{img.suffix.lower()}")
        store.write_boxes(root, i, [(class_id, *b) for b in s["boxes"]])
        with Image.open(img) as im:
            w, h = im.size
        rows.append({"id": i, "part": part or s["split"], "source": ds.name, "task": task.group(0) if task else "",
                     "recording": f"{ds.name}/{s['group']}", "light": light_of(task and ds.name, s["group"], img.name),
                     "frame": str(img.relative_to(ds)), "width": w, "height": h, "date": "", "drone": ""})
    store.write_frames(root, rows)
    parts = sorted({r["part"] or "unassigned" for r in rows[-len(samples):]}) if samples else []
    print(f"imported {ds.name} ({reader.__name__.split('.')[-1]}): {len(samples)} frames, parts {parts}")


def store_class(root, cls):
    """The store's id for cls; the first import sets the store's classes."""
    classes = store.read_classes(root)
    if not classes:
        store.write_classes(root, [cls])
        classes = [cls]
    if cls not in classes:
        raise SystemExit(f"class {cls!r} is not in {store.classes_path(root)} {classes}")
    return classes.index(cls)


def light_of(*names):
    """day or night when one of the names says so, else empty."""
    m = re.search(r"day|night", " ".join(n for n in names if n), re.I)
    return m.group(0).lower() if m else ""


def parse_args():
    """Command-line options; fruit and class come from the config."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", help="a dataset folder, or a folder of them")
    p.add_argument("-c", "--config", default="configs/baseline.yaml")
    p.add_argument("--part", choices=store.PARTS, help="put every frame in this part (e.g. test for eval sets)")
    return p.parse_args()


if __name__ == "__main__":
    main()
