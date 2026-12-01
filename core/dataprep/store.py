"""Data store schema: the one definition of its layout, files and fields.

One store per fruit, fully separate (own IDs, split): <root> = <data root>/<fruit>.

    <root>/classes.json        ["orange", ...]; list index = class id in the label files
    <root>/frames.csv          one row per image, columns = FRAME_FIELDS
    <root>/images/<id>.<ext>
    <root>/labels/<id>.txt     one box per line: "<class> <cx> <cy> <w> <h>", normalized to 0..1
                               (YOLO 1.1, the format CVAT exports); empty file = frame with no fruit

Fields of frames.csv:
    part           train / val / test; empty until the split step assigns it
    source         the dataset folder the frames came from
    task           CVAT task id, when the dataset is a CVAT task
    recording      the video the frame was cut from. The split unit: neighbouring frames of one
                   video are near-duplicates, so a recording never spans two parts
    light          day / night
    frame          the image's file name inside its drop
    width, height  image size in pixels
    date, drone    empty for now; fill by hand or extend the import
"""
import csv
import json
from pathlib import Path

FRAME_FIELDS = ["id", "part", "source", "task", "recording", "light", "frame", "width", "height", "date", "drone"]
PARTS = ["train", "val", "test"]


def root_of(data_root, fruit):
    """The store folder of a fruit."""
    return Path(data_root) / fruit


def stem(i):
    """File name of an image id, zero-padded so files sort in id order."""
    return f"{int(i):06d}"


def images_dir(root):
    """Folder of the store's images."""
    return Path(root) / "images"


def labels_dir(root):
    """Folder of the store's label files."""
    return Path(root) / "labels"


def image_file(root, row):
    """The image of a frames.csv row (any extension)."""
    return next(images_dir(root).glob(f"{stem(row['id'])}.*"))


def label_file(root, row):
    """The label file of a frames.csv row."""
    return labels_dir(root) / f"{stem(row['id'])}.txt"


def read_boxes(root, row):
    """[(class, cx, cy, w, h)] of a row, normalized; lines that are not 5 numbers are skipped."""
    out = []
    for line in label_file(root, row).read_text().splitlines():
        parts = line.split()
        if len(parts) == 5:
            c, *box = parts
            out.append((int(c), *map(float, box)))
    return out


def write_boxes(root, i, boxes):
    """Save an image's boxes as its label file; an empty file means no fruit."""
    labels_dir(root).mkdir(parents=True, exist_ok=True)
    lines = [f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in boxes]
    (labels_dir(root) / f"{stem(i)}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))


def to_pixels(box, width, height):
    """(class, cx, cy, w, h) normalized -> [x, y, w, h] in pixels (COCO bbox)."""
    _, cx, cy, w, h = box
    return [(cx - w / 2) * width, (cy - h / 2) * height, w * width, h * height]


def classes_path(root):
    """Where the class names are saved."""
    return Path(root) / "classes.json"


def read_classes(root):
    """Class names, list index = class id; empty before the first import."""
    p = classes_path(root)
    return json.loads(p.read_text()) if p.exists() else []


def write_classes(root, names):
    """Save the class names."""
    Path(root).mkdir(parents=True, exist_ok=True)
    classes_path(root).write_text(json.dumps(names))


def frames_path(root):
    """Where the per-frame metadata table is saved."""
    return Path(root) / "frames.csv"


def read_frames(root):
    """All frames.csv rows; empty before the first import."""
    p = frames_path(root)
    return list(csv.DictReader(p.open())) if p.exists() else []


def write_frames(root, rows):
    """Save all frames.csv rows, replacing the file."""
    with frames_path(root).open("w", newline="") as f:
        w = csv.DictWriter(f, FRAME_FIELDS)
        w.writeheader()
        w.writerows(rows)


def by_part(rows):
    """{part: [rows]}; rows without a part are left out."""
    out = {p: [] for p in PARTS}
    for r in rows:
        if r["part"] in out:
            out[r["part"]].append(r)
    return out
