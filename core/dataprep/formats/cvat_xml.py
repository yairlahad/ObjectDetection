"""CVAT for images 1.1 XML: one XML for a folder of images, each <image> with <box xtl ytl xbr ybr> in pixels.

The layout of the eval sets on the share: <set>/data/ (images) + GT_<set>_annotations.xml. Such folders
may also hold other XMLs with a model's predictions (cvat_annotations_*.xml): when GT_*.xml files exist,
only they are read.
"""
import xml.etree.ElementTree as ET
from pathlib import Path

from core.dataprep.formats import IMAGE_EXTS


def is_dataset(folder):
    """True for a folder holding a CVAT XML (an <annotations> root) next to its images."""
    return bool(label_files(folder))


def label_files(folder):
    """The ground-truth XMLs: GT_*.xml when there are any, else every CVAT XML in the folder."""
    gt = sorted(Path(folder).glob("GT_*.xml"))
    return [p for p in (gt or sorted(Path(folder).glob("*.xml"))) if xml_root(p) is not None]


def xml_root(path):
    """The XML's root when it is a CVAT annotations file, else None."""
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return None
    return root if root.tag == "annotations" else None


def read(folder):
    """Samples of every image the XML lists; the dataset has no split of its own."""
    folder = Path(folder)
    files = {p.name: p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS}
    out = []
    for xml in label_files(folder):
        for im in xml_root(xml).iter("image"):
            name = Path(im.attrib["name"]).name
            if name not in files:
                raise SystemExit(f"{xml}: image {name} not found under {folder}")
            w, h = float(im.attrib["width"]), float(im.attrib["height"])
            boxes = []
            for b in im.iter("box"):
                x1, y1, x2, y2 = (float(b.attrib[k]) for k in ("xtl", "ytl", "xbr", "ybr"))
                boxes.append(((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h))
            out.append({"image": files[name], "boxes": boxes, "split": "", "group": folder.name})
    return out
