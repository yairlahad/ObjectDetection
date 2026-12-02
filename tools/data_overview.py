"""Look at the store by set: how many frames, how bright, how many fruit, how big, and sample frames.

    python3 -m tools.data_overview [-c configs/baseline.yaml] [--out overview.png]

One row per set (source / part). Exact duplicate images across sets (same md5 of the file bytes) are
printed. Brightness is the mean pixel value (0-255) of a frame: it shows day / night apart.
"""
import argparse
import hashlib
import random
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

from core import load_cfg
from core.dataprep import store

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (after the backend is set)

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # fixed order
SAMPLES = 4  # sample frames per set


def main():
    """Gather per-frame stats by set, print duplicates, draw the overview figure."""
    a = parse_args()
    cfg = load_cfg(a.config)
    root = cfg["store"]
    sets = group(store.read_frames(root))
    stats = {name: [frame_stats(root, r) for r in rows] for name, rows in sets.items()}
    print_duplicates(stats)
    out = Path(a.out or root / "overview.png")
    draw(root, sets, stats, out)
    print(f"-> {out}")


def group(rows):
    """{'<source> / <part>': rows}, ordered train, val, test."""
    order = {"train": 0, "val": 1, "test": 2}
    sets = defaultdict(list)
    for r in rows:
        sets[f"{r['source']} / {r['part']}"].append(r)
    return dict(sorted(sets.items(), key=lambda kv: (order.get(kv[1][0]["part"], 9), kv[0])))


def frame_stats(root, row):
    """Brightness, md5, box count and box sizes (sqrt of area, pixels) of one frame."""
    path = store.image_file(root, row)
    data = path.read_bytes()
    img = np.asarray(Image.open(path).convert("L"))
    h, w = img.shape
    sizes = [np.sqrt(bw * w * bh * h) for _, _, _, bw, bh in store.read_boxes(root, row)]
    return {"row": row, "md5": hashlib.md5(data).hexdigest(), "brightness": img.mean(), "boxes": len(sizes), "sizes": sizes}


def print_duplicates(stats):
    """Print every group of byte-identical images, with set and original file name."""
    by_md5 = defaultdict(list)
    for name, frames in stats.items():
        for f in frames:
            by_md5[f["md5"]].append(f"{name}: {f['row']['frame']}")
    dups = [v for v in by_md5.values() if len(v) > 1]
    print(f"exact duplicate images: {len(dups) or 'none'}")
    for v in dups:
        print("  " + "  ==  ".join(v))


def draw(root, sets, stats, out):
    """Three distributions side by side, then a row of sample frames per set."""
    names = list(sets)
    colors = {n: COLORS[i % len(COLORS)] for i, n in enumerate(names)}
    fig = plt.figure(figsize=(16, 4.5 + 2.2 * len(names)), constrained_layout=True)
    top, bottom = fig.subfigures(2, 1, height_ratios=[4.5, 2.2 * len(names)])
    axes = top.subplots(1, 3)
    labels = [f"{n}  ({len(sets[n])} frames)" for n in names]
    strip(axes[0], names, [[f["brightness"] for f in stats[n]] for n in names], colors, labels,
          "brightness per frame (mean pixel, 0-255)")
    strip(axes[1], names, [[f["boxes"] for f in stats[n]] for n in names], colors, None, "fruit per frame")
    strip(axes[2], names, [[s for f in stats[n] for s in f["sizes"]] for n in names], colors, None,
          "fruit size (sqrt of box area, px)")
    samples(root, bottom, names, sets, colors)
    fig.savefig(out, dpi=90)


def strip(ax, names, values, colors, labels, title):
    """One row of jittered dots per set, with its median as a dark tick."""
    rng = np.random.default_rng(0)
    for i, (n, v) in enumerate(zip(names, values)):
        y = len(names) - 1 - i
        ax.scatter(v, y + rng.uniform(-0.25, 0.25, len(v)), s=8, color=colors[n], alpha=0.5, linewidths=0)
        if v:
            ax.plot([np.median(v)] * 2, [y - 0.35, y + 0.35], color="#222222", lw=2)
    ax.set_yticks(range(len(names)), (labels or [""] * len(names))[::-1])
    ax.set_title(title, fontsize=11, loc="left")
    ax.grid(axis="x", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def samples(root, fig, names, sets, colors):
    """SAMPLES random frames per set, labelled with the set's name and colour."""
    rnd = random.Random(0)
    axes = fig.subplots(len(names), SAMPLES, squeeze=False)
    for i, n in enumerate(names):
        for j, r in enumerate(rnd.sample(sets[n], min(SAMPLES, len(sets[n])))):
            axes[i, j].imshow(Image.open(store.image_file(root, r)).convert("RGB"))
            axes[i, j].set_title(Path(r["frame"]).name, fontsize=8)
        axes[i, 0].set_ylabel(n, fontsize=9, color=colors[n], rotation=0, ha="right", va="center")
        for ax in axes[i]:
            ax.set_xticks([])
            ax.set_yticks([])


def parse_args():
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-c", "--config", default="configs/baseline.yaml")
    p.add_argument("--out", help="output image (default: <store>/overview.png)")
    return p.parse_args()


if __name__ == "__main__":
    main()
