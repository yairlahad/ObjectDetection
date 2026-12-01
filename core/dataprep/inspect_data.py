"""Check the data before training: split sizes per light, recording leakage, label problems,
box counts and sizes.

Box size bins are COCO's (small < 32x32 px, medium < 96x96, large above), the same bins the eval
step scores by, so a weak size bin there can be traced to how many boxes of that size train has.
"""
from collections import Counter, defaultdict

from core.dataprep import split, store

SIZE_BINS = [("small", 32 ** 2), ("medium", 96 ** 2), ("large", float("inf"))]


def run(cfg):
    """Print what the store holds and every problem found, before any training."""
    root, (fh, fw) = cfg["store"], cfg["data"]["frame_size"]
    rows = store.read_frames(root)
    if not rows:
        raise SystemExit(f"no frames in {root}: import data first (tools/import_data.py)")
    split.check_leakage(rows)

    table = Counter((r["part"] or "unassigned", r["light"] or "?") for r in rows)
    print("frames (part x light):")
    for (part, light), n in sorted(table.items()):
        print(f"  {part:10s} {light:6s} {n:6d}")
    recs = defaultdict(set)
    for r in rows:
        recs[r["part"] or "unassigned"].add(r["recording"])
    print("recordings:", {p: len(v) for p, v in sorted(recs.items())})

    sizes, per_frame, problems = Counter(), defaultdict(list), []
    for r in rows:
        w, h = int(r["width"]), int(r["height"])
        if (h, w) != (fh, fw):
            problems.append(f"{r['id']}: image {w}x{h}, the camera frames are {fw}x{fh} (data.frame_size)")
        boxes = store.read_boxes(root, r)
        per_frame[r["part"] or "unassigned"].append(len(boxes))
        if not boxes:
            problems.append(f"{r['id']}: no boxes (empty frame or missing labels?)")
        for b in boxes:
            c, cx, cy, bw, bh = b
            if not 0 <= c < len(cfg["classes"]):
                problems.append(f"{r['id']}: class id {c} not in classes.json")
            if bw <= 0 or bh <= 0 or not (0 <= cx <= 1 and 0 <= cy <= 1):
                problems.append(f"{r['id']}: bad box {b[1:]}")
            area = bw * w * bh * h
            sizes[next(name for name, top in SIZE_BINS if area < top)] += 1

    print("boxes per frame:")
    for part, counts in sorted(per_frame.items()):
        print(f"  {part:10s} mean {sum(counts) / len(counts):6.1f}  max {max(counts):4d}  total {sum(counts)}")
    total = sum(sizes.values()) or 1
    print("box sizes:", ", ".join(f"{name} {sizes[name] / total:.1%}" for name, _ in SIZE_BINS))
    if problems:
        print(f"\n{len(problems)} problems:")
        for p in problems:
            print("  " + p)
