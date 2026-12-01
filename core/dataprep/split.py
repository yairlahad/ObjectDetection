"""Assign a part (train / val / test) to every frame that has none, one recording at a time.

The unit is the recording, never the frame: frames cut from one video are near-duplicates, and a
recording in both train and val makes val scores look better than the model is. Recordings listed
in split.test_recordings go to test. Of the new recordings of each light (day, night), a
split.val_fraction share goes to val, at least one when there are two or more, so val sees both
lights. Parts already set are never changed, so earlier runs stay comparable.
"""
import random
from collections import defaultdict

from core.dataprep import store


def run(cfg):
    """Give each frame without a part one, a whole recording at a time."""
    root, s = cfg["store"], cfg["split"]
    rows = store.read_frames(root)
    new = sorted({r["recording"] for r in rows if not r["part"]})
    if not new:
        print("split: every frame already has a part")
        check_leakage(rows)
        return
    light = {r["recording"]: r["light"] for r in rows}
    test = set(s["test_recordings"] or [])
    groups = defaultdict(list)
    for rec in new:
        if rec not in test:
            groups[light[rec]].append(rec)

    rng = random.Random(cfg["seed"])
    part = {rec: "test" for rec in new if rec in test}
    for recs in groups.values():
        rng.shuffle(recs)
        n_val = max(round(len(recs) * s["val_fraction"]), 1 if len(recs) > 1 else 0)
        part.update({rec: "val" if k < n_val else "train" for k, rec in enumerate(recs)})

    for r in rows:
        if not r["part"]:
            r["part"] = part[r["recording"]]
    check_leakage(rows)
    store.write_frames(root, rows)
    for rec in new:
        print(f"split: {rec} ({light[rec] or '?'}) -> {part[rec]}")


def check_leakage(rows):
    """Stop if any recording has frames in two parts."""
    parts = defaultdict(set)
    for r in rows:
        if r["part"]:
            parts[r["recording"]].add(r["part"])
    bad = {rec: sorted(p) for rec, p in parts.items() if len(p) > 1}
    if bad:
        raise SystemExit(f"recordings in more than one part (fix frames.csv): {bad}")
