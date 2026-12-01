"""Compare runs side by side: the settings that differ between them, then their eval scores.

    python3 -m tools.compare_runs runs/<a> runs/<b> [...] [--split val]

Reads each run's config.yaml and eval/<split>/metrics.json (run the eval step first). Only settings
that differ are shown, so the table says what changed and what it did.
"""
import argparse
import json
from pathlib import Path

import yaml

from core import runs

METRICS = ["ap50", "ap50_95", "ap50_small", "ap50_medium", "ap50_large"]


def main():
    """Print the settings that differ, then the scores, one column per run."""
    a = parse_args()
    names = [Path(r).name for r in a.runs]
    configs = [flatten(yaml.safe_load(runs.config_file(r).read_text())) for r in a.runs]
    metrics = [load_metrics(r, a.split) for r in a.runs]

    keys = sorted({k for c in configs for k in c})
    diff = [k for k in keys if len({repr(c.get(k)) for c in configs}) > 1]
    width = max(len(n) for n in names) + 2
    print("settings that differ:")
    label = max(len(k) for k in diff + ["setting"])
    for k in diff:
        print(f"  {k:{label}s}" + "".join(f"{str(c.get(k)):>{width}s}" for c in configs))

    rap = next((k for m in metrics if m for k in m["overall"] if k.startswith("recall50_at_p")), None)
    cols = METRICS + ([rap] if rap else [])
    rows = ["overall"] + sorted({s for m in metrics if m for s in m["slices"]})
    label = max(len(f"{r} {c}") for r in rows for c in cols)
    print(f"\neval on {a.split}:")
    print(f"  {'':{label}s}" + "".join(f"{n:>{width}s}" for n in names))
    for row in rows:
        for col in cols:
            vals = [score(m, row, col) for m in metrics]
            print(f"  {row + ' ' + col:{label}s}" + "".join(f"{v:>{width}.3f}" if v is not None else f"{'-':>{width}s}" for v in vals))


def flatten(d, prefix=""):
    """{'train': {'lr': 1}} -> {'train.lr': 1}, so nested settings compare one by one."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def load_metrics(run, split):
    """A run's metrics of one split, or None before its eval."""
    p = Path(run) / "eval" / split / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def score(m, row, col):
    """One number from a run's metrics, or None when it is missing."""
    if not m:
        return None
    s = m["overall"] if row == "overall" else m["slices"].get(row)
    return s.get(col) if s else None


def parse_args():
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run folders")
    p.add_argument("--split", default="val", help="eval split to compare (default: val)")
    return p.parse_args()


if __name__ == "__main__":
    main()
