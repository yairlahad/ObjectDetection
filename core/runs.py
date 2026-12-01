"""Run folder schema: the one definition of its layout and files.

A run is everything about one trained model; data/ is the source, runs/ is derived and can be deleted.

    runs/<fruit>_<run_name>_<time>/
      config.yaml                the settings that made it (reproduce with main.py -c)
      dataset/                   the store's split in the trainer's format, written by the model adapter's prepare()
      model/                     the model adapter's own output (rfdetr: checkpoint*.pth, log.txt)
      export/model.onnx          production interface (core/training/interface.py) + model.config.json
      eval/<split>/              metrics.json, gt.json, preds.json, failures.csv, failures/ (core/training/evaluate.py)
"""
import time
from pathlib import Path

import yaml

from core import DERIVED

ROOT = Path("runs")


def create(cfg):
    run = ROOT / f"{cfg['fruit']}_{cfg['run_name']}_{time.strftime('%Y%m%d_%H%M%S')}"
    run.mkdir(parents=True)
    config_file(run).write_text(yaml.safe_dump({k: v for k, v in cfg.items() if k not in DERIVED}, sort_keys=False))
    return run


def latest(fruit, run_name="*"):
    """Newest run, by the time in its name; None if there is none."""
    found = sorted((p.parent for p in ROOT.glob(f"{fruit}_{run_name}_*/config.yaml")), key=lambda r: r.name[-15:])
    return found[-1] if found else None


def config_file(run):
    return Path(run) / "config.yaml"


def dataset_dir(run):
    return Path(run) / "dataset"


def model_dir(run):
    return Path(run) / "model"


def export_dir(run):
    return Path(run) / "export"


def onnx_file(run):
    return export_dir(run) / "model.onnx"


def eval_dir(run, split):
    d = Path(run) / "eval" / split
    d.mkdir(parents=True, exist_ok=True)
    return d
