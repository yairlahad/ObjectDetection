"""Model adapters: one module per detector family, picked by config model.name.

Each module has:
    prepare(cfg, out_dir)           write the store's split in the format its trainer reads (core/dataprep/formats); return the folder
    train(cfg, dataset, out_dir)    train on that folder, write everything into out_dir
    checkpoint(cfg, out_dir)        the trained weights to score and export
    predictor(cfg, ckpt)            f(rgb, conf_thr) -> [(x, y, w, h, score)]: the checkpoint, ready to score
    export(cfg, ckpt, out_dir)      write <out_dir>/model.onnx with the deployed models' interface (core/training/interface.py), return its path

To add a family (e.g. D-FINE): write core/training/models/<name>.py with these five functions, add <name> to NAMES.
"""
import importlib

NAMES = ["rfdetr"]


def get(name):
    """The adapter module of a config model.name; imported on use, so only the chosen family's packages load."""
    if name not in NAMES:
        raise SystemExit(f"unknown model.name {name!r}; known: {NAMES}")
    return importlib.import_module(f"core.training.models.{name}")
