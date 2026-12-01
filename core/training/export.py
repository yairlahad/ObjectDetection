"""Export step (optional): the run's checkpoint as an ONNX file with a fixed interface."""
from core import runs
from core.training import models


def run(cfg, run):
    """Export the run's trained model to <run>/export/model.onnx (the deployed models' interface, core/training/interface.py)."""
    adapter = models.get(cfg["model"]["name"])
    ckpt = adapter.checkpoint(cfg, runs.model_dir(run))
    onnx = adapter.export(cfg, ckpt, runs.export_dir(run))
    print(f"exported {ckpt} -> {onnx}")
    return onnx
