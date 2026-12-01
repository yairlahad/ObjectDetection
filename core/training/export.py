from core import runs
from core.training import models


def run(cfg, run):
    """Export the run's trained model to <run>/export/model.onnx (production interface, see core/training/models)."""
    adapter = models.get(cfg["model"]["name"])
    ckpt = adapter.checkpoint(cfg, runs.model_dir(run))
    onnx = adapter.export(cfg, ckpt, runs.export_dir(run))
    print(f"exported {ckpt} -> {onnx}")
    return onnx
