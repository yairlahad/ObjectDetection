"""Train step: write the run's data in the trainer's format, then train the configured model."""
from core import runs
from core.training import models
from core.timing import timed


def run(cfg):
    """Train config model.name on the store's train part (val picks the best epoch). Returns the run folder."""
    run = runs.create(cfg)
    adapter = models.get(cfg["model"]["name"])
    with timed("dataset"):
        dataset = adapter.prepare(cfg, runs.dataset_dir(run))
    adapter.train(cfg, dataset, runs.model_dir(run))
    print(f"trained: {run}")
    return run
