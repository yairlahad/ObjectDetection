import yaml

from core.dataprep import store


def load_cfg(path):
    """Config plus what follows from it: cfg["store"] (the fruit's store) and cfg["classes"]."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["store"] = store.root_of(cfg["data"]["root"], cfg["fruit"])
    cfg["classes"] = store.read_classes(cfg["store"])
    return cfg


DERIVED = ("store", "classes")
