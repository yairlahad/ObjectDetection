"""Object detection pipeline. Run all steps or any subset:

    uv run main.py                                   # inspect, split, train, eval (configs/baseline.yaml)
    uv run main.py -c configs/smoke.yaml             # 1 epoch: does every step run?
    uv run main.py --steps inspect split             # look at the data only
    uv run main.py --steps eval --run runs/x         # score an earlier run again

Data flow:
    datasets (COCO, YOLO, CVAT; share, other machines, local) ─ tools/import_data.py ─> data/<fruit> store (core/dataprep/store.py)
    configs/<name>.yaml ─ fruit, split, model, train, export, eval settings
      inspect   store ──> frames per part x light, leakage, label problems, box counts and sizes
      split     store ──> part (train / val / test) for new frames, by recording (core/dataprep/split.py)
      train     train/val ──> model adapter (core/training/models): prepare ──> runs/<run>/dataset/ (core/dataprep/formats), train ──> runs/<run>/model/
      eval      checkpoint + a store part ──> AP overall, by box size and per slice, failure cases (core/training/evaluate.py)
      export    on request: checkpoint ──> runs/<run>/export/model.onnx (core/training/interface.py),
                then eval with eval.runtime: onnx to score it the way All-Deep does

Reproduce a run: uv run main.py -c runs/<fruit>_<name>_<time>/config.yaml
"""
import argparse
import importlib

from core import load_cfg, runs, timing
from core.timing import timed

# step -> module under core/; imported only when the step runs, so the data steps need no torch / onnx
STEPS = {"inspect": "dataprep.inspect_data", "split": "dataprep.split", "train": "training.train",
         "export": "training.export", "eval": "training.evaluate"}
DEFAULT_STEPS = ["inspect", "split", "train", "eval"]  # export only on request


def main():
    """Load the config and run the chosen steps in order."""
    args = parse_args()
    timing.VERBOSE = args.verbose
    cfg = load_cfg(args.config)
    run = args.run or runs.latest(cfg["fruit"], cfg["run_name"])
    if not run and "train" not in args.steps and {"export", "eval"} & set(args.steps):
        raise SystemExit("no run: pass --run or train first")

    for step in [s for s in STEPS if s in args.steps]:
        mod = importlib.import_module(f"core.{STEPS[step]}")
        with timed(step if step in ("inspect", "split", "train") else f"{step} ({run})"):
            if step in ("inspect", "split"):
                mod.run(cfg)
            elif step == "train":
                run = mod.run(cfg)
            elif step == "export":
                mod.run(cfg, run)
            else:
                mod.run(cfg, run, args.split)


def parse_args():
    """Command-line options; the settings themselves live in the config."""
    p = argparse.ArgumentParser()
    p.add_argument("-c", "--config", default="configs/baseline.yaml")
    p.add_argument("--steps", nargs="+", choices=list(STEPS), default=DEFAULT_STEPS)
    p.add_argument("--run", help="default: newest runs/<fruit>_<run_name>_*")
    p.add_argument("--split", help="part for the eval step (default: config eval.split)")
    p.add_argument("-v", "--verbose", action="store_true", help="log steps and timings")
    return p.parse_args()


if __name__ == "__main__":
    main()
