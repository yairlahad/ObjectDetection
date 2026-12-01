"""Object detection pipeline. Run all steps or any subset:

    python3.9 main.py                                   # inspect, split, train, export, eval (configs/baseline.yaml)
    python3.9 main.py -c configs/smoke.yaml             # 1 epoch: does every step run?
    python3.9 main.py --steps inspect split             # look at the data only
    python3.9 main.py --steps export eval --run runs/x  # an earlier run

Data flow:
    CVAT task ─ cvat_downloader (service repo) ─ tools/import_cvat.py ─> data/<fruit> store (core/dataprep/store.py)
    configs/<name>.yaml ─ fruit, split, model, train, export, eval settings
      inspect   store ──> frames per part x light, leakage, label problems, box counts and sizes
      split     store ──> part (train / val / test) for new frames, by recording (core/dataprep/split.py)
      train     train/val ──> model adapter (core/training/models): prepare ──> runs/<run>/dataset/ (core/dataprep/formats), train ──> runs/<run>/model/
      export    checkpoint ──> runs/<run>/export/model.onnx, production interface (core/training/interface.py)
      eval      model.onnx + a store part ──> AP overall, by box size and per slice (core/training/evaluate.py)
    Acceptance, outside this repo: model.onnx through the service's performance_test/run_evaluation.py.

Reproduce a run: python3.9 main.py -c runs/<fruit>_<name>_<time>/config.yaml
"""
import argparse
import importlib

from core import load_cfg, runs, timing
from core.timing import timed

# step -> module under core/; imported only when the step runs, so the data steps need no torch / onnx
STEPS = {"inspect": "dataprep.inspect_data", "split": "dataprep.split", "train": "training.train",
         "export": "training.export", "eval": "training.evaluate"}


def main():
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
                mod.run(cfg, run, args.split or cfg["eval"]["split"])


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("-c", "--config", default="configs/baseline.yaml")
    p.add_argument("--steps", nargs="+", choices=list(STEPS), default=list(STEPS))
    p.add_argument("--run", help="default: newest runs/<fruit>_<run_name>_*")
    p.add_argument("--split", help="part for the eval step (default: config eval.split)")
    p.add_argument("-v", "--verbose", action="store_true", help="log steps and timings")
    return p.parse_args()


if __name__ == "__main__":
    main()
