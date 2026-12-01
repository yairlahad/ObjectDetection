# ObjectDetection

Train and evaluate fruit detectors. Each fruit gets its own model, fine-tuned from pretrained weights.

## How you work with it
1. **Add data.** Import labelled datasets from the share, another machine or local files (COCO, YOLO or CVAT). They are split into train, val and test by video, so similar frames never end up on both sides.
2. **Train.** The model learns from train and val.
3. **Evaluate.** See how well it does, where it does worse (small fruit, night, a certain video), and which frames it gets most wrong.
4. **Improve.** Decide if the problem is the data or the model, change one thing, and train again.

Keep test for the end: score it once, on the model you choose.

## Setup
You need a machine with a GPU.
```
make setup
```
This creates `.venv` and installs everything. If training then runs on the CPU, reinstall PyTorch inside `.venv` for your GPU (pytorch.org).

## Run
```
make data FROM=<folder>    # add labelled datasets from any folder (PART=test for eval sets)
make smoke                 # quick check that everything runs
make train                 # train and evaluate
make test                  # score the chosen model on test
make compare RUNS="runs/a runs/b"
```
`make` lists all commands. Each experiment is a file in `configs/` (pick one with `CONFIG=configs/<name>.yaml`); each run saves its results in `runs/`.

## Code
- `core/dataprep/`: the data, before a model sees it.
- `core/training/`: the model: training and evaluation.
- `tools/`: commands you run by hand.

The flow step by step is in `main.py`'s docstring; each folder's `__init__.py` says what its files do.
