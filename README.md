# ObjectDetection

Object detection: one detector per fruit, trained from pretrained weights and exported to the
production ONNX interface. Same layout as helloSeg.

## Setup
```
python3.9 -m pip install -r requirements.txt
```

## Data
- Each fruit has its own store `data/<fruit>/`. Layout and fields: `core/dataprep/store.py`.
- Add a CVAT task (download it with the service repo's `performance_test.cvat_downloader`, branch TEV-10040):
  ```
  python3 -m tools.import_cvat <dir>/<task_id>_<name> --fruit <fruit> [--recording R] [--light day|night] [--part test]
  ```
- Keep the eval sets out of training: `oranges/nicola_eval` and the QA tasks (CVAT project 32).

## Run
`configs/` holds all settings, one file per experiment; its `fruit` picks the store. Default: `configs/baseline.yaml`. `configs/smoke.yaml` is a 1-epoch smoke test: does every step run?
```
python3.9 main.py [--steps ...] [-v]     # see -h
```
- Steps: inspect → split → train → export → eval. Each run writes `runs/<fruit>_<run_name>_<time>/` (layout: `core/runs.py`).
- Reproduce a run with `-c runs/<run>/config.yaml`.

## After training: the loop
1. Read the eval table (on val): overall, by box size, per light and recording.
2. Look at the failure cases: `runs/<run>/eval/val/failures.csv` and the drawn frames in `failures/`, worst first.
3. Find the weakness: data (`--steps inspect`, labels, too few frames of a kind) or model.
4. Fix it: labels in CVAT and re-import, more data, `train.augment`, or the model (`model.*`), in a new `configs/<name>.yaml`.
5. Train again and compare: `python3 -m tools.compare_runs runs/<a> runs/<b>`.
6. Once, on the final model: `--steps eval --split test`, then the service's `performance_test/run_evaluation.py` for acceptance.

## Code
`core/dataprep/` prepares the data, `core/training/` handles the model, `core/` itself holds what both use.
- `main.py`: entry point; its docstring shows the whole pipeline
- `core/dataprep/store.py`: where data lives and what `frames.csv` holds
- `core/dataprep/split.py`: train / val / test by recording
- `core/dataprep/inspect_data.py`: check the data before training
- `core/dataprep/formats/`: the store written in the formats other tools read (`coco.py`: RF-DETR, D-FINE, pycocotools)
- `core/training/models/`: one adapter per detector family (prepare, train, checkpoint, export); `rfdetr.py` first
- `core/training/interface.py`: the production ONNX interface and the model-independent export steps
- `core/training/runner.py`: run an exported model like production does
- `core/training/evaluate.py`: score the exported ONNX; `failures.py` saves its misses and false positives
- `core/runs.py`: what a run folder holds
- `tools/import_cvat.py`: add a downloaded CVAT task to a store
- `tools/compare_runs.py`: settings that differ and eval scores of several runs, side by side
