# CLAUDE.md

Read README.md and main.py's docstring first.

## Rules
- Same layout as helloSeg: plain Python, no Lightning/Hydra/extra frameworks.
- `main.py` is the only training CLI. Steps live in `core/dataprep/` (data before a model sees it) and `core/training/` (everything about a model) as `run(cfg, ...)`, with no argparse; `core/` itself holds only what both use. Commands run by hand (import, compare) go in `tools/`.
- All settings go in a `configs/<name>.yaml` (new experiment = new file), not in CLI flags or constants.
- The domain is a variable (`fruit` in the config), never a constant: no fruit names in code. One model per fruit.
- Store layout, files and fields are defined only in `core/dataprep/store.py`; run folders only in `core/runs.py`; other label formats only in `core/dataprep/formats/`.
- The split unit is the recording, never the frame. A part, once set, is not changed.
- Iterate on val; evaluate on test only once, on the final model.
- Never train on eval sets: `oranges/nicola_eval`, `apples/nicola_eval`, the QA tasks of CVAT project 32.
- Detector families live behind `core/training/models/` (prepare, train, checkpoint, export); an adapter holds only what is its family's own. The production interface and the model-independent export parts are `core/training/interface.py`.
- Use detectors whose licence allows commercial use without a purchase (RF-DETR nano to large: Apache 2.0). Ultralytics YOLO is AGPL-3.0: not without a licence.
- Do not commit data, runs, checkpoints or ONNX files.
- Every function in `core/training/models/` and `core/dataprep/formats/` has a 1-3 line docstring saying its intent.
- README stays minimal; explanations go in docstrings next to the code.
- Run with `python3.9` (rfdetr needs >= 3.9); split and inspect need only pyyaml, import also pillow.

## Open
- Not run end to end yet: training, export and augmentation need python >= 3.9 with torch + CUDA + rfdetr, which this machine lacks (python 3.8, no torch). Import, split, inspect, the RF-DETR dataset folder, scoring, failure cases, compare_runs, NMS and the export graph surgery (on a fake raw graph, against All-Deep's original) were tested.
- `cvat_downloader.py` is on the service branch TEV-10040, not on master.
- YOLO 1.1 drops CVAT attributes, so occlusion cannot come in yet; add it as a CVAT attribute and export a format that keeps it.
- `date` / `drone` in frames.csv are empty.
- All-Deep share datasets (`OD_datasets/<fruit>/...`, COCO or YOLO layout) have no import yet.
- Grouping by tree or row, finer than recording, needs that information in the data.
- A second family (D-FINE, Apache 2.0) as `core/training/models/dfine.py`.
