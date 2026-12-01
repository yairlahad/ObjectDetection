# CLAUDE.md

Read README.md and main.py's docstring first.

## Purpose
A new, maintainable pipeline to train and evaluate fruit detectors. Not production yet: the focus is
training, evaluation and the data loop. Compare results with All-Deep `OD/` (`RECIPES.md`).

## Sources
- Layout and rules: `helloSeg`.
- Training recipe, export, scoring: All-Deep `OD/`; keep results comparable with it.
- CVAT data download: `neural_network_service` `performance_test/` (Confluence: TEV-10040).
- Data: the 160 share and the "white" machine.

## Rules
- Plain Python, no training frameworks. Add a directory only when the user agrees; prefer a file.
- The `Makefile` is how people run things: keep its commands short; new everyday commands get a target. `main.py` is the only training CLI. Steps are `run(cfg, ...)` in `core/dataprep/` (data) or `core/training/` (model); `core/` holds what both use; hand-run commands go in `tools/`.
- Settings go in `configs/<name>.yaml`, one file per experiment. Facts the code relies on stay as constants next to that code.
- The domain (`fruit`) is a config value, never in code. One model per fruit.
- The store is the user's own ordered data: one layout plus metadata per frame. It does not mirror the sources; each source's quirks are handled in the import only.
- Each schema has one home: store in `dataprep/store.py`, runs in `runs.py`, label formats in `dataprep/formats/`, the ONNX interface in `training/interface.py`.
- A model adapter or format module holds only what is its own; general logic is shared.
- Split by recording, never by frame; a part, once set, never changes.
- Iterate on val; score test once, on the final model. Never train on eval sets.
- Only detectors free for commercial use without a purchased licence.
- Every function says its intent in a 1-3 line docstring. README stays minimal.
- Do not commit data, runs, checkpoints or ONNX files.

## Open
- Nothing trained yet: needs data imported and a GPU machine. Oranges on the 160 share (`OD_datasets/oranges/`): import
  `nicola_eval` and `cvat_1053_eval` with `PART=test` first, then `nicola_night_dataset` and `IsraelData_3fps_v2_dataset`.
- To decide: day / night is guessed from folder and file names today; the user may prefer passing it at import (`LIGHT=night`) and leaving it empty when unknown.
- On the first real run, check that `rfdetr.predictor` keeps the right class id (dummy category offset) and that checkpoint scores are close to the exported ONNX's.
- Which video a frame came from is unknown for most datasets: imported datasets keep their own split and count each split
  folder as one recording. Once frames carry their video, split by it; occlusion and tree / row groups likewise need data that has them.
