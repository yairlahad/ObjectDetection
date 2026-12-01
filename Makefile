# Short commands for the pipeline. `make` alone lists them.
# CONFIG picks the experiment (default configs/baseline.yaml): make train CONFIG=configs/<name>.yaml

CONFIG ?= configs/baseline.yaml
PY := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: help setup data check smoke train test compare

help:
	@echo "make setup                        create .venv and install the requirements"
	@echo "make data FROM=<folder> [PART=test]  import the datasets in <folder>: COCO, YOLO, CVAT (PART=test for eval sets)"
	@echo "make check                        check the data and split it (no GPU needed)"
	@echo "make smoke                        1-epoch run: does everything work?"
	@echo "make train                        train and evaluate on val"
	@echo "make test                         score the latest run on test (once, on the model you choose)"
	@echo "make compare RUNS=\"runs/a runs/b\" settings that differ and scores, side by side"
	@echo "Any target takes CONFIG=configs/<name>.yaml"

setup:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt

data:
	$(PY) -m tools.import_data $(FROM) -c $(CONFIG) $(if $(PART),--part $(PART))

check:
	$(PY) main.py -c $(CONFIG) --steps inspect split

smoke:
	$(PY) main.py -c configs/smoke.yaml

train:
	$(PY) main.py -c $(CONFIG)

test:
	$(PY) main.py -c $(CONFIG) --steps eval --split test

compare:
	$(PY) -m tools.compare_runs $(RUNS)
