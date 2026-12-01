"""Training: everything about a model, from training to the scored, production-ready ONNX.

    train.py      train the configured model family (models/)
    export.py     checkpoint -> ONNX with the production interface (interface.py)
    evaluate.py   score the exported ONNX overall and per slice; save the failure cases (failures.py)
    failures.py   per-frame misses and false positives, as a table and as images
    runner.py     run an exported model the way production does
    models/       one adapter per detector family
"""
