"""Training: everything about a model, from training to its scores and failure cases.

    train.py      train the configured model family (models/)
    evaluate.py   score the trained checkpoint overall and per slice; save the failure cases (failures.py)
    failures.py   per-frame misses and false positives, as a table and as images
    models/       one adapter per detector family
    export.py     optional: checkpoint -> ONNX with a fixed interface (interface.py), scored by runner.py
"""
