"""Data preparation: everything that happens to frames before a model sees them.

    store.py         the data store schema (the one definition of layout and fields)
    split.py         train / val / test by recording
    inspect_data.py  checks before training: sizes, leakage, label problems, box sizes
    formats/         other label formats: read datasets in (import), write the store out for trainers and scorers
"""
