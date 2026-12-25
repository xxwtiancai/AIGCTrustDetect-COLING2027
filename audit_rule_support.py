"""Recount literal document markers on the verified official training release."""

import json

import numpy as np

import task
from marker_audit import MARKS, frequencies, measure


def describe(flags, labels):
    if flags.shape != (len(labels), len(MARKS)) or flags.dtype != bool:
        raise ValueError("Expected one marker mask per training article")
    return {
        "documents_per_class": np.bincount(labels, minlength=3).tolist(),
        "documents_matching_any": np.bincount(labels[flags.any(1)], minlength=3).tolist(),
        "markers": measure(flags, labels),
    }


def audit():
    file = task.fetch("train")
    task.require_training(file)
    flags = frequencies(task.training(file))
    if len(flags) != 57600:
        raise ValueError("Wrong training release")
    labels = np.arange(len(flags)) % 3
    fit, valid = [task.rows(g) for g in task.split()]
    partitions = {
        "all_training_documents": describe(flags, labels),
        "fitting_documents": describe(flags[fit], labels[fit]),
        "held_out_documents": describe(flags[valid], labels[valid]),
    }
    if not all(partitions["fitting_documents"]["markers"][k]["retain"] for k in MARKS):
        raise ValueError("The deployed fitting-split marker criterion did not reproduce")
    return {
        "sha256": task.digest(file),
        "class_order": list(task.FIELDS),
        "decision_source": "fitting_documents",
        "unit": "documents containing the literal at least once",
        "partitions": partitions,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
