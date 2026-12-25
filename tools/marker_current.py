import task
from marker_audit import MARKS


def apply_supported(scores, flags, support):
    """Use only markers supported by the training split and present in this row."""
    keep = [support[mark]["retain"] for mark in MARKS]
    if flags.shape != (len(scores), len(MARKS)) or flags.dtype != bool:
        raise ValueError("Expected one flag per document and marker")
    mask = flags[:, keep].any(axis=1)
    result = task.probabilities(scores, len(scores)).copy()
    result[mask] = [0, 0, 1]
    return result, mask
