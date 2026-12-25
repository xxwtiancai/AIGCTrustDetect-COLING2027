import numpy as np
from scipy.special import softmax
from sklearn.metrics import f1_score, log_loss

from task import probabilities


def summarize(p):
    """Use only on group-major held-out scores from training data."""
    if len(p) % 3 != 0:
        raise ValueError("Expected full validation triples")
    y = np.arange(len(p)) % 3
    pred = p.argmax(1)
    return {
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "per_class": f1_score(y, pred, average=None).tolist(),
        "loss": float(log_loss(y, p)),
    }


def combine(weights, members):
    """Weighted geometric mean. Every operation on predictions is row-local."""
    weights = np.asarray(weights, dtype=np.float64)
    if (
        len(members) != len(weights)
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or weights.sum() <= 0
    ):
        raise ValueError("Provide a finite nonnegative weight per member, with positive total")
    n = len(members[0])
    logits = np.zeros((n, 3))
    for w, mat in zip(weights / weights.sum(), members):
        logits += w * np.log(np.clip(probabilities(mat, n).astype(float), 1e-8, 1))
    return softmax(logits, axis=1)
