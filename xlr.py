import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, log_loss
from torch.nn import functional as F


def supervision(logits, y, group_weight, smoothing):
    loss = F.cross_entropy(logits, y, label_smoothing=smoothing)
    if group_weight:
        # This auxiliary target is used only for aligned triples in the training file.
        rel = logits.view(-1, 3, 3).transpose(1, 2).reshape(-1, 3)
        loss = loss + group_weight * F.cross_entropy(rel, y, label_smoothing=smoothing)
    return loss


def metrics(p, y):
    pred = p.argmax(1)
    return {
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "f1": f1_score(y, pred, average=None).tolist(),
        "loss": float(
            log_loss(y, p.astype(np.float64) / p.astype(np.float64).sum(1, keepdims=True))
        ),
        "confusion": confusion_matrix(y, pred).tolist(),
    }
