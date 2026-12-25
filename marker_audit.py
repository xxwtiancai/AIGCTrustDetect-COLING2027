import numpy as np

MARKS = ("**", "..", "#")


def frequencies(texts):
    return np.asarray([[s in text for s in MARKS] for text in texts], dtype=bool)


def measure(x, targets, strict_min=40):
    counts = np.stack([x[targets == i].sum(0) for i in range(3)]).T
    return {
        mark: {
            "counts": row.tolist(),
            "retain": bool(row[0] + row[1] == 0 and row[2] >= strict_min),
        }
        for mark, row in zip(MARKS, counts)
    }
