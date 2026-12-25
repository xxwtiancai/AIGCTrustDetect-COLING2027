import json
from pathlib import Path

import numpy as np

import task
from edit_lm import predict

BASE = Path("artifacts/edit17_main")


BRANCH = Path("artifacts/long17_main")


def chunked_scores(folder, spec, ids, rows, forward, *, offset=0, total=None):
    """Only reuse complete chunks from this exact input, order, model and precision."""
    if len(ids) != len(rows) or not len(ids):
        raise ValueError("Inconsistent record counts")
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "run.json"
    config = {**spec, "order": task.id_digest(ids), "rows": len(ids), "chunk": 144}
    if manifest.exists():
        if task.read_json(manifest) != config:
            raise ValueError("Incompatible cached inference")
    else:
        if any(folder.glob("chunk_*.npz")):
            raise ValueError("Unregistered prediction chunks")
        temp = folder / "run.tmp"
        temp.write_text(json.dumps(config, indent=2) + "\n")
        temp.replace(manifest)
    chunks = []
    for start in range(0, len(ids), 144):
        end = min(start + 144, len(ids))
        cache = folder / f"chunk_{start}.npz"
        if not cache.exists():
            p = forward(rows[start:end])
            temp = cache.with_suffix(".partial.npz")
            task.save_prob(temp, ids[start:end], p)
            temp.replace(cache)
        chunks.append(task.load_prob(cache, ids[start:end]))
        print("Replayed", offset + end, "of", total or len(ids), flush=True)
    return np.concatenate(chunks)


def whole_batch(model, docs, rows, capacity, batch_size, score=predict):
    """Use each article's own padded length. Every row includes its complete text and EOS."""
    if batch_size < 1:
        raise ValueError("Expected a positive whole-document batch size")
    buckets: dict[int, list[int]] = {}
    for pos, index in enumerate(rows):
        length = len(docs[index]) + 1
        if not 2 <= length <= capacity:
            raise ValueError("Cannot read the complete document with this model")
        width = min(capacity, (length + 127) // 128 * 128) if batch_size > 1 else length
        buckets.setdefault(width, []).append(pos)
    output = np.empty((len(rows), 3), dtype=np.float32)
    for width, positions in buckets.items():
        indices = [rows[i] for i in positions]
        bs = min(batch_size, max(1, 12288 // width))
        p = score(model, docs, indices, bs, width, ["head"])
        output[positions] = task.probabilities(p, len(indices))
    return task.probabilities(output, len(rows))
