import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = "https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download"


FILES = {
    "train": (
        "task1-training-v1",
        "621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b",
    ),
    "testp2": (
        "task1-phase2-v1",
        "755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139",
    ),
}


FIELDS = ("human_written_text", "llm_generated_text", "llm_refined_text")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name, directory="data"):
    """Pin files from the organizer's release. Never fall back to another phase."""
    tag, sha = FILES[name]
    dest = Path(directory) / f"{name}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(f".part.{os.getpid()}")
        try:
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "-sSL",
                    "--retry",
                    "4",
                    "--max-time",
                    "900",
                    f"{ROOT}/{tag}/{dest.name}",
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            if digest(tmp) != sha:
                raise ValueError(f"Downloaded {name} checksum mismatch")
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    if digest(dest) != sha:
        raise ValueError(f"Unexpected file at {dest}, will not overwrite it")
    return dest


def read_json(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def split(n=19200, seed=2027, fold=0):
    """Each split indexes *groups*, before flattening their three related texts."""
    if not 0 <= fold < 10:
        raise ValueError("Use fold 0..9")
    val = np.sort(np.array_split(np.random.default_rng(seed).permutation(n), 10)[fold])
    return np.setdiff1d(np.arange(n), val), val


def rows(groups):
    return (np.asarray(groups)[:, None] * 3 + np.arange(3)).ravel()


def require_training(path):
    if Path(path).name != "train.json" or digest(path) != FILES["train"][1]:
        raise ValueError("Only the official training release is permitted here")


def training(path="data/train.json"):
    data = read_json(path)
    if not data or len({x["group_id"] for x in data}) != len(data):
        raise ValueError("Expected unique, nonempty training groups")
    return [r[k] for r in data for k in FIELDS]


def evaluation(path):
    data = read_json(path)
    if not isinstance(data, list) or not data:
        raise ValueError("Expected a nonempty evaluation array")
    ids = [r["id"] for r in data]
    if any(type(i) not in (str, int) or i == "" for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Invalid or duplicate test ID")
    if any(not isinstance(r["text"], str) or {"label", "group_id"}.intersection(r) for r in data):
        raise ValueError("Expected test data containing id and text, no labels or groups")
    return ids, [r["text"] for r in data]


def probabilities(prob, n):
    p = np.asarray(prob)
    if p.shape != (n, 3) or not np.isfinite(p).all() or (p < 0).any() or (p > 1.00001).any():
        raise ValueError("Invalid probability matrix")
    if not np.allclose(p.sum(1), 1, atol=1e-5):
        raise ValueError("Each prediction must sum to one")
    return p


def id_digest(ids):
    return hashlib.sha256(
        json.dumps(list(ids), ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def save_prob(path, ids, p):
    """Bind scores to file order without saving the source texts."""
    np.savez(path, order=id_digest(ids), proba=probabilities(p, len(ids)))


def load_prob(path, ids):
    with np.load(path, allow_pickle=False) as d:
        if str(d["order"]) != id_digest(ids):
            raise ValueError(f"{path} was produced for different IDs or a different order")
        return probabilities(d["proba"], len(ids))


def check_records(pred, ids):
    if not isinstance(pred, list) or len(pred) != len(ids) or not ids or len(set(ids)) != len(ids):
        raise ValueError("Wrong number of predictions or non-unique IDs")
    for i, (row, orig) in enumerate(zip(pred, ids)):
        if not isinstance(row, dict) or set(row) != {"id", "label"}:
            raise ValueError(f"Unexpected fields at row {i}")
        if type(row["id"]) is not type(orig) or row["id"] != orig:
            raise ValueError(f"Wrong ID or ordering at row {i}")
        if type(row["label"]) is not int or row["label"] not in (0, 1, 2):
            raise ValueError(f"Invalid label at row {i}")
