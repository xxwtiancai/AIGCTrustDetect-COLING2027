"""Soft edit targets for training pairs and grouped transfer splits."""

from pathlib import Path

import numpy as np

from task import split


def overlap_target(original, edited, orders=(3, 5)):
    """Fraction of new local contexts covering each edited token.

    Compare only the aligned human and refined versions of an official training
    group. The query is never paired with another document at prediction time.
    """
    if not len(edited):
        return np.zeros(0, dtype=np.float32)
    total = np.zeros(len(edited), dtype=np.float32)
    original = list(map(int, original))
    edited = list(map(int, edited))
    for k in orders:
        size = min(k, len(edited))
        grams = {tuple(original[i : i + size]) for i in range(len(original) - size + 1)}
        changed = np.fromiter(
            (tuple(edited[i : i + size]) not in grams for i in range(len(edited) - size + 1)),
            dtype=np.float32,
        )
        kernel = np.ones(size, dtype=np.float32)
        total += np.convolve(changed, kernel) / np.convolve(np.ones_like(changed), kernel)
    return total / len(orders)


def training_targets(data, groups):
    all_targets = {}
    for group in groups:
        i = int(group) * 3
        all_targets[i] = np.zeros(len(data[i]), dtype=np.float32)
        all_targets[i + 1] = np.ones(len(data[i + 1]), dtype=np.float32)
        all_targets[i + 2] = overlap_target(data[i], data[i + 2])
    # Summary for the actual training partition, with no validation/test access.
    for k in range(3):
        docs = [all_targets[int(g) * 3 + k] for g in groups]
        avg = np.fromiter((d.mean() for d in docs if d.size), dtype=float)
        count = sum(map(len, docs))
        print(
            "edit target class",
            k,
            "docs",
            len(avg),
            "tokens",
            count,
            "document mean",
            round(float(avg.mean()), 5),
            "nonzero tokens",
            sum(np.count_nonzero(d) for d in docs),
            flush=True,
        )
    return all_targets


def grouped(n, fold=0, full=False, stress=None, limit=None, seed=2027, lang_path=None):
    tr, va = split(n, fold=fold)
    if full:
        if stress or limit:
            raise ValueError("Full data training cannot be a pilot or stress split")
        return np.arange(n), np.empty(0, dtype=int)
    if stress:
        if not lang_path:
            raise ValueError("Need language indicators built on the official training set")
        lang = np.load(Path(lang_path), allow_pickle=False)
        if lang.shape != (n,) or any((lang == k).sum() < 1 for k in stress):
            raise ValueError("Missing language indicators")
        # Keep the ordinary validation fold completely outside training. Only
        # the selected languages within it are scored for the stress experiment.
        omitted = np.isin(lang, stress)
        tr = tr[~omitted[tr]]
        va = va[omitted[va]]
    if limit:
        tr = np.sort(np.random.default_rng(seed + 71).permutation(tr)[:limit])
    if not len(tr) or not len(va) or np.intersect1d(tr, va).size:
        raise ValueError("Invalid group partition")
    return tr, va
