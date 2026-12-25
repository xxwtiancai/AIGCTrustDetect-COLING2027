"""Tokenize official records once with pinned, unmodified pretrained tokenizers."""

import argparse
import importlib.metadata
import json
import os
import time
from pathlib import Path

import numpy as np

from task import digest, evaluation, fetch, require_training, training

MODELS = {
    "q17": ("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"),
}


def environment():
    versions = {}
    for package in [
        "torch",
        "transformers",
        "numpy",
        "tokenizers",
        "safetensors",
        "scikit-learn",
        "huggingface-hub",
        "accelerate",
        "peft",
    ]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def encode_texts(tokenizer, texts):
    """No joining, sorting, context sharing, or truncation across examples."""
    encoded: list[np.ndarray] = []
    for i in range(0, len(texts), 256):
        block = tokenizer(
            texts[i : i + 256],
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            verbose=False,
        )["input_ids"]
        encoded.extend(np.array(b, dtype=np.int32) for b in block)
    return encoded


def tokens(name, path, cache="artifacts/tokens"):
    from transformers import AutoTokenizer

    model, revision = MODELS[name]
    path = Path(path)
    if path.name == "train.json":
        require_training(path)
    key = f"{name}-{revision[:8]}-{digest(path)[:16]}"
    out = Path(cache) / f"{key}.npz"
    if out.is_file():
        with np.load(out, allow_pickle=False) as f:
            return np.split(f["tokens"], f["edges"])
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, use_fast=True)
    texts = training(path) if path.name == "train.json" else evaluation(path)[1]
    t0 = time.monotonic()
    data = encode_texts(tokenizer, texts)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{os.getpid()}.npz")
    np.savez(tmp, tokens=np.concatenate(data), edges=np.cumsum([len(s) for s in data[:-1]]))
    tmp.replace(out)
    print(
        "Encoded",
        path.name,
        len(data),
        "records in",
        round(time.monotonic() - t0, 1),
        "s",
        flush=True,
    )
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=MODELS)
    p.add_argument("splits", nargs="+")
    p.add_argument("--weights", action="store_true")
    args = p.parse_args()
    print(json.dumps(environment()), flush=True)
    for split in args.splits:
        tokens(args.name, fetch(split))
    if args.weights:
        from huggingface_hub import snapshot_download

        model, rev = MODELS[args.name]
        snapshot_download(
            model,
            revision=rev,
            allow_patterns=[
                "*.safetensors",
                "model*.index.json",
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
            ],
        )
        print("Weights cached", model, rev, flush=True)


if __name__ == "__main__":
    main()
