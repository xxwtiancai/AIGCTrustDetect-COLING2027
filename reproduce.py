"""Train the Qwen3 pair, replay it on CUDA and combine with Qwen4 IQ2."""

import argparse
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import task
from competition import PUBLISHED_P2, check_published_ids
from ensemble import combine, summarize
from marker_audit import frequencies, measure
from tools.marker_current import apply_supported

BASE = Path("artifacts/edit17_main")
BRANCH = Path("artifacts/long17_main")
PAIR = Path("artifacts/qwen3")


def register_epoch_two():
    """Use epoch 2 irrespective of which epoch won the new run's early validation."""
    chosen = BASE / "epoch2.safetensors"
    sha = task.digest(chosen)
    registry = Path("results/edit17_main/weights.json")
    if registry.exists():
        records = task.read_json(registry)
        if not any(r["epoch"] == 2 and r["sha256"] == sha for r in records):
            raise ValueError("Use a clean run directory, the epoch-2 registry differs")
    else:
        registry.parent.mkdir(parents=True, exist_ok=True)
        registry.write_text(json.dumps([{"epoch": 2, "sha256": sha}]) + "\n")
    best = BASE / "best.safetensors"
    if best.exists() and task.digest(best) == sha:
        return BASE
    # The original continuation checks best.safetensors. Preserve both the selected
    # epoch and any different winner by staging a separate, verified starting point.
    initial = BASE / "epoch2_init"
    initial.mkdir(exist_ok=True)
    for src in (chosen, BASE / "run.json", BASE / "groups.npz"):
        dst = initial / (best.name if src == chosen else src.name)
        if not dst.exists():
            shutil.copyfile(src, dst)
        if task.digest(src) != task.digest(dst):
            raise ValueError("Stale continuation file " + dst.name)
    return initial


def support_from_fit():
    task.require_training("data/train.json")
    rows = task.rows(task.split()[0])
    train = task.training()
    flags = frequencies([train[i] for i in rows])
    return measure(flags, rows % 3)


def configure(long, resume=False, initial=BASE):
    args = argparse.Namespace(
        command="train",
        out=str(BRANCH if long else BASE),
        model="q17",
        seed=2027,
        epochs=1 if long else 2,
        batch=3 if long else 6,
        eval_batch=6 if long else 9,
        accum=8 if long else 4,
        width=1024 if long else 512,
        rank=16,
        train_layers=0,
        specialist=False,
        light_weight=0,
        gate=None,
        lr=1.5e-5 if long else 8e-5,
        edit_weight=0.22,
        checkpointing=False,
        save_every=120 if long else 0,
        resume=resume,
        views="head" if long else "head,tail",
        lang_path="artifacts/transfer/groups.npy",
        test=None,
        stress=None,
        limit=None,
        fold=0,
        full=False,
    )
    if long:
        args.init_from = str(initial)
        args.long_head = True
    return args


def train(long, resume):
    import torch

    from edit_lm import fit

    args = configure(long, resume, register_epoch_two() if long else BASE)
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    fit(args)


def inputs(validation):
    if validation:
        file = task.fetch("train")
        docs = task.training(file)
        ids = task.rows(task.split()[1]).tolist()
        return file, ids, [docs[i] for i in ids], ids
    name, tag, _ = PUBLISHED_P2
    file = task.fetch(name)
    ids, texts = task.evaluation(file)
    check_published_ids(tag, task.digest(file), ids)
    return file, ids, texts, list(range(len(ids)))


def qwen3(validation):
    import torch

    from edit_lm import EditLM, load_weights, native_dtype, predict
    from encode import tokens
    from tools.long_submission import chunked_scores, whole_batch

    if not torch.cuda.is_available():
        raise RuntimeError("Use CUDA for both Qwen3 views")
    file, ids, _, rows = inputs(validation)
    docs = tokens("q17", file)
    model = EditLM("q17", 16).cuda().eval()
    cfg = model.net.config
    if getattr(cfg, "use_sliding_window", False) or getattr(cfg, "sliding_window", None):
        raise ValueError("Expected full causal attention")
    spec = {
        "source": task.digest(file),
        "precision": str(native_dtype()),
        "device": torch.cuda.get_device_name(),
        "program": task.digest(__file__),
        "encoder": task.digest("edit_lm.py"),
        "batcher": task.digest("tools/long_submission.py"),
        "capacity": cfg.max_position_embeddings,
    }
    stem = "validation" if validation else "testp2"
    cache = PAIR / (stem + "_chunks")
    load_weights(model, BASE, 2)
    short = chunked_scores(
        cache / "short",
        dict(
            spec, weights=task.digest(BASE / "epoch2.safetensors"), views=["head", "tail"], batch=6
        ),
        ids,
        rows,
        lambda block: predict(model, docs, block, 6, 512, ["head", "tail"]),
        total=2 * len(ids),
    )
    task.save_prob(PAIR / (stem + "_short.npz"), ids, short)
    load_weights(model, BRANCH, 1)
    whole = chunked_scores(
        cache / "whole",
        dict(spec, weights=task.digest(BRANCH / "epoch1.safetensors"), views=["whole"], batch=3),
        ids,
        rows,
        lambda block: whole_batch(model, docs, block, cfg.max_position_embeddings, 3),
        offset=len(ids),
        total=2 * len(ids),
    )
    task.save_prob(PAIR / (stem + "_whole.npz"), ids, whole)
    if validation:
        print("Head and tail", summarize(short))
        print("Whole article", summarize(whole))


def fuse(short, whole, q4, texts, support):
    averaged = combine([1, 1, 1], [short, whole, q4])
    return apply_supported(averaged, frequencies(texts), support)[0]


def finish(validation):
    task.fetch("train")
    support = support_from_fit()
    _, ids, texts, _ = inputs(validation)
    stem = "validation" if validation else "testp2"
    files = [PAIR / f"{stem}_{k}.npz" for k in ("short", "whole")]
    files.append(Path("artifacts/qwen4") / (stem + ".npz"))
    short, whole, q4 = (task.load_prob(f, ids) for f in files)
    scores = fuse(short, whole, q4, texts, support)
    if validation:
        print("Held-out training articles", len(ids), summarize(scores))
        return
    dest = Path("outputs/prediction.json")
    records = [{"id": i, "label": int(y)} for i, y in zip(ids, scores.argmax(1), strict=True)]
    task.check_records(records, ids)
    payload = json.dumps(records, ensure_ascii=False, separators=(",", ":")).encode()
    if dest.exists() and dest.read_bytes() != payload:
        raise FileExistsError("Keep the earlier prediction file")
    dest.parent.mkdir(exist_ok=True)
    dest.write_bytes(payload)
    print("Verified", len(ids), dest, task.digest(dest))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "action", choices=("prepare", "train-short", "train-long", "qwen3", "combine")
    )
    cli.add_argument("--validation", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if args.validation and args.action not in ("qwen3", "combine"):
        cli.error("--validation applies to inference only")
    if args.resume and args.action != "train-long":
        cli.error("--resume applies to train-long")
    if args.action == "prepare":
        subprocess.run(
            [sys.executable, "-u", "encode.py", "q17", "train", "--weights"], check=True
        )
    elif args.action.startswith("train-"):
        train(args.action == "train-long", args.resume)
    elif args.action == "qwen3":
        qwen3(args.validation)
    else:
        finish(args.validation)


if __name__ == "__main__":
    main()
