"""Train the Qwen4 digit predictor through step 2880 and replay it with IQ2."""

import argparse
import math
import os
import random
import time
from pathlib import Path

import numpy as np

import task
from competition import PUBLISHED_P2, check_published_ids

OUT = Path("artifacts/qwen4")
ADAPTER = OUT / "step2880.safetensors"
REPO = "unsloth/Qwen4-35B-A3B-GGUF"
REVISION = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
SHARDS = {
    "UD-Q4_K_XL": "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6",
    "UD-IQ2_XXS": "a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b",
}
TABLE = "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"
SEED, WIDTH, SWITCH, LAST, HORIZON = 3407, 512, 2208, 2880, 4320
ORDER = "729ad0bdfe2639c9ea4d41d43fa646cf6df3fb843e252347be5c3aa1e2fb35b7"
TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
)
PREFIX = (
    "Classify the passage. Answer with one digit. "
    "0 = human-written, 1 = AI-generated, 2 = human-written and then edited by AI.\n\nPassage:\n"
)
SUFFIX = "\n\nAnswer: "


def snapshot(quant):
    from huggingface_hub import hf_hub_download

    files = []
    for number, expected in enumerate((SHARDS[quant], TABLE), 1):
        name = f"{quant}/Qwen4-35B-A3B-{quant}-{number:05d}-of-00002.gguf"
        path = Path(hf_hub_download(REPO, name, revision=REVISION, token=False))
        if path.parents[1].name != REVISION or task.digest(path) != expected:
            raise ValueError(f"Unexpected model shard {name}")
        files.append(path)
    if files[0].parent != files[1].parent:
        raise ValueError("Both GGUF shards must belong to one snapshot")
    return files[0].parents[1], str(files[0].relative_to(files[0].parents[1]))


def load_model(training):
    from unsloth import FastLanguageModel  # noqa: I001
    import torch

    if not torch.cuda.is_available() or (
        training and not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise RuntimeError(
            "Use a CUDA GPU with native BF16 for training or FP16 for inference"
        )
    root, first = snapshot("UD-Q4_K_XL" if training else "UD-IQ2_XXS")
    if not training:
        free, total = torch.cuda.mem_get_info()
        gib = 1024**3
        if free < 13 * gib:
            raise RuntimeError("Insufficient GPU memory for IQ2")
        limit = 27 * gib if total >= 32 * gib else free - gib
        torch.cuda.set_per_process_memory_fraction(limit / total)
    torch.manual_seed(SEED)
    model, tok = FastLanguageModel.from_pretrained(
        model_name=str(root),
        gguf_file=first,
        gguf_packed=True,
        offload_layers="auto",
        max_seq_length=WIDTH,
        local_files_only=True,
        trust_remote_code=False,
        **({} if training else {"dtype": torch.float16}),
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=list(TARGETS),
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
    )
    model.train()
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if (
        len(params) != 260
        or sum(p.numel() for p in params.values()) != 14254080
        or any(
            "lora_" not in k or not any("." + t + "." in k for t in TARGETS)
            for k in params
        )
    ):
        raise ValueError("Unexpected attention adapter")
    return model, tok, params


def prompt(tok, text):
    left = tok.encode(PREFIX, add_special_tokens=False)
    right = tok.encode(SUFFIX, add_special_tokens=False)
    limit = WIDTH - 1 - len(left) - len(right)
    body = tok.encode(text, add_special_tokens=False)
    if limit < 1 or not text.strip() or not body:
        raise ValueError(
            "Prompt must contain the current article and leave room for an answer"
        )
    return left + body[:limit] + right


def digits(tok):
    ids = [tok.encode(str(i), add_special_tokens=False) for i in range(3)]
    if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != 3:
        raise ValueError("Each class needs a distinct single-token digit")
    return [x[0] for x in ids]


def order_for_training():
    fit, _ = task.split()
    rng = np.random.default_rng(SEED)
    order = np.array([rng.permutation(task.rows([i])) for i in rng.permutation(fit)])
    if order.shape != (4 * HORIZON, 3) or task.id_digest(order.tolist()) != ORDER:
        raise ValueError("Unexpected group split or shuffle")
    return order


def batches(order, step):
    """Four triples per update, merged after the switch from L4 to A100."""
    if not 1 <= step <= LAST:
        raise ValueError("Invalid optimizer step")
    rows = order[(step - 1) * 4 : step * 4]
    return rows.reshape(4 if step <= SWITCH else 1, -1)


def training_batch(rows, prompts, answers, pad):
    xs, ys = [], []
    for i in rows:
        p, target = prompts[i], answers[i % 3]
        if not 0 < len(p) < WIDTH:
            raise ValueError("The answer must fit in the sequence")
        tail = WIDTH - 1 - len(p)
        xs.append(p + [target] + [pad] * tail)
        ys.append([-100] * len(p) + [target] + [-100] * tail)
    return xs, ys


def multiplier(s):
    """The selected snapshot is two thirds through the original cosine schedule."""
    warm = max(10, round(HORIZON * 0.06))
    return min((s + 1) / warm, 1.0) * (
        0.1 + 0.9 * (1 + math.cos(math.pi * s / HORIZON)) * 0.5
    )


def train(stop, resume):
    task.require_training(task.fetch("train"))
    order = order_for_training()
    if ADAPTER.exists() or (OUT / "progress.pt").exists() != resume:
        raise FileExistsError(
            "Use a fresh output directory or --resume for an unfinished run"
        )
    model, tok, params = load_model(True)
    import torch
    from safetensors.torch import save_file

    from train_resume import Progress

    docs = task.training()
    prompts = {i: prompt(tok, docs[i]) for i in order[: 4 * stop].ravel()}
    answers = digits(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    weights = list(params.values())
    opt = torch.optim.AdamW(weights, lr=0.0001, weight_decay=0.001)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, multiplier)
    identity = task.id_digest(
        [ORDER, REVISION, task.digest(__file__), task.FILES["train"][1]]
    )
    progress = Progress(
        OUT,
        identity,
        model,
        opt,
        sched,
        torch.amp.GradScaler("cuda", enabled=False),
        random.Random(SEED),
    )
    progress.device = torch.device("cuda:0")
    skip, elapsed = 0, 0.0
    if resume:
        epoch, skip, elapsed, _ = progress.restore(HORIZON)
        if epoch != 1 or sched.last_epoch != skip or skip > stop:
            raise ValueError("Unexpected checkpoint position")
    OUT.mkdir(exist_ok=True, parents=True)
    start = time.monotonic() - elapsed
    for step in range(skip + 1, stop + 1):
        opt.zero_grad(set_to_none=True)
        blocks = batches(order, step)
        for rows in blocks:
            x, y = training_batch(rows, prompts, answers, pad)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(
                    input_ids=torch.tensor(x, device="cuda"),
                    labels=torch.tensor(y, device="cuda"),
                    use_cache=False,
                ).loss / len(blocks)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(weights, 1.0, error_if_nonfinite=True)
        if not norm.item() > 0:
            raise FloatingPointError("No gradient")
        opt.step()
        sched.step()
        if step % 48 == 0 or step in (1, 10, stop):
            progress.save(1, step, time.monotonic() - start, [])
    if stop == LAST:
        state = {k: p.detach().cpu().contiguous() for k, p in params.items()}
        save_file(state, str(ADAPTER), metadata={"epoch": "1", "step": str(LAST)})
        print("Adapter", ADAPTER, task.digest(ADAPTER))


def restore(params, adapter):
    import torch
    from safetensors import safe_open

    with (
        safe_open(str(adapter), framework="pt", device="cpu") as saved,
        torch.no_grad(),
    ):
        meta = saved.metadata() or {}
        if set(params) != set(saved.keys()) or (
            meta.get("epoch"),
            meta.get("step"),
        ) != ("1", str(LAST)):
            raise ValueError("Use the first-epoch step-2880 attention adapter")
        for key, param in params.items():
            value = saved.get_tensor(key)
            if value.shape != param.shape or not torch.isfinite(value).all():
                raise ValueError("Invalid adapter tensor")
            param.copy_(value)


def digit_logits(logits, positions, answers):
    """Select the final prompt position in each independent row."""
    import torch

    n = len(positions)
    if logits.ndim != 3 or logits.shape[0] != n or len(set(answers)) != 3:
        raise ValueError("Invalid class logits")
    rows = torch.arange(n, device=logits.device)
    if logits.shape[1] == n:
        columns = rows
    elif logits.shape[1] == WIDTH:
        columns = torch.as_tensor(positions, device=logits.device)
    else:
        raise ValueError("Unexpected LM output positions")
    result = logits[rows, columns][:, answers].float()
    if result.shape != (n, 3) or not torch.isfinite(result).all():
        raise FloatingPointError("Invalid digit logits")
    return result


def score(model, prompts, answers, pad):
    import torch

    x = [p + [pad] * (WIDTH - len(p)) for p in prompts]
    positions = [len(p) - 1 for p in prompts]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        output = model(
            input_ids=torch.tensor(x, device="cuda"),
            use_cache=False,
            logits_to_keep=torch.tensor(positions, device="cuda"),
        )
        return digit_logits(output.logits, positions, answers).softmax(1).cpu().numpy()


def forward(prompts, classify):
    """Use batches of three, discarding padded copies at the end."""
    if not prompts:
        raise ValueError("Empty input")
    outputs = []
    for i in range(0, len(prompts), 3):
        block = prompts[i : i + 3]
        values = classify(block + [block[-1]] * (3 - len(block)))
        outputs.append(task.probabilities(values, 3)[: len(block)])
        if i % 144 == 0:
            print("Processed", i + len(block), "of", len(prompts), flush=True)
    return np.concatenate(outputs)


def predict(validate, adapter):
    if validate:
        task.require_training(task.fetch("train"))
        ids = task.rows(task.split()[1]).tolist()
        corpus = task.training()
        texts = [corpus[i] for i in ids]
        split = "validation"
    else:
        split, tag, sha = PUBLISHED_P2
        task.FILES[split] = (tag, sha.removeprefix("sha256:"))
        file = task.fetch(split)
        ids, texts = task.evaluation(file)
        check_published_ids(tag, task.digest(file), ids)
    path = OUT / (split + ".npz")
    if path.exists():
        raise FileExistsError(f"Preserve previous scores in {path}")
    if not adapter.is_file():
        raise FileNotFoundError(adapter)
    os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
    model, tok, params = load_model(False)
    restore(params, adapter)
    model.eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    answers = digits(tok)
    prompts = [prompt(tok, t) for t in texts]
    result = forward(prompts, lambda block: score(model, block, answers, pad))
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part.npz")
    task.save_prob(tmp, ids, result)
    task.load_prob(tmp, ids)
    tmp.replace(path)
    print("Verified", path, len(ids), task.digest(path))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("train", "validate", "predict"))
    cli.add_argument("--stop-at", type=int, choices=(SWITCH, LAST), default=LAST)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--adapter", type=Path, default=ADAPTER)
    args = cli.parse_args()
    os.environ.update(
        UNSLOTH_DISABLE_STATISTICS="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        TOKENIZERS_PARALLELISM="false",
        WANDB_MODE="disabled",
    )
    if args.action == "train":
        train(args.stop_at, args.resume)
    else:
        predict(args.action == "validate", args.adapter)


if __name__ == "__main__":
    main()
