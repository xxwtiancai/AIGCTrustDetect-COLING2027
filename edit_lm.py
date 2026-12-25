"""Multilingual decoder classifier with optional training-only local edit targets."""

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import task
from edit_targets import grouped, training_targets
from encode import MODELS, environment, tokens
from train_resume import Progress, checkpoint_due, signature
from xlr import metrics, supervision


def start_position(size, width, view, rng=None):
    delta = max(0, size - width)
    if view == "mixed":
        view = rng.choices(["head", "tail", "random"], [0.4, 0.35, 0.25])[0]
    if view == "head":
        return 0
    if view == "tail":
        return delta
    if view == "middle":
        return delta // 2
    if view == "random":
        return rng.randrange(delta + 1)
    raise ValueError(view)


def head_width(data, indices, width, multiple=64):
    """In training only, omit trailing padding while keeping room for every EOS."""
    needed = max(len(data[i]) for i in indices) + 1
    return min(width, math.ceil(needed / multiple) * multiple)


def make_batch(data, indices, width, eos, view, targets=None, rng=None):
    ids = np.full((len(indices), width), eos, dtype=np.int64)
    lengths = np.zeros(len(indices), dtype=np.int64)
    local = np.full((len(indices), width), -1.0, dtype=np.float32) if targets is not None else None
    for i, j in enumerate(indices):
        doc = data[j]
        a = start_position(len(doc), width - 1, view, rng)
        b = min(len(doc), a + width - 1)
        n = b - a
        ids[i, :n] = doc[a:b]
        lengths[i] = n
        if local is not None:
            local[i, :n] = targets[j][a:b]
    return (
        torch.from_numpy(ids),
        torch.from_numpy(lengths),
        None if local is None else torch.from_numpy(local),
    )


def native_dtype():
    return (
        torch.bfloat16
        if torch.cuda.is_bf16_supported(including_emulation=False)
        else torch.float16
    )


def adapter_targets(model, count):
    if count or model.config.model_type != "qwen3":
        raise ValueError("Use all layers of Qwen3")
    return ["q_proj", "v_proj", "o_proj", "down_proj"]


class Heads(nn.Module):
    def __init__(self, width, classes=3):
        super().__init__()
        self.token = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.docs = nn.Sequential(
            nn.LayerNorm(3 * width),
            nn.Dropout(0.12),
            nn.Linear(3 * width, 384),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(384, classes),
        )

    def forward(self, h, lengths):
        h = h.float()
        last = h[torch.arange(len(h), device=h.device), lengths]
        mask = (torch.arange(h.size(1), device=h.device)[None, :] < lengths[:, None]).unsqueeze(2)
        count = lengths.clamp_min(1)[:, None]
        mean = (h * mask).sum(1) / count
        std = (((h - mean[:, None, :]).square() * mask).sum(1) / count + 1e-6).sqrt()
        return self.docs(torch.cat((last, mean, std), dim=1)), self.token(h).squeeze(-1)


class EditLM(nn.Module):
    def __init__(self, name, rank, checkpointing=False, specialist=False, train_layers=0):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModel

        repo, revision = MODELS[name]
        net = AutoModel.from_pretrained(
            repo,
            revision=revision,
            dtype=native_dtype(),
            attn_implementation="sdpa",
            use_safetensors=True,
        )
        self.eos = net.config.eos_token_id
        if isinstance(self.eos, list):
            self.eos = self.eos[0]
        cfg = LoraConfig(
            r=rank,
            lora_alpha=rank * 2,
            lora_dropout=0.04,
            bias="none",
            target_modules=adapter_targets(net, train_layers),
        )
        self.net = get_peft_model(net, cfg)
        if checkpointing:
            self.net.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            self.net.enable_input_require_grads()
        self.heads = Heads(net.config.hidden_size, 2 if specialist else 3)
        for parameter_name, p in self.net.named_parameters():
            if p.requires_grad and p.dtype != torch.float32:
                raise TypeError("Expected FP32 adapter parameters: " + parameter_name)

    def forward(self, ids, lengths):
        # EOS is the final real position. Right padding has no causal path to it.
        with torch.autocast("cuda", dtype=native_dtype()):
            hidden = self.net(input_ids=ids, use_cache=False).last_hidden_state
        return self.heads(hidden, lengths)


def loss_for(logits, local, y, targets, edit_weight, pair_weight=None):
    if logits.size(-1) == 2:
        # Rows are training pairs [HWT, HLT]. No companion text at inference.
        if len(y) % 2:
            raise ValueError("Incomplete training pair")
        d = logits[:, 1] - logits[:, 0]
        rank = F.softplus(1 - (d[1::2] - d[::2]))
        ce = F.cross_entropy(logits, y // 2, label_smoothing=0.01, reduction="none")
        per_pair = ce.view(-1, 2).mean(1) + 0.10 * rank
        if pair_weight is not None:
            if pair_weight.shape != per_pair.shape:
                raise ValueError("Expected one weight per training pair")
            per_pair = per_pair * pair_weight
        main = per_pair.mean()
    else:
        main = supervision(logits, y, 0.10, 0.01)
    if targets is None:
        return main
    mask = targets.ge(0)
    edits = F.binary_cross_entropy_with_logits(local, targets.clamp(0, 1), reduction="none")
    per_doc = (edits * mask).sum(1) / mask.sum(1).clamp_min(1)
    return main + edit_weight * per_doc.mean()


@torch.inference_mode()
def predict(model, docs, order, bs, width, views):
    if not views or any(view not in {"head", "middle", "tail"} for view in views):
        raise ValueError("Inference requires fixed independent views")
    model.eval()
    outputs = []
    for i in range(0, len(order), bs):
        parts = []
        for view in views:
            x, n, _ = make_batch(docs, order[i : i + bs], width, model.eos, view)
            parts.append(model(x.cuda(), n.cuda())[0])
        # All supported views are fixed functions of a single input.
        outputs.append(torch.stack(parts).mean(0).softmax(-1).cpu())
    p = torch.cat(outputs).numpy()
    if p.shape[1] == 2:
        # Preserve the task label indices. Column 2 is conditional on HWT or HLT.
        return np.column_stack((p[:, 0], np.zeros_like(p[:, 0]), p[:, 1]))
    return p


def training_rows(groups, specialist):
    order = task.rows(groups)
    return order[order % 3 != 1] if specialist else order


def write_weights(model, out, epoch, make_best=True):
    from safetensors.torch import save_file

    trainable = {
        name: p.detach().cpu().contiguous()
        for name, p in model.named_parameters()
        if p.requires_grad
    }
    save_file(trainable, str(out / "staging.safetensors"), metadata={"epoch": str(epoch)})
    link = out / f"epoch{epoch}.safetensors"
    (out / "staging.safetensors").replace(link)
    if make_best:
        tmp = out / "winner.tmp"
        tmp.unlink(missing_ok=True)
        tmp.hardlink_to(link)
        tmp.replace(out / "best.safetensors")


def load_weights(model, out, epoch=None):
    from safetensors.torch import load_file

    name = "best.safetensors" if epoch is None else f"epoch{epoch}.safetensors"
    state = load_file(str(out / name))
    expected = {name for name, p in model.named_parameters() if p.requires_grad}
    if expected != set(state):
        raise ValueError("Adapter and head names do not match checkpoint")
    model.load_state_dict(state, strict=False)


def check_long_head(config):
    if (
        config.get("command") != "train"
        or not config.get("init_from")
        or config.get("model") != "q17"
        or config.get("width") != 1024
        or config.get("epochs") != 1
        or not config.get("edit_weight", 0) > 0
        or config.get("stress") not in (None, ["ar", "pt"])
        or config.get("limit") is not None
        or config.get("full")
        or config.get("train_layers")
        or config.get("specialist")
        or config.get("natural_replay")
        or config.get("partial_rate")
        or config.get("distributed_edits")
    ):
        raise ValueError(
            "--long-head requires a one-pass 1024-token Qwen 1.7B triple continuation"
        )


def verify_start(folder, config, train, valid):
    """Prevent transfer from models fitted on any held-out groups."""
    base = task.read_json(folder / "run.json")
    long_head = config.get("long_head", False)
    if long_head:
        check_long_head(config)
    for key in ("source", "model", "rank", "width", "full", "limit", "fold", "stress"):
        expected = 512 if long_head and key == "width" else config.get(key)
        if base.get(key) != expected:
            raise ValueError(f"Warm-start settings differ: {key}")
    if tuple(base["pretrained"]) != tuple(config["pretrained"]):
        raise ValueError("Changed pretrained model revision")
    if any(
        base.get(key, default) != config.get(key, default)
        for key, default in (("specialist", False), ("train_layers", 0))
    ):
        raise ValueError("Changed model role or layers")
    with np.load(folder / "groups.npz", allow_pickle=False) as parts:
        if not np.array_equal(parts["train"], train) or not np.array_equal(parts["valid"], valid):
            raise ValueError("Warm-start training groups differ")
    sha = task.digest(folder / "best.safetensors")
    if long_head:
        prior = "edit17_ar_pt" if config.get("stress") else "edit17_main"
        weights = task.read_json(Path("results") / prior / "weights.json")
        if base.get("epochs") != 2 or not any(
            row["epoch"] == 2 and row["sha256"] == sha for row in weights
        ):
            raise ValueError("Expected the original second-epoch adapter")
    return sha


def fit(args):
    task.require_training("data/train.json")
    if args.test:
        raise ValueError("Test data cannot be used in training")
    out = Path(args.out)
    if not args.resume and any(
        (out / f).exists() for f in ("best.safetensors", "run.json", "progress.pt")
    ):
        raise FileExistsError("Use a fresh training directory")
    if args.resume and not (out / "progress.pt").is_file():
        raise FileNotFoundError("Missing progress.pt")
    out.mkdir(exist_ok=True, parents=True)
    data = tokens(args.model, "data/train.json")
    train, valid = grouped(
        len(data) // 3, args.fold, args.full, args.stress, args.limit, args.seed, args.lang_path
    )
    config = dict(
        vars(args),
        environment=environment(),
        source=task.digest("data/train.json"),
        pretrained=MODELS[args.model],
        gpu=torch.cuda.get_device_name(),
        dtype=str(native_dtype()),
        train_groups=len(train),
        valid_groups=len(valid),
        gate_sha256=None,
    )
    initial = getattr(args, "init_from", None)
    if initial:
        config["init_sha256"] = verify_start(Path(initial), config, train, valid)
    long_head = getattr(args, "long_head", False)
    view = "head" if long_head else "mixed"
    if long_head:
        config["training_pad_multiple"] = 64
    config["selection_views"] = ["head"]
    targets = training_targets(data, train) if args.edit_weight else None
    active = train
    print(json.dumps(config), flush=True)
    model = EditLM(
        args.model, args.rank, args.checkpointing, args.specialist, args.train_layers
    ).cuda()
    if initial and not args.resume:
        load_weights(model, Path(initial))
    trainable = [p for p in model.net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": trainable, "lr": args.lr},
            {"params": list(model.heads.parameters()), "lr": args.lr * 2},
        ],
        weight_decay=0.01,
        fused=True,
    )
    steps = math.ceil((2 if args.specialist else 3) * len(active) / (args.batch * args.accum))
    total = steps * args.epochs
    warm = max(10, round(total * 0.06))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            min((s + 1) / warm, 1.0) * (0.1 + 0.9 * (1 + math.cos(math.pi * s / total)) * 0.5)
        ),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=native_dtype() == torch.float16, init_scale=256)
    rng = random.Random(args.seed)
    generator = np.random.default_rng(args.seed)
    progress = Progress(out, signature(config, train, valid), model, opt, sched, scaler, rng)
    first, skip, seconds, reports = 1, 0, 0.0, []
    best = -1.0
    if args.resume:
        first, skip, seconds, reports = progress.restore(steps)
        for report in reports:
            generator.permutation(active)
            score = report.get("macro_f1", float(report["epoch"]))
            if score > best:
                best = score
                winner = report["epoch"]
            print("EPOCH", json.dumps(report), flush=True)
        if reports:
            previous = out / f"epoch{winner}.safetensors"
            if not previous.is_file():
                raise FileNotFoundError("Restore the preceding epoch weights first")
            (out / "best.safetensors").unlink(missing_ok=True)
            (out / "best.safetensors").hardlink_to(previous)
            if len(valid):
                np.save(
                    out / "valid.npy", np.load(out / f"valid_e{winner}.npy", allow_pickle=False)
                )
        print(f"RESUMED e{first} step={skip}/{steps}", flush=True)
    np.savez(out / "groups.npz", train=train, valid=valid)
    (out / "run.json").write_text(json.dumps(config, indent=2))
    for epoch in range(first, args.epochs + 1):
        start = time.monotonic() - (seconds if epoch == first else 0)
        order = training_rows(generator.permutation(active), args.specialist)
        losses = []
        model.train()
        offset = skip * args.accum if epoch == first else 0
        for micro, j in enumerate(range(offset * args.batch, len(order), args.batch), offset):
            idx = order[j : j + args.batch]
            if micro % args.accum == 0:
                opt.zero_grad(set_to_none=True)
                size = min(args.batch * args.accum, len(order) - j)
            width = args.width
            if long_head:
                width = head_width(data, idx, width, config["training_pad_multiple"])
            x, n, t = make_batch(data, idx, width, model.eos, view, targets, rng)
            logits, local = model(x.cuda(), n.cuda())
            y = torch.from_numpy(idx % 3).long().cuda()
            loss = loss_for(
                logits, local, y, None if t is None else t.cuda(), args.edit_weight, None
            )
            scaler.scale(loss * len(idx) / size).backward()
            losses.append(loss.detach())
            if (micro + 1) % args.accum and j + len(idx) < len(order):
                continue
            scaler.unscale_(opt)
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            old = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old:
                sched.step()
            step = micro // args.accum + 1
            if checkpoint_due(step, steps, args.save_every):
                progress.save(epoch, step, time.monotonic() - start, reports)
            if step in (1, 10, 25, steps) or step % (10 if long_head else 100) == 0:
                mean = torch.stack(losses[-100:]).mean().item()
                if not math.isfinite(mean):
                    raise FloatingPointError("Nonfinite training loss")
                speed = (j + len(idx)) / (time.monotonic() - start)
                print(
                    f"e{epoch} {step}/{steps} loss={mean:.5f} grad={norm.item():.3f} "
                    f"docs/s={speed:.1f} peak={torch.cuda.max_memory_allocated() / 1e9:.2f}GB"
                    + (f" t={time.monotonic() - start:.2f}" if long_head else ""),
                    flush=True,
                )
        report = {"epoch": epoch, "seconds": time.monotonic() - start}
        if len(valid):
            p = predict(
                model,
                data,
                task.rows(valid),
                args.eval_batch,
                args.width,
                config["selection_views"],
            )
            report.update(metrics(p, task.rows(valid) % 3))
            np.save(out / f"valid_e{epoch}.npy", p)
        score = report.get("macro_f1", float(epoch))
        write_weights(model, out, epoch, make_best=score > best)
        if score > best:
            best = score
            if len(valid):
                np.save(out / "valid.npy", p)
        reports.append(report)
        (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reports))
        print("EPOCH", json.dumps(report), flush=True)
    print("EDIT_TRAINING_COMPLETE", flush=True)
