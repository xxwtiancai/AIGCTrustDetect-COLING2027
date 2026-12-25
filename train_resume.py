"""Resume a Colab LoRA run at an optimizer boundary, without saving frozen weights."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def checkpoint_due(step, steps, interval):
    """Include an early recovery point before the first long interval."""
    return interval > 0 and (step == 10 or step % interval == 0 or step == steps)


def signature(config, train, valid):
    # Machine, output location and checkpoint frequency can change after an eviction.
    ignored = {"out", "lang_path", "resume", "save_every", "gpu", "environment", "eval_batch"}
    options = {k: v for k, v in config.items() if k not in ignored}
    # Earlier runs also used head-only epoch selection, but did not name it.
    if options.get("selection_views") == ["head"]:
        options.pop("selection_views")
    digest = hashlib.sha256(json.dumps(options, sort_keys=True).encode())
    for groups in (train, valid):
        indices = np.asarray(groups, dtype="<i8")
        digest.update(len(indices).to_bytes(8, "big"))
        digest.update(indices.tobytes())
    return digest.hexdigest()


def trainable(model):
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


class Progress:
    def __init__(self, out, identity, model, opt, sched, scaler, rng):
        self.path = Path(out) / "progress.pt"
        self.identity = identity
        self.model = model
        self.opt = opt
        self.sched = sched
        self.scaler = scaler
        self.rng = rng
        self.device = next(model.parameters()).device

    def save(self, epoch, step, seconds, reports):
        state = {
            "signature": self.identity,
            "epoch": epoch,
            "step": step,
            "seconds": seconds,
            "reports": reports,
            "weights": {k: p.detach() for k, p in trainable(self.model).items()},
            "optimizer": self.opt.state_dict(),
            "scheduler": self.sched.state_dict(),
            "scaler": self.scaler.state_dict(),
            "views": self.rng.getstate(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        }
        temp = self.path.with_suffix(".partial")
        torch.save(state, temp)
        temp.replace(self.path)
        print(f"CHECKPOINT e{epoch} step={step} bytes={self.path.stat().st_size}", flush=True)

    def restore(self, steps):
        state = torch.load(self.path, weights_only=True, map_location="cpu")
        if state["signature"] != self.identity:
            raise ValueError("Changed training settings or group indices")
        epoch, step, reports = state["epoch"], state["step"], state["reports"]
        if not 0 < step <= steps or [r["epoch"] for r in reports] != list(range(1, epoch)):
            raise ValueError("Invalid checkpoint position")
        params = trainable(self.model)
        if list(params) != list(state["weights"]):
            raise ValueError("Trainable parameters differ from checkpoint")
        with torch.no_grad():
            for name, p in params.items():
                p.copy_(state["weights"][name])
        self.opt.load_state_dict(state["optimizer"])
        self.sched.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.rng.setstate(state["views"])
        torch.set_rng_state(state["torch"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"], self.device)
        return epoch, step, state["seconds"], reports
