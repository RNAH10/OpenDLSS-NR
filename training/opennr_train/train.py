"""Distil a student model from captured teacher output.

    python -m opennr_train.train --data <root> --preset xs --out runs/xs

Each step takes a clip of consecutive frames and runs the model through it with its temporal feedback: the history
lanes get the previous display output reprojected along the motion vectors. With probability --teacher-forcing
that history is the teacher's previous output, otherwise the student's own (detached), which is what it sees at
run time.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from . import config as configs
from .data import ClipDataset, warp
from .features import Conditioning, build_features, crop, pad_to_field
from .losses import Distill
from .model import NeuralRenderer, count_parameters


def run_clip(model: NeuralRenderer, batch: dict, loss_fn: Distill, teacher_forcing: float,
             generator: torch.Generator | None = None):
    proxy, target, motion = batch["proxy"], batch["target"], batch["motion"]
    B, T = proxy.shape[:2]
    cond_lanes = batch["conditioning"][0].tolist()
    cond = Conditioning(style=round(cond_lanes[0] * 128), local_tone=cond_lanes[1], structure=cond_lanes[2],
                        skin=cond_lanes[3], auto_mask=cond_lanes[4])
    total = 0.0
    logs: dict[str, float] = {}
    prev_pred = None
    for t in range(T):
        history = None
        if t > 0:
            source = target[:, t - 1] if random.random() < teacher_forcing else prev_pred.detach()
            history = warp(source, motion[:, t])
        feats = build_features(proxy[:, t], history, cond, generator)
        feats, size = pad_to_field(feats, model.cfg.downsample)
        head = crop(model(feats), size)
        pred = model.compose(head, proxy[:, t], history)
        if t > 0:
            loss, terms = loss_fn(pred, target[:, t], prev_pred, target[:, t - 1], motion[:, t])
        else:
            loss, terms = loss_fn(pred, target[:, t])
        total = total + loss
        for k, v in terms.items():
            logs[k] = logs.get(k, 0.0) + v / T
        prev_pred = pred
    return total / T, logs


def cosine_lr(step: int, total: int, base: float, warmup: int) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * p))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--preset", default="xs", choices=sorted(configs.PRESETS))
    ap.add_argument("--config", type=Path, help="a ModelConfig JSON instead of --preset")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--clip-len", type=int, default=4)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--teacher-forcing", type=float, default=0.5)
    ap.add_argument("--w-temporal", type=float, default=0.5)
    ap.add_argument("--w-lpips", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bf16", action="store_true", help="bfloat16 autocast (CUDA)")
    ap.add_argument("--checkpointing", action="store_true",
                    help="recompute block activations in the backward pass: much less VRAM (8 GB GPUs), ~30%% slower")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    cfg = configs.ModelConfig.from_json(a.config.read_text()) if a.config else configs.get(a.preset)
    model = NeuralRenderer(cfg).to(a.device)
    model.checkpointing = a.checkpointing
    print(f"model {cfg.name}: {count_parameters(model) / 1e6:.2f}M parameters", flush=True)

    loss_fn = Distill(w_temporal=a.w_temporal, w_lpips=a.w_lpips).to(a.device)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 or n.endswith("prior") else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.99))

    step = 0
    if a.resume:
        state = torch.load(a.resume, map_location=a.device)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        step = state["step"]

    data = ClipDataset(a.data, a.crop, a.clip_len, holdout=False, samples_per_epoch=a.steps * a.batch, seed=a.seed)
    loader = DataLoader(data, batch_size=a.batch, num_workers=a.workers, drop_last=True,
                        persistent_workers=a.workers > 0)

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "config.json").write_text(cfg.to_json())

    def save(tag: str):
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
                    "config": json.loads(cfg.to_json())}, a.out / f"{tag}.pt")

    model.train()
    t0 = time.time()
    for batch in loader:
        if step >= a.steps:
            break
        batch = {k: v.to(a.device, non_blocking=True) for k, v in batch.items()}
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, a.steps, a.lr, a.warmup)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=a.bf16 and a.device.startswith("cuda")):
            loss, logs = run_clip(model, batch, loss_fn, a.teacher_forcing)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % a.log_every == 0 or step == 1:
            rate = step / max(time.time() - t0, 1e-6)
            terms = " ".join(f"{k}={v:.4f}" for k, v in logs.items())
            print(f"step {step} loss={float(loss.detach()):.4f} {terms} lr={opt.param_groups[0]['lr']:.2e} "
                  f"{rate:.2f} it/s", flush=True)
        if step % a.save_every == 0:
            save(f"step_{step:07d}")
    save("last")
    return model


if __name__ == "__main__":
    main()
