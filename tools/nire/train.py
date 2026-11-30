#!/usr/bin/env python3
"""Train a game-specific NIRE-SR1 model.

    python train.py --config configs/sr1_small_1440p_to_4k.yaml
    python train.py --config ... --resume            # continue from <out>/last.pth
    python train.py --config ... --set train.lr=2e-4 --set data.lr_patch=96

Writes <out>/last.pth, <out>/best.pth (by validation PSNR on unseen sessions),
<out>/log.csv and <out>/config.yaml. Run check_dataset.py first.

With train.ema > 0 (default 0.999) an exponential moving average of the
weights is kept next to the trained weights. Validation, best.pth and the
exported model use the averaged weights, which are smoother and usually a bit
better than the last step's; the raw weights are kept for --resume.
"""

from __future__ import annotations

import argparse
import copy
import csv
import math
import random
import sys
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nire.config import load_config  # noqa: E402
from nire.data import FrameDataset, PatchDataset, collate_patches, scan_sessions, split_sessions  # noqa: E402
from nire.degrade import DegradeConfig  # noqa: E402
from nire.losses import NireLoss  # noqa: E402
from nire.metrics import psnr, ssim_8bit  # noqa: E402
from nire.model import ModelConfig, build_model, count_parameters  # noqa: E402


def gpu_memory(device: torch.device) -> dict:
    if device.type != "cuda":
        return {}
    free, total = torch.cuda.mem_get_info(device)
    return {
        "alloc_mb": torch.cuda.memory_allocated(device) / 2**20,
        "peak_mb": torch.cuda.max_memory_allocated(device) / 2**20,
        "reserved_mb": torch.cuda.memory_reserved(device) / 2**20,
        "free_mb": free / 2**20,
        "total_mb": total / 2**20,
    }


@torch.no_grad()
def validate(model, loader, device, amp: bool) -> dict:
    was_training = model.training
    model.eval()
    p_model, p_base, s_model, s_base, n = 0.0, 0.0, 0.0, 0.0, 0
    for lr, hr, _ in loader:
        lr, hr = lr.to(device, non_blocking=True), hr.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            out = model(lr)
        base = torch.nn.functional.interpolate(lr, size=hr.shape[-2:], mode="bilinear", align_corners=False)
        p_model += psnr(out, hr)
        p_base += psnr(base, hr)
        s_model += ssim_8bit(out, hr)
        s_base += ssim_8bit(base, hr)
        n += 1
    model.train(was_training)
    n = max(1, n)
    return {"psnr": p_model / n, "psnr_bilinear": p_base / n, "ssim": s_model / n, "ssim_bilinear": s_base / n}


class Ema:
    """Exponential moving average of a model's weights (BasicSR-style, with a short warm-up)."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int) -> None:
        d = min(self.decay, (1 + step) / (10 + step))
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.lerp_(p.detach(), 1.0 - d)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)


def lr_at(step: int, base: float, warmup: int, total: int) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], help="override, e.g. train.lr=1e-4")
    ap.add_argument("--resume", action="store_true", help="resume from <out>/last.pth")
    ap.add_argument("--device", default=None, help="cuda, cuda:1 or cpu (default: cuda if available)")
    ap.add_argument("--max-steps", type=int, default=None, help="stop early (smoke tests)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    tc, dc = cfg["train"], cfg["data"]
    out = Path(tc["out"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    random.seed(tc["seed"])
    torch.manual_seed(tc["seed"])
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type != "cuda":
        print("warning: training on CPU. This is only useful for smoke tests.", file=sys.stderr)
    amp = bool(tc["amp"]) and device.type == "cuda"
    torch.backends.cudnn.benchmark = True

    mcfg = ModelConfig.from_dict(cfg["model"])
    model = build_model(mcfg).to(device)
    print(f"model {mcfg.to_dict()} scale x{mcfg.scale:g}, {count_parameters(model):,} parameters")

    sessions = scan_sessions(dc["root"], dc.get("game"))
    train_names, val_names = split_sessions(sessions, dc.get("val_sessions"), dc.get("val_fraction", 0.15))
    print(f"{len(train_names)} training sessions, {len(val_names)} validation sessions: {val_names}")
    train_frames = [f for n in train_names for f in sessions[n]]
    val_frames = [f for n in val_names for f in sessions[n]]
    degrade_cfg = DegradeConfig.from_dict(cfg.get("degrade"))

    steps = args.max_steps or tc["steps"]
    per_step = tc["batch_frames"] * tc["accumulate"]
    train_ds = PatchDataset(train_frames, dc["lr_patch"], mcfg.unshuffle, mcfg.shuffle, degrade_cfg,
                            dc["patches_per_frame"], seed=tc["seed"], length=max(len(train_frames), steps * per_step))
    workers = int(dc["workers"])
    train_dl = DataLoader(train_ds, batch_size=tc["batch_frames"], shuffle=True, num_workers=workers,
                          pin_memory=device.type == "cuda", drop_last=True, collate_fn=collate_patches,
                          persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None)
    val_ds = FrameDataset(val_frames, mcfg.unshuffle, mcfg.shuffle, degrade_cfg, dc["val_max_frames"], dc["val_crop"])
    val_dl = DataLoader(val_ds, batch_size=1, num_workers=min(2, workers))

    criterion = NireLoss(**cfg["loss"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"], betas=(0.9, 0.99))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema_decay = float(tc.get("ema", 0.0) or 0.0)
    ema = Ema(model, ema_decay) if ema_decay > 0 else None

    step, best = 0, -1.0
    last = out / "last.pth"
    if args.resume:
        if not last.exists():
            print(f"error: --resume but {last} does not exist", file=sys.stderr)
            return 2
        ck = torch.load(last, map_location=device, weights_only=False)
        ck_cfg = ModelConfig.from_dict(ck["model_config"])
        if ck_cfg.to_dict() != mcfg.to_dict():
            hint = (f" (it was trained with rep={str(ck_cfg.rep).lower()}; add --set model.rep={str(ck_cfg.rep).lower()})"
                    if ck_cfg.rep != mcfg.rep else "")
            print(f"error: checkpoint architecture differs from config{hint}", file=sys.stderr)
            return 2
        model.load_state_dict(ck.get("model_raw", ck["model"]))
        if ema is not None:
            ema.model.load_state_dict(ck["model"] if ck.get("ema") else model.state_dict())
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        step, best = ck["step"], ck.get("best_psnr", -1.0)
        print(f"resumed at step {step}, best PSNR {best:.3f}")

    def save(path: Path, metrics: dict | None = None):
        # "model" is what export/evaluate use: the averaged weights when EMA is on.
        tmp = path.with_suffix(".tmp")
        state = {"model": (ema.model if ema is not None else model).state_dict(), "ema": ema is not None,
                 "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                 "step": step, "best_psnr": best, "model_config": mcfg.to_dict(), "config": cfg,
                 "metrics": metrics or {}, "val_sessions": val_names, "trained": True}
        if ema is not None:
            state["model_raw"] = model.state_dict()
        torch.save(state, tmp)
        tmp.replace(path)

    log_path = out / "log.csv"
    new_log = not log_path.exists() or not args.resume
    log_f = open(log_path, "w" if new_log else "a", newline="", encoding="utf-8")
    log = csv.writer(log_f)
    if new_log:
        log.writerow(["step", "lr", "loss", "parts", "val_psnr", "val_psnr_bilinear", "val_ssim", "peak_mb", "sec"])

    model.train()
    t0 = time.time()
    it = iter(train_dl)
    try:
        while step < steps:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, tc["lr"], tc["warmup_steps"], steps)
            opt.zero_grad(set_to_none=True)
            parts_acc: dict[str, float] = {}
            loss_acc = 0.0
            for _ in range(tc["accumulate"]):
                try:
                    lr_img, hr_img = next(it)
                except StopIteration:
                    it = iter(train_dl)
                    lr_img, hr_img = next(it)
                lr_img = lr_img.to(device, non_blocking=True)
                hr_img = hr_img.to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    pred = model(lr_img)
                loss, parts = criterion(pred, hr_img)  # losses run in float32
                scaler.scale(loss / tc["accumulate"]).backward()
                loss_acc += float(loss) / tc["accumulate"]
                for k, v in parts.items():
                    parts_acc[k] = parts_acc.get(k, 0.0) + v / tc["accumulate"]
            if not math.isfinite(loss_acc):
                print(f"warning: non-finite loss at step {step}; skipping update", file=sys.stderr)
                scaler.update()
                step += 1
                continue
            if tc["grad_clip"]:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema.update(model, step)
            step += 1

            if step % tc["log_every"] == 0 or step == steps:
                mem = gpu_memory(device)
                print(f"step {step:7d}  loss {loss_acc:.5f}  " + " ".join(f"{k} {v:.4f}" for k, v in parts_acc.items())
                      + (f"  peak {mem['peak_mb']:.0f}/{mem['total_mb']:.0f} MB" if mem else "")
                      + f"  {(time.time() - t0) / max(1, step):.3f}s/step", flush=True)
                log.writerow([step, opt.param_groups[0]["lr"], loss_acc, parts_acc, "", "", "", mem.get("peak_mb", ""),
                              time.time() - t0])
            if step % tc["val_every"] == 0 or step == steps:
                m = validate(ema.model if ema is not None else model, val_dl, device, amp)
                print(f"  validation (unseen sessions): PSNR {m['psnr']:.3f} dB vs bilinear {m['psnr_bilinear']:.3f}, "
                      f"SSIM {m['ssim']:.4f} vs {m['ssim_bilinear']:.4f}", flush=True)
                log.writerow([step, "", "", "", m["psnr"], m["psnr_bilinear"], m["ssim"], "", time.time() - t0])
                log_f.flush()
                if m["psnr"] > best:
                    best = m["psnr"]
                    save(out / "best.pth", m)
            if step % tc["save_every"] == 0 or step == steps:
                save(last)
    except torch.cuda.OutOfMemoryError:
        print("error: out of GPU memory. Lower train.batch_frames or data.lr_patch, raise train.accumulate, "
              "or close other GPU apps (DirectView included).", file=sys.stderr)
        save(last)
        return 3
    finally:
        log_f.close()
    print(f"done. best validation PSNR {best:.3f} dB -> {out / 'best.pth'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
