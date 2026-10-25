"""Training loops for the frame tokenizer (VAE) and the world model (diffusion transformer).

The same code runs on a local CPU (smoke tests), older GPUs (fp16 + loss scaling) and data-centre GPUs
(bf16). Every run resumes from its own checkpoint, so training can be split across many sessions.

    python -m wm.train vae   --out runs/vae  --hours 3.5 --batch 16
    python -m wm.train dyn   --out runs/base --vae runs/vae/vae.pt --hours 6 --config base
    python -m wm.train probe --vae runs/vae/vae.pt --config base --batches 8,12,16
"""
import argparse
import copy
import json
import math
import os
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from game import PALETTE, SCREEN_H, SCREEN_W
from wm.data import make_loader, fixed_clips
from wm.diffusion import flow_loss, rollout
from wm.dit import WorldModel, DIT_CONFIGS, dit_from_cfg, count_params
from wm.vae import FrameVAE, VAE_CONFIGS, vae_to_ckpt, vae_from_ckpt
from dataclasses import asdict


# ---- utilities ----------------------------------------------------------------------------
def amp_setup(device):
    """bf16 where supported (A100/H100/RTX 30xx+), fp16 + GradScaler on T4/V100, fp32 on CPU."""
    if device != "cuda":
        return None, None
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # is_bf16_supported() also counts slow emulation, so it says yes on a T4: check the hardware.
    if torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16, None
    return torch.float16, torch.amp.GradScaler("cuda")


def autocast(device, dtype):
    return torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=dtype or torch.float32,
                          enabled=dtype is not None)


class Watchdog:
    """Kills the process if training stops making progress (so a hung job can't waste paid GPU time)."""

    def __init__(self, timeout_s=900):
        self.t, self.timeout = time.time(), timeout_s
        threading.Thread(target=self._run, daemon=True).start()

    def beat(self):
        self.t = time.time()

    def _run(self):
        while True:
            time.sleep(30)
            if time.time() - self.t > self.timeout:
                print(f"[watchdog] no progress for {self.timeout}s, exiting", flush=True)
                os._exit(3)


def save_atomic(obj, path, commit=None):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)
    if commit is not None:
        commit()


def logger(path):
    def log(rec):
        print(json.dumps(rec), flush=True)
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
    return log


def step_opt(loss, model, opt, scaler, clip=1.0):
    opt.zero_grad(set_to_none=True)
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        scaler.step(opt)
        scaler.update()
    else:
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
    return float(gn)


def to_rgb_np(idx):
    return PALETTE[idx.cpu().numpy()]


def save_gif(real, gen, path, n_ctx):
    """real, gen: (T, H, W) uint8 index frames -> side-by-side GIF (real | dream) at 20 fps."""
    frames = []
    for t in range(real.shape[0]):
        a, b = to_rgb_np(real[t]), to_rgb_np(gen[t])
        sep = np.full((SCREEN_H, 4, 3), 255 if t >= n_ctx else 0, np.uint8)
        frames.append(Image.fromarray(np.concatenate([a, sep, b], axis=1)).resize((2 * (2 * SCREEN_W + 4), 2 * SCREEN_H), Image.NEAREST))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=50, loop=0)


def dev_default():
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---- tokenizer (VAE) ---------------------------------------------------------------------
def train_vae(out, hours=1.0, max_steps=30000, batch=32, config="base", lr=2e-4, kl_w=1e-5,
              workers=4, device=None, commit=None, save_every_min=15):
    device = device or dev_default()
    os.makedirs(out, exist_ok=True)
    log = logger(os.path.join(out, "log.jsonl"))
    state_path = os.path.join(out, "vae_train.pt")
    vae = FrameVAE(VAE_CONFIGS[config]).to(device)
    opt = torch.optim.AdamW(vae.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.0)
    step = 0
    if os.path.exists(state_path):
        ck = torch.load(state_path, map_location=device)
        vae.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed VAE at step {step}")
    dtype, scaler = amp_setup(device)
    per_clip = 4
    loader = make_loader(T=per_clip, batch=max(1, batch // per_clip), workers=workers)
    val = fixed_clips(4, per_clip)[0].reshape(-1, SCREEN_H, SCREEN_W).to(device)
    print(f"VAE {config}: {sum(p.numel() for p in vae.parameters()) / 1e6:.1f}M params, device {device}, amp {dtype}")
    wd = Watchdog()
    t0 = last_save = time.time()
    done = False

    def save():
        save_atomic({"model": vae.state_dict(), "opt": opt.state_dict(), "step": step}, state_path, commit)

    for frames, _ in loader:
        x = frames.to(device, non_blocking=True).reshape(-1, SCREEN_H, SCREEN_W)
        frac = step / max_steps
        cur_lr = lr * min(1.0, (step + 1) / 500) * (0.5 * (1 + math.cos(math.pi * (frac - 0.8) / 0.2)) if frac > 0.8 else 1.0)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        vae.train()
        with autocast(device, dtype):
            logits, kl = vae(x)
            rec = F.cross_entropy(logits, x.long())
            loss = rec + kl_w * kl
        gn = step_opt(loss, vae, opt, scaler)
        step += 1
        wd.beat()
        el = (time.time() - t0) / 3600
        done = step >= max_steps or el >= hours
        if step % 50 == 0 or done:
            log(dict(stage="vae", step=step, loss=round(float(loss), 5), ce=round(float(rec), 5),
                     kl=round(float(kl), 3), lr=cur_lr, gn=round(gn, 3), hours=round(el, 3)))
        if step % 1000 == 0 or done:
            vae.eval()
            with torch.no_grad(), autocast(device, dtype):
                acc = (vae(val)[0].argmax(1) == val.long()).float().mean().item()
            log(dict(stage="vae_eval", step=step, pixel_acc=round(acc, 5)))
        if time.time() - last_save > save_every_min * 60 or done:
            save()
            last_save = time.time()
        if done:
            break
    # latent statistics, so the world model sees ~unit-variance latents
    vae.eval()
    zs = []
    with torch.no_grad(), autocast(device, dtype):
        stats_clips = fixed_clips(32, 8, seed=777)[0].reshape(-1, SCREEN_H, SCREEN_W)
        for i in range(0, len(stats_clips), 32):
            mu, _ = vae.encode(stats_clips[i:i + 32].to(device))
            zs.append(mu.float())
    z = torch.cat(zs)
    vae.z_mean.copy_(z.mean(dim=(0, 2, 3)))
    vae.z_std.copy_(z.std(dim=(0, 2, 3)).clamp(min=1e-3))
    save_atomic(vae_to_ckpt(vae), os.path.join(out, "vae.pt"), commit)
    log(dict(stage="vae_done", step=step, z_mean=[round(v, 3) for v in vae.z_mean.tolist()],
             z_std=[round(v, 3) for v in vae.z_std.tolist()]))
    return os.path.join(out, "vae.pt")


# ---- world model -------------------------------------------------------------------------------
def load_vae(path, device):
    if path and os.path.exists(path):
        return vae_from_ckpt(torch.load(path, map_location=device)).to(device)
    print("WARNING: no VAE checkpoint found, using an untrained tokenizer (only for speed tests)")
    return FrameVAE(VAE_CONFIGS["base"]).to(device).eval().requires_grad_(False)


@torch.no_grad()
def ema_update(ema, model, step):
    decay = min(0.9999, (1 + step) / (10 + step))
    e = [p for p in ema.parameters()]
    m = [p.detach() for p in model.parameters()]
    torch._foreach_lerp_(e, m, 1 - decay)


def export_ema(ema, cfg, path, commit=None):
    sd = {k: v.half() for k, v in ema.state_dict().items()}
    save_atomic({"config": asdict(cfg), "ema": sd}, path, commit)


def train_dyn(out, vae_path, hours=6.0, config="base", batch=8, lr=1e-4, lr_decay_hours=0.0,
              workers=4, device=None, commit=None, compile=False, grad_ckpt=False, max_steps=10 ** 9,
              eval_every_min=45, save_every_min=15, p_drop_action=0.1):
    device = device or dev_default()
    os.makedirs(os.path.join(out, "samples"), exist_ok=True)
    log = logger(os.path.join(out, "log.jsonl"))
    ck_path = os.path.join(out, "latest.pt")
    vae = load_vae(vae_path, device)
    cfg = DIT_CONFIGS[config]
    model = WorldModel(cfg).to(device)
    model.grad_ckpt = grad_ckpt
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.01,
                            fused=(device == "cuda"))
    step, hours_total = 0, 0.0
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=device)
        assert ck["config"] == asdict(cfg), "checkpoint config differs from --config"
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step, hours_total = ck["step"], ck.get("hours_total", 0.0)
        print(f"resumed world model at step {step} ({hours_total:.2f} GPU-hours so far)")
    dtype, scaler = amp_setup(device)
    print(f"world model {config}: {count_params(model) / 1e6:.1f}M params, batch {batch}x{cfg.T} frames, "
          f"device {device}, amp {dtype}, compile {compile}")
    fwd = torch.compile(model) if compile else model
    loader = make_loader(cfg.T, batch, workers)
    tf_val = [t.to(device) for t in fixed_clips(8, cfg.T, seed=4242)]
    ro_val = [t.to(device) for t in fixed_clips(2, cfg.T + 24, seed=9090)]
    wd = Watchdog(timeout_s=1200)
    t0 = last_save = last_eval = time.time()
    run_hours, start_step = 0.0, step

    def save():
        nonlocal last_save
        save_atomic({"config": asdict(cfg), "model": model.state_dict(), "ema": ema.state_dict(),
                     "opt": opt.state_dict(), "step": step, "hours_total": hours_total + run_hours},
                    ck_path, None)
        export_ema(ema, cfg, os.path.join(out, "ema_fp16.pt"), commit)
        last_save = time.time()

    def evaluate():
        nonlocal last_eval
        with torch.no_grad(), autocast(device, dtype), torch.random.fork_rng(devices=[] if device == "cpu" else [0]):
            torch.manual_seed(0)
            fr, ac = tf_val
            vl = float(flow_loss(ema, vae.encode_norm(fr), ac, ema.null_action, p_drop_action=0.0))
            fr, ac = ro_val
            n_ctx = cfg.T // 2
            gen = rollout(ema, vae, fr, ac, n_ctx=n_ctx, steps=8)
        acc = (gen[:, n_ctx:] == fr[:, n_ctx:]).float().mean(dim=(0, 2, 3))
        path = os.path.join(out, "samples", f"step_{step:07d}.gif")
        save_gif(fr[0], gen[0], path, n_ctx)
        log(dict(stage="dyn_eval", step=step, val_loss=round(vl, 5), acc_1=round(float(acc[0]), 4),
                 acc_8=round(float(acc[min(7, len(acc) - 1)]), 4), acc_last=round(float(acc[-1]), 4), gif=path))
        last_eval = time.time()

    first = True
    for frames, acts in loader:
        frames = frames.to(device, non_blocking=True)
        acts = acts.to(device, non_blocking=True)
        run_hours = (time.time() - t0) / 3600
        remaining = hours - run_hours
        cur_lr = lr * min(1.0, (step + 1) / 1000)
        if lr_decay_hours > 0 and remaining < lr_decay_hours:
            cur_lr *= 0.1 + 0.9 * max(remaining, 0) / lr_decay_hours
        for g in opt.param_groups:
            g["lr"] = cur_lr
        with torch.no_grad(), autocast(device, dtype):
            z0 = vae.encode_norm(frames).float()
        model.train()
        try:
            with autocast(device, dtype):
                loss = flow_loss(fwd, z0, acts, model.null_action, p_drop_action)
        except Exception as e:                     # torch.compile failure -> fall back to eager
            if not (first and compile):
                raise
            print(f"torch.compile failed ({type(e).__name__}: {e}); falling back to eager", flush=True)
            fwd = model
            with autocast(device, dtype):
                loss = flow_loss(fwd, z0, acts, model.null_action, p_drop_action)
        gn = step_opt(loss, model, opt, scaler)
        ema_update(ema, model, step)
        step += 1
        first = False
        wd.beat()
        done = step >= max_steps or run_hours >= hours
        if step % 50 == 0 or done:
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else 0
            el = time.time() - t0
            log(dict(stage="dyn", step=step, loss=round(float(loss), 5), lr=cur_lr, gn=round(gn, 3),
                     hours=round(run_hours, 3), hours_total=round(hours_total + run_hours, 2),
                     mem_gb=round(mem, 1), steps_per_s=round((step - start_step) / max(el, 1e-6), 2)))
        if time.time() - last_save > save_every_min * 60 or done:
            save()
        if time.time() - last_eval > eval_every_min * 60 or done:
            evaluate()
        if done:
            break
    log(dict(stage="dyn_done", step=step, hours_total=round(hours_total + run_hours, 2)))


def probe(vae_path, config="base", batches=(8, 12, 16), steps=25, compile=False, grad_ckpt=False,
          workers=4, device=None):
    """Measure step time and peak memory for several batch sizes (a few minutes on one GPU)."""
    device = device or dev_default()
    vae = load_vae(vae_path, device)
    cfg = DIT_CONFIGS[config]
    dtype, scaler = amp_setup(device)
    results = []
    for b in batches:
        model = WorldModel(cfg).to(device)
        model.grad_ckpt = grad_ckpt
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=(device == "cuda"))
        fwd = torch.compile(model) if compile else model
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        loader = iter(make_loader(cfg.T, b, workers))
        try:
            times = []
            for i in range(steps):
                frames, acts = next(loader)
                frames, acts = frames.to(device), acts.to(device)
                if device == "cuda":
                    torch.cuda.synchronize()
                ts = time.time()
                with torch.no_grad(), autocast(device, dtype):
                    z0 = vae.encode_norm(frames).float()
                with autocast(device, dtype):
                    loss = flow_loss(fwd, z0, acts, model.null_action)
                step_opt(loss, model, opt, scaler)
                if device == "cuda":
                    torch.cuda.synchronize()
                times.append(time.time() - ts)
            st = float(np.median(times[5:]))
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else 0
            r = dict(batch=b, frames_per_step=b * cfg.T, s_per_step=round(st, 3),
                     steps_per_hour=int(3600 / st), mem_gb=round(mem, 1))
        except torch.cuda.OutOfMemoryError:
            r = dict(batch=b, oom=True)
        print(json.dumps(r), flush=True)
        results.append(r)
        del model, opt, fwd
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["vae", "dyn", "probe"])
    ap.add_argument("--out", default="runs/base")
    ap.add_argument("--vae", default="runs/vae/vae.pt")
    ap.add_argument("--config", default=None)
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--batches", default="8,12,16")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--lr-decay-hours", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--eval-every-min", type=float, default=45)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if a.stage == "vae":
        train_vae(a.out, hours=a.hours, max_steps=a.steps or 30000, batch=a.batch or 32,
                  config=a.config or "base", lr=a.lr or 2e-4, workers=a.workers, device=a.device)
    elif a.stage == "dyn":
        train_dyn(a.out, a.vae, hours=a.hours, config=a.config or "base", batch=a.batch or 8,
                  lr=a.lr or 1e-4, lr_decay_hours=a.lr_decay_hours, workers=a.workers, device=a.device,
                  compile=a.compile, grad_ckpt=a.grad_ckpt, max_steps=a.steps or 10 ** 9,
                  eval_every_min=a.eval_every_min)
    else:
        probe(a.vae, config=a.config or "base", batches=[int(x) for x in a.batches.split(",")],
              compile=a.compile, grad_ckpt=a.grad_ckpt, workers=a.workers, device=a.device)


if __name__ == "__main__":
    main()
