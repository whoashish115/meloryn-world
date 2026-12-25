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
import random
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from game import PALETTE, SCREEN_H, SCREEN_W
from wm.data import biome_clips, make_loader, fixed_clips, hero_frames
from wm.diffusion import dream_history, flow_loss, rollout
from wm.dit import WorldModel, DIT_CONFIGS, count_params
from wm.tracking import Tracker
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
    if torch.version.hip or torch.cuda.get_device_capability()[0] >= 8:      # data-centre GPUs have it too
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


def logger(path, tracker=None):
    def log(rec):
        print(json.dumps(rec), flush=True)
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if tracker is not None:
            tracker.log(rec)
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
        if not torch.isfinite(gn):               # a broken step must not reach the weights
            return float("nan")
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


def save_strip(real, made, path, scale=2):
    """real, made: (n, H, W) uint8 index frames -> PNG, real frames on top, the model's below."""
    rows = [np.concatenate([np.pad(to_rgb_np(f), ((2, 2), (2, 2), (0, 0)), constant_values=255) for f in fr], axis=1) for fr in (real, made)]
    im = Image.fromarray(np.concatenate(rows, axis=0))
    im.resize((im.width * scale, im.height * scale), Image.NEAREST).save(path)
    return path


WORLDS = ("meadow", "night", "forest", "stone", "desert", "snow", "space", "castle")


_PIXEL_FONT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "play", "dream", "media", "fonts", "pixelify.woff2")


def label_font():
    """The page's pixel font at 16 px, where one font pixel is two image pixels: stays sharp when the GIF is scaled.
    Falls back to Pillow's own font where play/ is not copied (the training pod)."""
    try:
        return ImageFont.truetype(_PIXEL_FONT, 16)
    except OSError:
        return ImageFont.load_default()


def grid8(real, made, note="model", bg=(26, 20, 44), ink=(255, 255, 255)):
    """real, made: (8, H, W) uint8 index frames, one per world -> one picture: 4 x 2 worlds, each the real game above the model.
    bg and ink colour the gaps and the labels (a light pair makes the day-theme copy for the project page)."""
    head, bar, gap = 22, 20, 3
    w, h = SCREEN_W + gap, bar + 2 * SCREEN_H + 2 * gap
    a = np.full((head + 2 * h + gap, 4 * w + gap), 254, np.uint8)
    for b in range(8):
        x, y = gap + (b % 4) * w, head + gap + (b // 4) * h + bar
        for k, f in enumerate((real[b], made[b])):
            f = f.cpu().numpy() if torch.is_tensor(f) else f
            a[y + k * (SCREEN_H + 1):y + k * (SCREEN_H + 1) + SCREEN_H, x:x + SCREEN_W] = f
    im = Image.fromarray(a, "P")
    pal = np.zeros((256, 3), np.uint8)
    pal[:len(PALETTE)], pal[254], pal[255] = PALETTE, bg, ink
    im.putpalette(pal.tobytes())
    d, font = ImageDraw.Draw(im), label_font()
    d.fontmode = "1"                                                                       # no smoothing: two colours only
    def put(x, top, height, text):
        t, bt = font.getbbox("Mg")[1::2]
        d.text((x, top + (height - (bt - t)) // 2 - t), text.replace(" ", "  "), fill=255, font=font)   # its spaces are narrow
    put(gap + 2, 0, head + gap, f"top: real game    bottom: {note}")
    for b in range(8):
        put(gap + 2 + (b % 4) * w, head + gap + (b // 4) * h, bar, f"{b + 1} {WORLDS[b]}")
    return im


def save_grid8(real, made, path):
    grid8(real, made).save(path)
    return path


def save_gif8(real, made, path, n_ctx):
    """real, made: (8, T, H, W) -> GIF of all 8 worlds at 20 fps."""
    fr = [grid8(real[:, t], made[:, t]) for t in range(n_ctx, real.shape[1])]             # only what the model plays by itself
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=50, loop=0, optimize=False)


def hero_accuracy(out, frames, boxes):
    """Fraction of correct pixels inside Lumi's box only."""
    ok = (out == frames).float()
    return float(np.mean([ok[i, max(y, 0):y + h, max(x, 0):x + w].mean().item() for i, (x, y, w, h) in enumerate(boxes)]))


def dev_default():
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---- tokenizer (VAE) ---------------------------------------------------------------------
def train_vae(out, hours=1.0, max_steps=30000, batch=32, config="base", lr=2e-4, kl_w=1e-5,
              workers=4, device=None, commit=None, save_every_min=15):
    device = device or dev_default()
    os.makedirs(out, exist_ok=True)
    tracker = Tracker(out, "tokenizer", dict(config=config, batch=batch, lr=lr, kl_w=kl_w, max_steps=max_steps))
    log = logger(os.path.join(out, "log.jsonl"), tracker)
    state_path = os.path.join(out, "vae_train.pt")
    vae = FrameVAE(VAE_CONFIGS[config]).to(device)
    opt = torch.optim.AdamW(vae.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.0)
    step = 0
    if os.path.exists(state_path):
        ck = torch.load(state_path, map_location="cpu")
        vae.load_state_dict({**ck["model"], "palette": vae.palette})      # a changed color must not come back from the checkpoint
        if "opt" in ck:                          # none when the weights were extended for a new palette
            opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed VAE at step {step}")
    dtype, scaler = amp_setup(device)
    per_clip = 4
    loader = make_loader(T=per_clip, batch=max(1, batch // per_clip), workers=workers)
    val = fixed_clips(4, per_clip)[0].reshape(-1, SCREEN_H, SCREEN_W).to(device)
    hero_val, hero_boxes = hero_frames(16)
    hero_val = hero_val.to(device)
    n_colors = vae.cfg.n_colors
    hist = torch.ones(n_colors, device=device) / n_colors
    print(f"VAE {config}: {sum(p.numel() for p in vae.parameters()) / 1e6:.1f}M params, device {device}, amp {dtype}")
    wd = Watchdog()
    t0 = last_save = time.time()
    done = False

    def save():
        save_atomic({"model": vae.state_dict(), "opt": opt.state_dict(), "step": step}, state_path, commit)

    for frames, _ in loader:
        x = frames.to(device, non_blocking=True).reshape(-1, SCREEN_H, SCREEN_W)
        frac = max(step / max_steps, (time.time() - t0) / 3600 / hours)
        cur_lr = lr * min(1.0, (step + 1) / 500) * (0.5 * (1 + math.cos(math.pi * (frac - 0.8) / 0.2)) if frac > 0.8 else 1.0)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        vae.train()
        with autocast(device, dtype):
            logits, kl = vae(x)
            # Lumi is 0.5% of the pixels: without this the decoder can drop her and still score 99.5%
            h = torch.bincount(x.flatten().long(), minlength=n_colors).float() / x.numel()
            hist = h if step == 0 else 0.99 * hist + 0.01 * h
            w = ((hist + 1e-4) ** -0.5)[x.long()]
            ce = F.cross_entropy(logits, x.long(), reduction="none")
            rec = (ce * (w / w.mean())).mean()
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
                acc = (vae.decode(vae.encode(val)[0]).argmax(1) == val.long()).float().mean().item()
                rec_h = vae.decode(vae.encode(hero_val)[0]).argmax(1)
                hero = hero_accuracy(rec_h, hero_val, hero_boxes)
            os.makedirs(os.path.join(out, "samples"), exist_ok=True)
            pic = save_strip(hero_val[:3], rec_h[:3].to(torch.uint8), os.path.join(out, "samples", f"step_{step:07d}.png"))
            log(dict(stage="vae_eval", step=step, pixel_acc=round(acc, 5), hero_acc=round(hero, 5), image=pic))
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
    tracker.finish()
    return os.path.join(out, "vae.pt")


def focus_weight(mask, focus):
    """(B, T, h, w) mask of small important things -> loss weights, taken from where they were one frame earlier.

    Weighting where things turn out to be would teach that rare things are common (measured: 6 x too many motes and 10 x too
    many hearts in free play). The previous frame is visible to the model, so weighting by it changes no probability."""
    m = F.max_pool2d(mask.float(), 3, 1, 1)                       # and a little around them: they move
    return 1.0 + focus * torch.cat([torch.zeros_like(m[:, :1]), m[:, :-1]], 1)


# ---- world model -------------------------------------------------------------------------------
def load_vae(path, device):
    if path and os.path.exists(path):
        return vae_from_ckpt(torch.load(path, map_location="cpu")).to(device)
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
              eval_every_min=45, save_every_min=15, test_every_min=15, p_drop_action=0.1, focus=8.0, init=None,
              self_p=0.0, self_after=0.0):
    device = device or dev_default()
    os.makedirs(os.path.join(out, "samples"), exist_ok=True)
    tracker = Tracker(out, "dynamics", dict(config=asdict(DIT_CONFIGS[config]), batch=batch, lr=lr, focus=focus))
    log = logger(os.path.join(out, "log.jsonl"), tracker)
    ck_path = os.path.join(out, "latest.pt")
    vae = load_vae(vae_path, device)
    cfg = DIT_CONFIGS[config]
    model = WorldModel(cfg).to(device)
    model.grad_ckpt = grad_ckpt
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.01,
                            fused=(device == "cuda"))
    step, hours_total = 0, 0.0
    if init and not os.path.exists(ck_path):                 # start from grown weights (wm/grow.py), fresh optimizer
        ck = torch.load(init, map_location="cpu")
        assert ck["config"] == asdict(cfg), "--init was made for another config"
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        del ck
        print(f"started from {init}")
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu", mmap=True)
        same = lambda c: {k: v for k, v in c.items() if k != "T"}          # the window length may change between runs
        assert same(ck["config"]) == same(asdict(cfg)), "checkpoint config differs from --config"
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step, hours_total = ck["step"], ck.get("hours_total", 0.0)
        del ck
        print(f"resumed world model at step {step} ({hours_total:.2f} GPU-hours so far)")
    dtype, scaler = amp_setup(device)
    print(f"world model {config}: {count_params(model) / 1e6:.1f}M params, batch {batch}x{cfg.T} frames, "
          f"device {device}, amp {dtype}, compile {compile}")
    fwd = torch.compile(model) if compile else model
    loader = make_loader(cfg.T, batch, workers, mask=focus > 0)
    tf_val = [t.to(device) for t in fixed_clips(8, cfg.T, seed=4242)]
    ro_val = [t.to(device) for t in biome_clips(cfg.T + 24)]             # one clip per biome
    wd = Watchdog(timeout_s=1200)
    test_every_min = 60 if cfg.patch < 4 else 30          # the complete suite takes about half a minute
    t0 = last_save = time.time()
    last_eval = t0 - eval_every_min * 60 + 600             # first benchmark 10 minutes after a start
    run_hours, start_step = 0.0, step

    def save():
        nonlocal last_save
        if not math.isfinite(float(torch.stack(torch._foreach_norm([p.detach() for p in model.parameters()])).sum())):
            print("weights are broken: keeping the previous checkpoint, exiting to resume from it", flush=True)
            os._exit(4)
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
        extra = {}
        try:                                     # the numbers that matter for playing; never worth stopping a run for
            from wm.evaluate import hero_test, control_test, long_test
            extra = hero_test(ema, vae, device, dtype, n=12)
            extra.update(long_test(ema, vae, device, dtype))
            extra.update({f"control_{k}": v for k, v in control_test(ema, vae, device, dtype, n=6).items() if v is not None})
        except Exception as e:
            print(f"benchmarks skipped: {type(e).__name__}: {e}", flush=True)
        path = os.path.join(out, "samples", f"step_{step:07d}.gif")
        save_gif8(fr, gen, path, n_ctx)
        log(dict(stage="dyn_eval", step=step, val_loss=round(vl, 5), acc_1=round(float(acc[0]), 4),
                 acc_8=round(float(acc[min(7, len(acc) - 1)]), 4), acc_last=round(float(acc[-1]), 4), **extra, gif=path))
        last_eval = time.time()

    def quick_test():
        """Every 30 minutes (60 for the fine model): held-out loss and the complete test suite (wm/suite.py)."""
        nonlocal last_test
        t1 = time.time()
        with torch.no_grad(), autocast(device, dtype), torch.random.fork_rng(devices=[] if device == "cpu" else [0]):
            torch.manual_seed(0)
            fr, ac = tf_val
            vl = float(flow_loss(ema, vae.encode_norm(fr), ac, ema.null_action, p_drop_action=0.0))
        from wm.suite import suite
        res, real, gen = suite(ema, vae, device, dtype)            # every biome, action, monster and event
        pic = save_grid8(real, gen, os.path.join(out, "samples", f"test_{step:07d}.png"))
        log(dict(stage="dyn_test", image=pic, step=step, val_loss=round(vl, 5), **res,
                 seconds=round(time.time() - t1, 2)))
        last_test = time.time()

    with torch.no_grad(), autocast(device, dtype):            # what the tokenizer can show at best
        hv, hb = hero_frames(16)
        hv = hv.to(device)
        hr = vae.decode_norm(vae.encode_norm(hv))
        w8 = ro_val[0][:, 0]
        w8r = vae.decode_norm(vae.encode_norm(w8))
    log(dict(stage="tokenizer_check", step=step, hero_acc=round(hero_accuracy(hr, hv, hb), 5), pixel_acc=round(float((hr == hv).float().mean()), 5),
             image=save_grid8(w8, w8r, os.path.join(out, "samples", f"tokenizer_{step:07d}.png"))))
    first, bad, losses, own, last_test = True, 0, [], [], time.time() - test_every_min * 60 + 60     # first test after a minute
    for frames, acts, *extra in loader:
        weight = focus_weight(extra[0].to(device, non_blocking=True), focus) if extra else None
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
        dreamed = None
        if self_p > 0 and hours_total + run_hours >= self_after and random.random() < self_p:
            with autocast(device, dtype):          # continue from the model's own frames, so errors do not pile up in play
                dreamed = dream_history(ema, z0, acts, r=min(random.choice((1, 1, 2, 3, 4, 6, 8, 12)), cfg.T // 2 - 1))

        def train_step():
            with autocast(device, dtype):
                loss = flow_loss(fwd, z0, acts, model.null_action, p_drop_action, weight, dreamed)
            return loss, step_opt(loss, model, opt, scaler)
        try:
            loss, gn = train_step()
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as e:                     # torch.compile failure (forward or backward) -> fall back to eager
            if not (first and compile):
                raise
            print(f"torch.compile failed ({type(e).__name__}: {str(e)[:500]}); falling back to eager", flush=True)
            fwd = model
            opt.zero_grad(set_to_none=True)
            loss, gn = train_step()
        ema_update(ema, model, step)
        (losses if dreamed is None else own).append(loss.detach())     # own-frames clips are harder: their loss gets its own curve
        bad = bad + 1 if not math.isfinite(gn) and scaler is None else 0
        if bad >= 20:                            # diverged: leave, and resume from the last good checkpoint
            print("20 broken steps in a row, exiting to resume from the last checkpoint", flush=True)
            os._exit(4)
        step += 1
        first = False
        wd.beat()
        done = step >= max_steps or run_hours >= hours
        if step % 50 == 0 or done:
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else 0
            el = time.time() - t0
            wn = float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.detach() for p in model.parameters()]))))
            last = losses[-1] if losses else loss
            avg = float(torch.stack(losses or [last]).float().mean())
            own_avg = {"loss_own": round(float(torch.stack(own).float().mean()), 5)} if own else {}
            losses, own = [], []
            if not math.isfinite(wn):
                print("weights are broken, exiting to resume from the last checkpoint", flush=True)
                os._exit(4)
            log(dict(stage="dyn", step=step, loss=round(float(last), 5), loss_avg=round(avg, 5), **own_avg, weight_norm=round(wn, 2), lr=cur_lr, gn=round(gn, 3),
                     hours=round(run_hours, 3), hours_total=round(hours_total + run_hours, 2),
                     mem_gb=round(mem, 1), steps_per_s=round((step - start_step) / max(el, 1e-6), 2),
                     frames_per_s=round((step - start_step) * batch * cfg.T / max(el, 1e-6), 1),
                     frames_seen_M=round(step * batch * cfg.T / 1e6, 3)))
        if time.time() - last_save > save_every_min * 60 or done:
            save()
        try:
            if time.time() - last_eval > eval_every_min * 60 or done:
                last_eval = last_test = time.time()
                evaluate()
            elif time.time() - last_test > test_every_min * 60:
                last_test = time.time()
                quick_test()
        except Exception as e:                   # a test must never stop the training
            print(f"test failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
        wd.beat()
        if done:
            break
    log(dict(stage="dyn_done", step=step, hours_total=round(hours_total + run_hours, 2)))
    tracker.finish()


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
    ap.add_argument("--self-p", type=float, default=0.0, help="share of steps trained on the model's own frames")
    ap.add_argument("--self-after", type=float, default=0.0, help="start that after this many hours of this run")
    ap.add_argument("--init", default=None, help="starting weights from wm.grow, used only if there is no checkpoint yet")
    ap.add_argument("--focus", type=float, default=8.0, help="extra loss weight on Lumi, monsters and motes (0 = off)")
    a = ap.parse_args()
    if a.stage == "vae":
        train_vae(a.out, hours=a.hours, max_steps=a.steps or 30000, batch=a.batch or 32,
                  config=a.config or "base", lr=a.lr or 2e-4, workers=a.workers, device=a.device)
    elif a.stage == "dyn":
        train_dyn(a.out, a.vae, hours=a.hours, config=a.config or "base", batch=a.batch or 8,
                  lr=a.lr or 1e-4, lr_decay_hours=a.lr_decay_hours, workers=a.workers, device=a.device,
                  compile=a.compile, grad_ckpt=a.grad_ckpt, max_steps=a.steps or 10 ** 9,
                  eval_every_min=a.eval_every_min, focus=a.focus, init=a.init, self_p=a.self_p, self_after=a.self_after)
    else:
        probe(a.vae, config=a.config or "base", batches=[int(x) for x in a.batches.split(",")],
              compile=a.compile, grad_ckpt=a.grad_ckpt, workers=a.workers, device=a.device)


if __name__ == "__main__":
    main()
