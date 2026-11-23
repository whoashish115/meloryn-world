"""Benchmarks for a trained world model (locally, on the training machine, or anywhere with a GPU).

    python -m wm.evaluate --model runs/base/ema_fp16.pt --vae runs/vae/vae.pt --out runs/base/eval

Reports (JSON + GIFs):
  val_loss         flow-matching loss on fixed held-out clips (lower is better)
  acc@k            fraction of pixels identical to the real game k frames after the context,
                   using the real actions (drops with k because the future is uncertain)
  control_ratio    for the same moment, how much do left-vs-right (and jump-vs-not) change the
                   dreamed frames compared with how much they change the real game (1.0 = ideal,
                   ~0 = the model ignores your inputs)
  stream_acc@k     the same with the rolling cache used for playing (should match acc@k)
  hero_acc_k@steps pixel accuracy inside Lumi's box k frames ahead, for 1, 2 and 4 sampling steps;
                   hero_tokenizer_ceiling is the best it could be
  fps@steps        dreamed frames per second while playing (decoding included)
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

from game import Game, ScriptedPlayer, SCREEN_H, SCREEN_W, encode_action
from wm.data import biome_clips, fixed_clips, hero_box
from wm.diffusion import flow_loss, rollout, StreamSampler
from wm.dit import dit_from_cfg, WorldModel, DIT_CONFIGS
from wm.fast import FastStream
from wm.train import amp_setup, autocast, save_gif8, dev_default
from wm.vae import FrameVAE, VAE_CONFIGS, vae_from_ckpt


def load_model(path, device):
    ck = torch.load(path, map_location="cpu")
    model = dit_from_cfg(ck["config"])
    sd = ck.get("ema") or ck.get("model")
    model.load_state_dict({k: v.float() for k, v in sd.items()})
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def control_test(model, vae, device, dtype, n=6, horizon=8, steps=4):
    """Counterfactual actions from identical game states: real vs dreamed divergence."""
    T = model.cfg.T
    res = {"move": [], "jump": []}                            # sums, not means of ratios: one clip where nothing happens must not decide
    for i in range(n):
        g, p = Game(1000 + i), ScriptedPlayer(np.random.default_rng(i))
        frames, acts, prev = [], [], 0
        for _ in range(int(np.random.default_rng(i).integers(60, 300))):
            prev = p.act(g)
            g.step(prev)
        for _ in range(T - 1):                                # context window
            frames.append(g.render())
            acts.append(prev)
            prev = p.act(g)
            g.step(prev)
        for name, (a1, a2) in {"move": (encode_action(-1, 0, 0), encode_action(1, 0, 0)),
                               "jump": (encode_action(0, 0, 0), encode_action(0, 1, 0))}.items():
            outs_real, outs_dream = [], []
            for a in (a1, a2):
                g2 = copy.deepcopy(g)
                real = []
                for _ in range(horizon):
                    real.append(g2.render())
                    g2.step(a)
                outs_real.append(np.stack(real))
                fr = torch.from_numpy(np.stack(frames + real))[None].to(device)
                ac = torch.tensor(acts + [a] * horizon)[None].to(device)
                ac[0, T - 1] = prev                           # first dreamed frame follows the last real action
                with autocast(device, dtype), torch.random.fork_rng(devices=[0] if device == "cuda" else []):
                    torch.manual_seed(1234 + i)               # same noise for both branches: only the action differs
                    d = rollout(model, vae, fr, ac, n_ctx=T - 1, steps=steps)
                outs_dream.append(d[0, T - 1:].cpu().numpy())
            x, _, w, _ = hero_box(g)                          # a jump is judged around Lumi: elsewhere the model may imagine new things
            at = (slice(1, None), slice(14, 144), slice(max(x - 30, 0), x + w + 30) if name == "jump" else slice(None))
            res[name].append((float((outs_dream[0][at] != outs_dream[1][at]).mean()), float((outs_real[0][at] != outs_real[1][at]).mean())))
    return {k: round(sum(d for d, _ in v) / sum(r for _, r in v), 3) if sum(r for _, r in v) > 1e-4 else None for k, v in res.items()}


@torch.no_grad()
def hero_test(model, vae, device, dtype, n=8, horizon=4, steps=4):
    """Pixel accuracy inside Lumi's true box 1..horizon frames ahead, plus the tokenizer's own ceiling."""
    T, acc, ceil = model.cfg.T, np.zeros(horizon), []
    for i in range(n):
        g, p, prev = Game(3000 + i), ScriptedPlayer(np.random.default_rng(i)), 0
        for _ in range(80 + 20 * i):
            prev = p.act(g)
            g.step(prev)
        frames, acts, boxes = [], [], []
        for _ in range(T - 1 + horizon):
            frames.append(g.render())
            acts.append(prev)
            boxes.append(hero_box(g))
            prev = p.act(g)
            g.step(prev)
        fr, ac = torch.from_numpy(np.stack(frames))[None].to(device), torch.tensor(acts)[None].to(device)
        with autocast(device, dtype):
            out = rollout(model, vae, fr, ac, n_ctx=T - 1, steps=steps)[0]
            rec = vae.decode_norm(vae.encode_norm(fr[0, -horizon:]))
        for k in range(horizon):
            x, y, w, h = boxes[T - 1 + k]
            sl = (slice(max(y, 0), y + h), slice(max(x, 0), x + w))
            real = fr[0, T - 1 + k][sl]
            acc[k] += (out[T - 1 + k][sl] == real).float().mean().item() / n if real.numel() else 1.0 / n
            ceil.append((rec[k][sl] == real).float().mean().item() if real.numel() else 1.0)
    return dict(hero_acc_1=round(float(acc[0]), 4), hero_acc_4=round(float(acc[-1]), 4), hero_tokenizer_ceiling=round(float(np.mean(ceil)), 4))


@torch.no_grad()
def stream_rollout(model, vae, frames, actions, n_ctx, steps):
    """Like wm.diffusion.rollout, with the rolling cache used for playing; returns only the dreamed frames."""
    s = StreamSampler(model, steps=steps)
    s.reset(vae.encode_norm(frames[:, :n_ctx]).float(), actions[:, :n_ctx])
    return torch.stack([vae.decode_norm(s.next(actions[:, k])) for k in range(n_ctx, frames.shape[1])], 1)


def event_clips(T, per=8, after=8, max_steps=60000):
    """Real clips in which, two frames after the context, something happens: a mote is picked up, a heart is lost, Lumi dies."""
    want, seed = {"mote": [], "heart": [], "death": []}, 0
    steps = 0
    while any(len(v) < per for v in want.values()) and steps < max_steps:
        g, p, prev = Game(7500 + seed), ScriptedPlayer(np.random.default_rng(seed)), 0
        seed += 1
        hist, pending = [], []
        for _ in range(1500):
            steps += 1
            hist.append((g.render(), prev))
            for kind, end in list(pending):
                if len(hist) == end:
                    if len(want[kind]) < per:
                        want[kind].append(hist[end - (T - 1) - 3 - after:end])
                    pending.remove((kind, end))
            mt, hp, md = g.motes_total, g.hp, g.mode
            prev = p.act(g)
            g.step(prev)
            kind = "mote" if g.motes_total > mt else "death" if g.mode == "dying" and md != "dying" else "heart" if g.hp < hp and g.mode == "play" else None
            if kind and len(hist) >= T + 3 and len(want[kind]) < per:
                pending.append((kind, len(hist) + after))
    return want


@torch.no_grad()
def event_test(model, vae, device, dtype, steps=4):
    """Do the game's rules happen in the dream? Share of clips whose counter (mote) or hearts (heart, death) match the real
    game 8 frames after the event, and the same for a model that only repeats the last frame (always 0 for mote and heart)."""
    T, res = model.cfg.T, {}
    for kind, clips in event_clips(T).items():
        if not clips:
            continue
        fr = torch.from_numpy(np.stack([np.stack([f for f, _ in c]) for c in clips])).to(device)
        ac = torch.tensor([[a for _, a in c] for c in clips], device=device)
        with autocast(device, dtype):
            out = rollout(model, vae, fr, ac, n_ctx=T - 1, steps=steps)
        box = (slice(0, 14), slice(228, 256)) if kind == "mote" else (slice(0, 14), slice(0, 34))
        same = (out[:, -1][:, box[0], box[1]] == fr[:, -1][:, box[0], box[1]]).float().mean(dim=(1, 2))
        res[f"event_{kind}"] = round(float((same >= 0.99).float().mean()), 3)
        if kind == "death":                                    # the whole picture: is she falling like in the real game?
            res["event_death_picture"] = round(float((out[:, -1] == fr[:, -1]).float().mean()), 4)
    return res


def lumi_colors(n=60):
    """Palette indices that (almost) only Lumi uses, and how many such pixels a normal frame has."""
    inside, total, per_frame = np.zeros(256), np.zeros(256), []
    g, p = Game(8000), ScriptedPlayer(np.random.default_rng(0))
    frames = []
    while len(frames) < n:
        for _ in range(7):
            g.step(p.act(g))
        if g.mode == "play" and hero_box(g)[1] > 0:
            f = g.render()
            x, y, w, h = hero_box(g)
            total += np.bincount(f.ravel(), minlength=256)
            inside += np.bincount(f[max(y, 0):y + h, max(x, 0):x + w].ravel(), minlength=256)
            frames.append(f)
    cols = np.where((total >= n * 0.5) & (inside >= 0.9 * total))[0]
    return cols, float(np.mean([np.isin(f, cols).sum() for f in frames]))


def things(clips):
    """Hearts and motes per picture, counted as exact sprites below the score line."""
    from game import assets as A
    art, res = A.theme_art(0), []
    for sprites in ([art.heart], list(art.mote)):
        n = []
        for f in clips.reshape(-1, *clips.shape[-2:]):
            for spr in sprites:
                (h, w), (ys, xs) = spr.shape, np.nonzero(spr != A.TP)
                hit = np.ones((SCREEN_H - h - 14, SCREEN_W - w), bool)
                for y, x in zip(ys[::2], xs[::2]):
                    hit &= f[14 + y:14 + y + hit.shape[0], x:x + hit.shape[1]] == spr[y, x]
                    if not hit.any():
                        break
                n.append(hit.sum())
        res.append(float(np.sum(n)) / (len(n) / len(sprites)))
    return res


@torch.no_grad()
def long_test(model, vae, device, dtype, n=4, frames=160, steps=2, ctx_t=0.04):
    """Free-running play (8 s, the model only sees its own frames): do errors pile up?

    long_lumi   share of the last 60 frames with Lumi clearly on screen (long_lumi_real: the same for the real game
                under the same blind key presses, where she can also die or be hidden)
    long_ok_k   how game-like the picture still is k frames in: pixels unchanged by encoding and decoding it again
                (real frames: 0.9999; a smeared or broken picture is lower)
    long_hearts, long_motes   how many are in the picture (_real: in the real game): the model must not fill its world with them
    """
    T, cols, usual = model.cfg.T, *lumi_colors()
    ctx, ca, keys, real = [], [], [], []
    for i in range(n):
        g, p, prev = Game(6000 + i), ScriptedPlayer(np.random.default_rng(i)), 0
        for _ in range(70 + 30 * i):
            prev = p.act(g)
            g.step(prev)
        f, a = [], []
        for _ in range(T - 1):
            f.append(g.render())
            a.append(prev)
            prev = p.act(g)
            g.step(prev)
        other = Game(6500 + i)                                # blind keys: chosen in one game, pressed in another
        for _ in range(60):
            other.step(0)
        seq, rl = [prev], []
        for _ in range(frames - 1):
            seq.append(p.act(g))
            g.step(seq[-1])
            other.step(seq[-1])
            rl.append(other.render())
        ctx.append(np.stack(f))
        ca.append(a)
        keys.append(seq)
        real.append(np.stack(rl[-60:]))
    fr, ca, keys = torch.from_numpy(np.stack(ctx)).to(device), torch.tensor(ca, device=device), torch.tensor(keys, device=device)
    out, ok = [], {}
    with autocast(device, dtype):
        s = StreamSampler(model, steps=steps, ctx_t=ctx_t)
        s.reset(vae.encode_norm(fr).float(), ca)
        for k in range(frames):
            idx = vae.decode_norm(s.next(keys[:, k]))
            out.append(idx.cpu().numpy())
            if k + 1 in (20, 80, frames):
                ok[k + 1] = float((vae.decode_norm(vae.encode_norm(idx)) == idx).float().mean())
    out = np.stack(out, 1)
    there = lambda x: float(np.mean([(0.4 * usual <= np.isin(f, cols).sum() <= 2.5 * usual) for clip in x for f in clip]))
    res = {"long_lumi": round(there(out[:, -60:]), 3), "long_lumi_real": round(there(real), 3)}
    res.update({f"long_ok_{k}": round(v, 4) for k, v in ok.items()})
    for tag, x in (("", out[:, -60::6]), ("_real", np.stack(real)[:, ::6])):
        res[f"long_hearts{tag}"], res[f"long_motes{tag}"] = (round(v, 3) for v in things(x))
    return res


def speed_test(model, vae, steps_list=(1, 2, 4), reps=30):
    """Dreamed frames per second at batch 1, decoding included: exactly what play/play_wm.py and play/serve_wm.py run."""
    cfg, out = model.cfg, {}
    dev = next(model.parameters()).device
    for s in steps_list:
        f = FastStream(copy.deepcopy(model), copy.deepcopy(vae), steps=s)
        f.reset(torch.randn(1, cfg.T - 1, cfg.zc, cfg.lat_h, cfg.lat_w, device=dev), torch.zeros(1, cfg.T - 1, dtype=torch.long, device=dev))
        n = reps if dev.type == "cuda" else 2
        for _ in range(n // 4 + 1):
            f.frame(1)
        t = time.perf_counter()
        for _ in range(n):
            f.frame(1)
        out[f"fps@{s}"] = round(n / (time.perf_counter() - t), 1)
        del f
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return out


def gpu_speed(names):
    """python -m wm.evaluate --speed [config ...]: frames/s on this machine (untrained weights; speed is the same)."""
    device = dev_default()
    amp_setup(device)
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    for name in names:
        model = WorldModel(DIT_CONFIGS[name]).to(device).eval().requires_grad_(False)
        vae = FrameVAE(VAE_CONFIGS["game" if name == "game" else "base"]).to(device).eval().requires_grad_(False)
        print(json.dumps({"gpu": gpu, "config": name, "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6), **speed_test(model, vae)}), flush=True)


def main():
    if sys.argv[1:2] == ["--speed"]:
        return gpu_speed(sys.argv[2:] or ["base", "sharp", "game"])
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="ema_fp16.pt or latest.pt")
    ap.add_argument("--vae", required=True)
    ap.add_argument("--out", default="eval")
    ap.add_argument("--clips", type=int, default=8)
    ap.add_argument("--steps", type=int, default=8, help="sampling steps for the rollouts")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    device = a.device or dev_default()
    dtype, _ = amp_setup(device)
    os.makedirs(a.out, exist_ok=True)
    vae = vae_from_ckpt(torch.load(a.vae, map_location="cpu")).to(device)
    model = load_model(a.model, device)
    T = model.cfg.T
    report = {"model": a.model, "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1)}

    fr, ac = [t.to(device) for t in fixed_clips(a.clips, T, seed=4242)]
    with torch.no_grad(), autocast(device, dtype), torch.random.fork_rng(devices=[0] if device == "cuda" else []):
        torch.manual_seed(0)
        report["val_loss"] = round(float(flow_loss(model, vae.encode_norm(fr), ac, model.null_action, 0.0)), 5)

    fr, ac = [t.to(device) for t in biome_clips(T - 1 + 32)]             # one clip per world
    with torch.no_grad(), autocast(device, dtype):
        gen = rollout(model, vae, fr, ac, n_ctx=T - 1, steps=a.steps)
    acc = (gen[:, T - 1:] == fr[:, T - 1:]).float().mean(dim=(0, 2, 3)).cpu().numpy()
    for k in (1, 4, 8, 16, 32):
        report[f"acc@{k}"] = round(float(acc[k - 1]), 4)
    save_gif8(fr, gen, os.path.join(a.out, "worlds.gif"), T - 1)

    with torch.no_grad(), autocast(device, dtype):            # playing uses the rolling cache: it must not be worse
        gs = stream_rollout(model, vae, fr, ac, T - 1, a.steps)
    sacc = (gs == fr[:, T - 1:]).float().mean(dim=(0, 2, 3)).cpu().numpy()
    for k in (1, 8, 32):
        report[f"stream_acc@{k}"] = round(float(sacc[k - 1]), 4)

    report["control_ratio"] = control_test(model, vae, device, dtype)
    report.update(event_test(model, vae, device, dtype))
    for s, h in ((1, 0.04), (2, 0.04), (4, 0.04), (2, 0.1), (4, 0.1)):     # 20 s of free play; h: how uncertain its own past frames are
        for k, v in long_test(model, vae, device, dtype, n=8, frames=400, steps=s, ctx_t=h).items():
            report[f"{k}@{s}steps" + ("" if h == 0.04 else f"_h{h}")] = v
    for s in (1, 2, 4):                                       # how few steps still look right decides the play speed
        for k, v in hero_test(model, vae, device, dtype, steps=s).items():
            report[k if k == "hero_tokenizer_ceiling" else f"{k}@{s}steps"] = v
    report.update(speed_test(model, vae))
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    from wm.tracking import Tracker                           # Weights & Biases, if a key is set
    t = Tracker(os.path.dirname(os.path.abspath(a.out)), "eval", {"steps": a.steps})
    flat = {k: v for k, v in report.items() if k != "control_ratio"}
    flat.update({f"control_{k}": v for k, v in report["control_ratio"].items()})
    t.log(dict(stage="benchmark", gif=os.path.join(a.out, "worlds.gif"), **flat))
    t.finish()


if __name__ == "__main__":
    main()
