"""Benchmarks for a trained world model (locally, on the training machine, or anywhere with a GPU).

    python -m wm.evaluate --model runs/base/ema_fp16.pt --vae runs/vae/vae.pt --out runs/base/eval

Reports (JSON + GIFs):
  val_loss         flow-matching loss on fixed held-out clips (lower is better)
  acc@k            fraction of pixels identical to the real game k frames after the context,
                   using the real actions (drops with k because the future is uncertain)
  control_ratio    for the same moment, how much do left-vs-right (and jump-vs-not) change the
                   dreamed frames compared with how much they change the real game (1.0 = ideal,
                   ~0 = the model ignores your inputs)
  fps@steps        dreamed frames per second at batch 1 for several sampling-step counts
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from game import Game, ScriptedPlayer, encode_action
from wm.data import fixed_clips
from wm.diffusion import flow_loss, rollout, sample_next
from wm.dit import dit_from_cfg
from wm.train import amp_setup, autocast, save_gif, dev_default
from wm.vae import vae_from_ckpt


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
    res = {"move": [], "jump": []}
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
            real_div = float((outs_real[0][1:] != outs_real[1][1:]).mean())
            dream_div = float((outs_dream[0][1:] != outs_dream[1][1:]).mean())
            if real_div > 1e-4:
                res[name].append(dream_div / real_div)
    return {k: round(float(np.mean(v)), 3) if v else None for k, v in res.items()}


@torch.no_grad()
def speed_test(model, device, dtype, steps_list=(2, 4, 8), reps=6):
    cfg = model.cfg
    ctx = torch.randn(1, cfg.T - 1, cfg.zc, cfg.lat_h, cfg.lat_w, device=device)
    ca = torch.zeros(1, cfg.T - 1, dtype=torch.long, device=device)
    a = torch.zeros(1, dtype=torch.long, device=device)
    out = {}
    for s in steps_list:
        with autocast(device, dtype):
            sample_next(model, ctx, ca, a, steps=s)           # warm-up
            if device == "cuda":
                torch.cuda.synchronize()
            t = time.time()
            for _ in range(reps):
                sample_next(model, ctx, ca, a, steps=s)
            if device == "cuda":
                torch.cuda.synchronize()
        out[f"fps@{s}"] = round(reps / (time.time() - t), 2)
    return out


def main():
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

    fr, ac = [t.to(device) for t in fixed_clips(4, T - 1 + 32, seed=9090)]
    with torch.no_grad(), autocast(device, dtype):
        gen = rollout(model, vae, fr, ac, n_ctx=T - 1, steps=a.steps)
    acc = (gen[:, T - 1:] == fr[:, T - 1:]).float().mean(dim=(0, 2, 3)).cpu().numpy()
    for k in (1, 4, 8, 16, 32):
        report[f"acc@{k}"] = round(float(acc[k - 1]), 4)
    for i in range(2):
        save_gif(fr[i], gen[i], os.path.join(a.out, f"dream_{i}.gif"), T - 1)

    report["control_ratio"] = control_test(model, vae, device, dtype)
    report.update(speed_test(model, device, dtype))
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
