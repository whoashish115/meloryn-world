"""Sharper drawing of small things: trains only the tokenizer's decoder (seeds, digits, hearts, monsters, effects).

The encoder stays bit for bit the same, so the codes the world model learned do not change and nothing has to be relearned.
Part of the codes get a little noise, because in play the decoder draws the model's codes, which are never perfect.

    python -m wm.finedec --vae runs/vae/vae.pt --out runs/vae/vae_dec.pt --minutes 15
"""
import argparse
import copy
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from game import SCREEN_H, SCREEN_W
from wm.data import hero_frames, make_loader
from wm.suite import collect
from wm.train import amp_setup, autocast, hero_accuracy, load_vae, save_atomic
from wm.vae import vae_to_ckpt


@torch.no_grad()
def check(vae, device, dtype, noise=0.0):
    """Share of right pixels after encode + decode, on the test suite's own frames and boxes (what the model could reach at best)."""
    clips, g = collect(16), {}
    torch.manual_seed(0)
    for i in range(0, len(clips), 64):
        part = clips[i:i + 64]
        x = torch.from_numpy(np.stack([c[1][15 + c[3]] for c in part])).to(device)
        with autocast(device, dtype):
            z = vae.encode_norm(x)
            out = vae.decode_norm(z + noise * torch.randn_like(z)).cpu().numpy()
        for c, real, gen in zip(part, x.cpu().numpy(), out):
            acc = min(float((real[b] == gen[b]).mean()) for b in c[4])
            for k in (c[0].split("_")[0], c[0]):
                g.setdefault(k, []).append(acc)
    res = {k: round(float(np.mean(v)), 4) for k, v in g.items()}
    hv, hb = hero_frames(64)
    hv = hv.to(device)
    with autocast(device, dtype):
        z = vae.encode_norm(hv)
        hr = vae.decode_norm(z + noise * torch.randn_like(z))
    res["lumi"], res["picture"] = round(hero_accuracy(hr, hv, hb), 5), round(float((hr == hv).float().mean()), 5)
    hud = torch.zeros(SCREEN_H, SCREEN_W, dtype=torch.bool, device=device)
    hud[3:13, 3:37] = hud[3:12, 228:254] = True
    res["hud"] = round(float((hr == hv)[:, hud].float().mean()), 5)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--noise", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    device = a.device
    dtype, _ = amp_setup(device)
    vae = load_vae(a.vae, device)
    before = {s: check(vae, device, dtype, s) for s in (0.0, 0.1, 0.2)}
    print("before", json.dumps(before[0.0]), flush=True)
    frozen = {k: v.clone() for k, v in vae.state_dict().items() if not k.startswith("dec.")}
    dec = vae.dec.requires_grad_(True)
    ema = copy.deepcopy(dec).requires_grad_(False)
    opt = torch.optim.AdamW(dec.parameters(), lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)
    n_colors, hist, step, t0 = vae.cfg.n_colors, None, 0, time.time()
    for frames, _, mask in make_loader(4, max(1, a.batch // 4), a.workers, mask=True):
        x = frames.to(device, non_blocking=True).reshape(-1, SCREEN_H, SCREEN_W)
        m = mask.to(device, non_blocking=True).reshape(-1, 1, SCREEN_H // 4, SCREEN_W // 4).float()
        m = F.interpolate(m, scale_factor=4, mode="nearest")[:, 0]
        frac = (time.time() - t0) / 60 / a.minutes
        if frac >= 1:
            break
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, (step + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * frac)))
        with torch.no_grad(), autocast(device, dtype):
            z = vae.encode_norm(x)
        s = torch.rand(len(x), 1, 1, 1, device=device) * a.noise * (torch.rand(len(x), 1, 1, 1, device=device) < 0.5)
        z = (z + s * torch.randn_like(z)) * vae.z_std[:, None, None] + vae.z_mean[:, None, None]
        h = torch.bincount(x.flatten().long(), minlength=n_colors).float() / x.numel()
        hist = h if hist is None else 0.99 * hist + 0.01 * h
        w = ((hist + 1e-4) ** -0.5)[x.long()] * (1 + 6 * m)
        with autocast(device, dtype):
            logits = dec(z)
        ce = F.cross_entropy(logits.float(), x.long(), reduction="none")
        hard = ce.flatten(1).topk(256, dim=1).values.mean()                  # the pixels it still gets wrong
        loss = (ce * (w / w.mean())).mean() + 0.1 * hard
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(dec.parameters(), 1.0))
        if math.isfinite(gn):
            opt.step()
        d = min(0.999, (1 + step) / (10 + step))
        with torch.no_grad():
            torch._foreach_lerp_([p for p in ema.parameters()], [p.detach() for p in dec.parameters()], 1 - d)
        step += 1
        if step % 250 == 0:
            print(f"step {step} loss {float(loss):.5f} hard {float(hard):.4f} grad {gn:.2f} {(time.time() - t0) / 60:.1f} min", flush=True)
    vae.dec.load_state_dict(ema.state_dict())
    vae.eval().requires_grad_(False)
    after = {s: check(vae, device, dtype, s) for s in (0.0, 0.1, 0.2)}
    same = all(torch.equal(v, vae.state_dict()[k]) for k, v in frozen.items())
    print("encoder unchanged:", same, "steps", step, flush=True)
    for s in before:
        print(f"noise {s}: " + "  ".join(f"{k} {before[s][k]:.4f}>{after[s][k]:.4f}" for k in ("picture", "lumi", "hud", "biome", "act", "mon", "ev")), flush=True)
    print("monsters and events without noise: " + "  ".join(f"{k} {before[0.0][k]:.3f}>{after[0.0][k]:.3f}" for k in before[0.0] if k.startswith(("mon_", "ev_"))), flush=True)
    if same:
        save_atomic(vae_to_ckpt(vae), a.out, None)
        print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
