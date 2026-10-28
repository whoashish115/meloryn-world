"""Grow a trained world model to finer tokens: the same transformer, 4x more tokens per frame (patch 4 -> patch 2).

    python -m wm.grow --src runs/base/latest.pt --config sharp --out runs/sharp/init.pt
    python -m wm.train dyn --config sharp --init runs/sharp/init.pt ...

All attention, MLP, action and noise weights are kept; only the first and last layer (which touch the patch size) are
resized, so a fine token starts out reading its quarter of a tile the way a coarse token read a whole one. Positions use
the coarse grid's coordinates (DiTConfig.pos_ref), so a place on the screen keeps its position code.
"""
import argparse
import os
from dataclasses import asdict

import torch

from wm.dit import DIT_CONFIGS, DiTConfig, WorldModel


def resize_weights(sd, old: DiTConfig, new: DiTConfig):
    r, P, p, C = old.patch // new.patch, old.patch, new.patch, old.zc
    assert r * p == P and r >= 1
    sd = {k: v.detach().clone().float() for k, v in sd.items()}
    w = sd["patch.weight"]                                             # (D, C, P, P): sum the cells one fine cell replaces
    sd["patch.weight"] = w.view(w.shape[0], C, p, r, p, r).sum((3, 5))
    for k in ("final.weight", "final.bias"):                           # rows are (P, P, C): average them
        f = sd[k]
        sd[k] = f.view(p, r, p, r, C, -1).mean((1, 3)).reshape(p * p * C, *f.shape[1:])
    return sd


def grow(src, config, out):
    ck = torch.load(src, map_location="cpu", mmap=True)
    old, new = DiTConfig(**ck["config"]), DIT_CONFIGS[config]
    same = lambda c: (c.dim, c.depth, c.heads, c.mlp_ratio, c.zc, c.lat_h, c.lat_w, c.n_actions, c.qk)
    assert same(old) == same(new), "only the patch size may differ"
    sd = {k: resize_weights(ck["ema"], old, new) for k in ("model", "ema")}      # the averaged weights are the better start
    with torch.device("meta"):
        ref = WorldModel(new).state_dict()
    assert {k: v.shape for k, v in sd["model"].items()} == {k: v.shape for k, v in ref.items()}
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    torch.save({"config": asdict(new), **sd, "from_step": ck["step"]}, out + ".tmp")
    os.replace(out + ".tmp", out)
    print(f"grew {src} (step {ck['step']}, patch {old.patch}) to {config} (patch {new.patch}): {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--config", default="sharp")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    grow(a.src, a.config, a.out)
