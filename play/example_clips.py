"""The clips the Space shows: for every world, several 4-second runs of the real game next to the model's dream of the
same buttons, scored, and the best few kept as small GIFs (one game pixel per GIF pixel; the page scales them up).

    python play/example_clips.py --model runs/play/ema_fp16.pt --vae runs/play/vae.pt          # needs a CUDA GPU

Writes play/example_clips/<world>-<n>.gif and clips.json. Score: share of pixels the dream gets right, times the share of
frames where Lumi is still drawn (a pretty dream that lost the heroine is not a good example).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # the project folder: game/ and wm/

import numpy as np
import torch
from PIL import Image

from game import Game, ScriptedPlayer, to_rgb
from wm.evaluate import lumi_colors
from wm.fast import FastStream
from wm.hub import load_play
from wm.train import amp_setup, dev_default

HERE = os.path.dirname(os.path.abspath(__file__))
WORLDS = ["Meadow", "Night", "Forest", "Stone", "Desert", "Snow", "Space", "Castle"]       # the game's biome order


def run(stream, T, seed, world, frames):
    """One clip: a few real frames as the model's memory, then the same buttons for the game and the dream."""
    g, bot, prev, fr, ac = Game(seed, biome=world), ScriptedPlayer(np.random.default_rng(seed)), 0, [], []
    for _ in range(12):
        g.step(0)
    for _ in range(T - 1):
        fr.append(g.render())
        ac.append(prev)
        prev = bot.act(g)
        g.step(prev)
    stream.reset(stream.encode(np.stack(fr)), torch.tensor(ac, device=stream.dev)[None])
    real, dream = [], []
    for _ in range(frames):
        real.append(g.render())                    # produced by prev
        dream.append(stream.frame(prev).copy())
        prev = bot.act(g)
        g.step(prev)
    return real, dream


def save_gif(real, dream, path):
    sep = np.full((144, 4, 3), 255, np.uint8)
    ims = [Image.fromarray(np.concatenate([to_rgb(a), sep, to_rgb(b)], 1)) for a, b in zip(real, dream)]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=50, loop=0, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "..", "runs", "play", "ema_fp16.pt"))
    ap.add_argument("--vae", default=os.path.join(HERE, "..", "runs", "play", "vae.pt"))
    ap.add_argument("--tries", type=int, default=6, help="clips made per world")
    ap.add_argument("--keep", type=int, default=3, help="best clips kept per world")
    ap.add_argument("--seconds", type=float, default=4)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(HERE, "example_clips"))
    a = ap.parse_args()
    dev = dev_default()
    amp_setup(dev)
    vae, model = load_play(dev, model=a.model, vae=a.vae)
    stream = FastStream(model, vae, steps=a.steps, ctx_t=0.04)
    lumi = np.zeros(256, bool)
    lumi[[int(c) for c in lumi_colors()[0]]] = True
    os.makedirs(a.out, exist_ok=True)
    n, index = int(a.seconds * 20), []
    for w, name in enumerate(WORLDS):
        found = []
        for k in range(a.tries):
            seed = 1000 * (w + 1) + 37 * k
            torch.manual_seed(seed)
            real, dream = run(stream, model.cfg.T, seed, w, n)
            acc = float(np.mean([(r == d).mean() for r, d in zip(real, dream)]))
            seen = float(np.mean([lumi[d].sum() >= 8 for d in dream]))
            found.append((acc * seen, acc, seen, seed, real, dream))
            print(f"{name} try {k + 1}: pixels right {acc:.3f}, Lumi drawn {seen:.2f}", flush=True)
        for j, (score, acc, seen, seed, real, dream) in enumerate(sorted(found, key=lambda x: -x[0])[:a.keep]):
            f = f"{name.lower()}-{j + 1}.gif"
            save_gif(real, dream, os.path.join(a.out, f))
            index.append(dict(file=f, world=name, seed=seed, pixels_right=round(acc, 4), lumi_drawn=round(seen, 3)))
    with open(os.path.join(a.out, "clips.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=1)
    print(f"kept {len(index)} clips in {a.out}")


if __name__ == "__main__":
    main()
