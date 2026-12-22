"""Play inside the trained world model: every frame you see is dreamed by the neural network.

    python play/play_wm.py --model runs/play/ema_fp16.pt --vae runs/play/vae.pt
    python play/play_wm.py --model ... --vae ... --compare      # real game on the left, dream on the right
    python play/play_wm.py --repo USER/Meloryn-S-180M            # weights published on Hugging Face

Controls: Left/Right or A/D move, Space/Z/Up jump, X/J attack.
          R restart from a new real level, Esc quit. If Lumi is gone for 3 s, a new dream begins by itself. The default is 2 drawing steps: with 1 the world empties into a plain road.
With the final model on an RTX 3050: 15 / 10.5 / 8 frames per second at 1 / 2 / 3 steps.
The frame rate is capped at the game's own 20 fps.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # the project folder: game/ and wm/

import numpy as np
import pygame
import torch

from game import Game, ScriptedPlayer, PALETTE, SCREEN_W, SCREEN_H, FPS
from play_game import keys_to_action
from wm.diffusion import sample_next
from wm.evaluate import lumi_colors
from wm.fast import FastStream
from wm.hub import load_play
from wm.train import amp_setup, autocast


# Safety net, the same as in the browser game: in the real game a fall or a lost last heart restarts the level, but the
# model sometimes forgets to and keeps showing the level without her. If she has been gone for 60 frames (3 s of game
# time, longer than any real death and restart), a new dream begins.
LOST_FRAMES, LOST_NOTE = 60, "Lumi got lost in the dream. A new one begins."


def lumi_there(frame, lumi):
    """frame: (144, 256) palette indices; lumi: 256 booleans, the colours only Lumi has. Every other pixel is counted."""
    return int(lumi[frame.ravel()[::2]].sum()) >= 8


def surface(frame_idx, scale):
    s = pygame.surfarray.make_surface(PALETTE[frame_idx].transpose(1, 0, 2))
    return pygame.transform.scale(s, (SCREEN_W * scale, SCREEN_H * scale))


class Dream:
    def __init__(self, model, vae, device, dtype, steps, exact):
        self.m, self.vae, self.dev, self.dtype, self.steps, self.T = model, vae, device, dtype, steps, model.cfg.T
        self.fast = None if exact else FastStream(model, vae, steps=steps)

    @torch.no_grad()
    def reset(self, seed):
        """Start from a few real frames of a fresh level (the model needs a little history)."""
        self.game = Game(seed)
        bot = ScriptedPlayer(np.random.default_rng(seed))
        frames, acts, prev = [], [], 0
        for _ in range(12):                                   # skip the fade-in
            prev = bot.act(self.game)
            self.game.step(prev)
        for _ in range(self.T - 1):
            frames.append(self.game.render())
            acts.append(0)
            self.game.step(0)
        if self.fast:
            self.fast.reset(self.fast.encode(np.stack(frames)), torch.tensor(acts, device=self.dev)[None])
            return frames[-1]
        x = torch.from_numpy(np.stack(frames)).to(self.dev)
        with autocast(self.dev, self.dtype):
            z = self.vae.encode_norm(x[None])[0].float()
        self.z, self.a = [z[i] for i in range(len(frames))], acts
        return frames[-1]

    @torch.no_grad()
    def step(self, action):
        if self.fast:
            return self.fast.frame(action)
        ctx = torch.stack(self.z[-(self.T - 1):])[None]
        ca = torch.tensor(self.a[-(self.T - 1):], device=self.dev)[None]
        with autocast(self.dev, self.dtype):
            act = torch.tensor([action], device=self.dev)
            znew = sample_next(self.m, ctx, ca, act, steps=self.steps)
            frame = self.vae.decode_norm(znew)[0]
        self.z.append(znew[0].float())
        self.a.append(action)
        self.z, self.a = self.z[-self.T:], self.a[-self.T:]
        return frame.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--vae")
    ap.add_argument("--repo", help="Hugging Face model repo, instead of --model and --vae")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--exact", action="store_true", help="recompute all past frames every frame (slower)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--frames", type=int, default=0, help="quit after N frames (testing)")
    args = ap.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        print("No CUDA GPU found: running on CPU will be very slow (install the CUDA build of PyTorch).")
    dtype, _ = amp_setup(device)
    vae, model = load_play(device, args.model, args.vae, args.repo)
    dream = Dream(model, vae, device, dtype, args.steps, args.exact)
    frame = dream.reset(args.seed)
    real = Game(args.seed) if args.compare else None
    if real is not None:
        real = dream.game

    pygame.init()
    panes = 2 if args.compare else 1
    win = pygame.display.set_mode((SCREEN_W * args.scale * panes, SCREEN_H * args.scale))
    pygame.display.set_caption("Meloryn world model")
    font = pygame.font.SysFont("consolas", 16)
    clock = pygame.time.Clock()
    seed, last = args.seed, time.time()
    fps_avg, n = 0.0, 0
    lumi = np.zeros(256, bool)
    lumi[lumi_colors()[0]] = True                             # colours only Lumi has
    gone, note_until = 0, 0.0
    while not args.frames or n < args.frames:
        n += 1
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                return
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_r:
                    seed += 1
                    frame = dream.reset(seed)
                    real = dream.game if args.compare else None
        a = keys_to_action(pygame.key.get_pressed())
        frame = dream.step(a)
        gone = 0 if lumi_there(frame, lumi) else gone + 1
        if gone >= LOST_FRAMES:
            gone, seed = 0, seed + 1
            print(LOST_NOTE, flush=True)
            frame = dream.reset(seed)
            real = dream.game if args.compare else None
            note_until = time.time() + 3
        x0 = 0
        if real is not None:
            real.step(a)
            win.blit(surface(real.render(), args.scale), (0, 0))
            x0 = SCREEN_W * args.scale
        win.blit(surface(frame, args.scale), (x0, 0))
        now = time.time()
        fps_avg = 0.9 * fps_avg + 0.1 / max(now - last, 1e-6)
        last = now
        txt = f"DREAM  {fps_avg:4.1f} fps  (R restart)"
        win.blit(font.render(txt, True, (255, 255, 255), (40, 28, 62)), (x0 + 6, 6))
        if now < note_until:
            t = font.render(LOST_NOTE, True, (255, 255, 255), (40, 28, 62))
            win.blit(t, (x0 + (SCREEN_W * args.scale - t.get_width()) // 2, SCREEN_H * args.scale - t.get_height() - 10))
        pygame.display.flip()
        clock.tick(FPS)


if __name__ == "__main__":
    main()
