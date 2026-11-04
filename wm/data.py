"""Infinite stream of gameplay clips, generated on the fly by CPU workers.

Each item is (frames uint8 (T,144,256) palette indices, actions int64 (T,)), where
actions[t] is the action that *produced* frame t from frame t-1.
No dataset is stored anywhere: every clip is fresh, so the model can't overfit.
"""
import os
import time

import numpy as np
import torch
from torch.utils.data import IterableDataset, DataLoader, get_worker_info

from game import Game, ScriptedPlayer, SCREEN_H, SCREEN_W, encode_action
from game.engine import DIE_FRAMES, FADE_FRAMES
from game import heroine as HERO
from game.engine import SPR_DX, SPR_DY


def hero_box(g):
    """Lumi's sprite on screen: x, y, w, h."""
    return int(g.px) - SPR_DX - int(g.cam), int(g.py) - SPR_DY, HERO.W, HERO.H


def focus_mask(g):
    """(36, 64) latent cells holding Lumi, her slash, monsters or motes. They are well under 5% of the picture,
    so a plain average over the frame barely notices when they are wrong. Only used to weight the loss."""
    m = np.zeros((SCREEN_H // 4, SCREEN_W // 4), np.uint8)
    cam, (x, y, w, h) = int(g.cam), hero_box(g)
    boxes = [(x, y, w, h)]
    if g.attack_t:
        boxes.append((x + w - 2, y, w, h) if g.facing > 0 else (x - w + 2, y, w, h))
    boxes += [(e.x - cam, e.y, e.w, e.h) for e in g.enemies if e.active]
    boxes += [(mx - cam, my, 8, 8) for mx, my in g.motes]
    boxes += [(x - cam, y, 9, 8) for x, y in g.hearts]
    boxes += [(c * 16 - cam, r * 16, 16, 8) for r, c, t in g.crumbles if t]
    boxes += [(4, 4, 32, 8), (240, 5, 12, 5)] + ([(110, 6, 36, 4)] if g.boss() else [])      # hearts, score, the queen's life: 0 and 8 differ in one pixel
    for x, y, w, h in boxes:
        if x < SCREEN_W and x + w > 0 and y < SCREEN_H and y + h > 0:
            m[max(int(y) // 4, 0):int(y + h - 1) // 4 + 1, max(int(x) // 4, 0):int(x + w - 1) // 4 + 1] = 1
    return m


def hero_frames(n=24, seed=5000):
    """Fixed frames in play plus Lumi's box, to score how well she herself is drawn."""
    frames, boxes, s = [], [], 0
    while len(frames) < n:
        g, p = Game(seed + s), ScriptedPlayer(np.random.default_rng(s))
        for _ in range(60 + 17 * (s % 20)):
            g.step(p.act(g))
        s += 1
        if g.mode == "play" and hero_box(g)[1] > 0:
            frames.append(g.render())
            boxes.append(hero_box(g))
    return torch.from_numpy(np.stack(frames)), boxes


def biome_clips(T, seed=9100):
    """One fixed test clip per biome: (8, T, 144, 256) frames, (8, T) actions, all in normal play."""
    fr, ac = [], []
    for b in range(8):
        for k in range(50):
            g, p, prev = Game(seed + 10 * b + k, biome=b), ScriptedPlayer(np.random.default_rng(seed + k)), 0
            for _ in range(40 if b != 7 else 130):
                prev = p.act(g)
                g.step(prev)
            f, a, ok = [], [], True
            for _ in range(T):
                ok = ok and g.mode == "play" and g.biome == b
                f.append(g.render())
                a.append(prev)
                prev = p.act(g)
                g.step(prev)
            if ok:
                break
        fr.append(np.stack(f))
        ac.append(a)
    return torch.from_numpy(np.stack(fr)), torch.tensor(ac)


class MixedPlayer(ScriptedPlayer):
    """Half scripted (reaches all parts of the levels), half like a person: goes left as readily as right, stops, turns
    around, taps and holds jump, slashes. The scripted player alone presses left only 5% of the time."""

    def __init__(self, rng):
        super().__init__(rng)
        self.human, self.left_in_turn, self.dir, self.dir_t, self.jump_t = False, 0, 0, 0, 0

    def act(self, g):
        rng = self.rng
        if self.left_in_turn <= 0:
            self.human = not self.human
            self.left_in_turn = int(rng.integers(120, 400) if self.human else rng.integers(80, 300))
        self.left_in_turn -= 1
        if not self.human:
            return super().act(g)
        if self.dir_t <= 0:
            self.dir = int(rng.choice([-1, 1, 0], p=[0.39, 0.39, 0.22]))
            self.dir_t = int(rng.integers(2, 9) if rng.random() < 0.3 else rng.integers(8, 45))        # taps and long holds
        self.dir_t -= 1
        if self.jump_t > 0:
            self.jump_t -= 1
        elif g.mode == "play" and g.on_ground:
            want = 0.5 if self.dir > 0 and self._should_jump(g) else 0.06
            if rng.random() < want:
                self.jump_t = int(rng.integers(1, 15))
        return encode_action(self.dir, self.jump_t > 0, rng.random() < (0.35 if self._enemy_ahead(g, 40) else 0.09))


class ClipStream(IterableDataset):
    """With mask=True each item also carries focus_mask for every frame: (frames, actions, mask)."""

    def __init__(self, T: int, seed: int | None = None, n_envs: int = 16, max_skip: int = 40, mask: bool = False):
        self.T, self.seed, self.n_envs, self.max_skip, self.mask = T, seed, n_envs, max_skip, mask

    def __iter__(self):
        info = get_worker_info()
        wid = info.id if info else 0
        base = self.seed if self.seed is not None else (int(time.time() * 1000) ^ os.getpid())
        rng = np.random.default_rng([base & 0xFFFFFFFF, wid])
        envs = [Game(int(rng.integers(2 ** 31))) for _ in range(self.n_envs)]
        Player = MixedPlayer if self.seed is None else ScriptedPlayer         # fixed test clips stay exactly as they were
        players = [Player(np.random.default_rng(int(rng.integers(2 ** 31)))) for _ in range(self.n_envs)]
        prev = [0] * self.n_envs
        for i in range(self.n_envs):                     # desynchronise the envs
            for _ in range(int(rng.integers(0, 600))):
                prev[i] = players[i].act(envs[i])
                envs[i].step(prev[i])
        T, hold = self.T, [0] * self.n_envs

        def step(i, a):
            g = envs[i]
            g.step(a)
            if self.seed is None and g.mode == "dying" and g.pit_death:
                # Lumi is out of the picture for 14 frames, then the level restarts. Now and then it takes longer here: otherwise
                # a model that misses that one moment has never seen what comes next, and shows an empty level for ever
                if g.mode_t == DIE_FRAMES:
                    hold[i] = min(int(rng.geometric(1 / 12)), 48) if rng.random() < 0.35 else 0
                elif g.mode_t == FADE_FRAMES and hold[i] > 0:
                    hold[i] -= 1
                    g.mode_t += 1

        while True:
            i = int(rng.integers(self.n_envs))
            if self.seed is None and rng.random() < 0.005:   # start games over now and then: their counters would end stuck at 999
                boss = rng.random() < 0.15                       # the boss fight is the rarest thing: show it more
                envs[i] = Game(int(rng.integers(2 ** 31)), biome=7 if boss else None)
                ahead = ScriptedPlayer(np.random.default_rng(int(rng.integers(2 ** 31))))
                for _ in range(int(rng.integers(0, 350 if boss else 2000))):  # start anywhere in a level, not always at its beginning
                    envs[i].step(ahead.act(envs[i]))
                players[i] = Player(np.random.default_rng(int(rng.integers(2 ** 31))))
                prev[i] = 0
            g, p = envs[i], players[i]
            for _ in range(int(rng.integers(0, self.max_skip + 1))):
                prev[i] = p.act(g)
                step(i, prev[i])
            frames = np.empty((T, SCREEN_H, SCREEN_W), np.uint8)
            acts = np.empty(T, np.int64)
            masks, hurt = [], False
            for t in range(T):
                frames[t] = g.render()
                acts[t] = prev[i]
                if self.mask:
                    masks.append(focus_mask(g))
                prev[i] = p.act(g)
                hp, mode = g.hp, g.mode
                step(i, prev[i])
                hurt = hurt or g.hp < hp or (g.mode == "dying" and mode != "dying")
            # Lumi getting hurt is in only 5% of clips (a monster slashed: 9%), and the model began to let monsters vanish when
            # she touches them. So most clips without it are left out: about 12% of the clips used now show it
            if self.seed is None and not hurt and rng.random() < 0.6:
                continue
            out = torch.from_numpy(frames), torch.from_numpy(acts)
            yield (*out, torch.from_numpy(np.stack(masks))) if self.mask else out


def make_loader(T: int, batch: int, workers: int, seed: int | None = None, mask: bool = False) -> DataLoader:
    kw = dict(batch_size=batch, num_workers=workers, pin_memory=torch.cuda.is_available())
    if workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=4)
    return DataLoader(ClipStream(T, seed=seed, mask=mask), **kw)


def fixed_clips(n: int, T: int, seed: int = 12345):
    """Deterministic held-out clips for evaluation (same every run)."""
    it = iter(ClipStream(T, seed=seed, n_envs=n))
    fr, ac = zip(*[next(it) for _ in range(n)])
    return torch.stack(fr), torch.stack(ac)
