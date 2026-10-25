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

from game import Game, ScriptedPlayer, SCREEN_H, SCREEN_W


class ClipStream(IterableDataset):
    def __init__(self, T: int, seed: int | None = None, n_envs: int = 16, max_skip: int = 40):
        self.T, self.seed, self.n_envs, self.max_skip = T, seed, n_envs, max_skip

    def __iter__(self):
        info = get_worker_info()
        wid = info.id if info else 0
        base = self.seed if self.seed is not None else (int(time.time() * 1000) ^ os.getpid())
        rng = np.random.default_rng([base & 0xFFFFFFFF, wid])
        envs = [Game(int(rng.integers(2 ** 31))) for _ in range(self.n_envs)]
        players = [ScriptedPlayer(np.random.default_rng(int(rng.integers(2 ** 31)))) for _ in range(self.n_envs)]
        prev = [0] * self.n_envs
        for i in range(self.n_envs):                     # desynchronise the envs
            for _ in range(int(rng.integers(0, 600))):
                prev[i] = players[i].act(envs[i])
                envs[i].step(prev[i])
        T = self.T
        while True:
            i = int(rng.integers(self.n_envs))
            g, p = envs[i], players[i]
            for _ in range(int(rng.integers(0, self.max_skip + 1))):
                prev[i] = p.act(g)
                g.step(prev[i])
            frames = np.empty((T, SCREEN_H, SCREEN_W), np.uint8)
            acts = np.empty(T, np.int64)
            for t in range(T):
                frames[t] = g.render()
                acts[t] = prev[i]
                prev[i] = p.act(g)
                g.step(prev[i])
            yield torch.from_numpy(frames), torch.from_numpy(acts)


def make_loader(T: int, batch: int, workers: int, seed: int | None = None) -> DataLoader:
    kw = dict(batch_size=batch, num_workers=workers, pin_memory=torch.cuda.is_available())
    if workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=4)
    return DataLoader(ClipStream(T, seed=seed), **kw)


def fixed_clips(n: int, T: int, seed: int = 12345):
    """Deterministic held-out clips for evaluation (same every run)."""
    it = iter(ClipStream(T, seed=seed, n_envs=n))
    fr, ac = zip(*[next(it) for _ in range(n)])
    return torch.stack(fr), torch.stack(ac)
