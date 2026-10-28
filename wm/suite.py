"""The complete test: every biome, every action, every monster and every event, each with its own score.

Every clip is fixed (same in every test) and real; the model gets T-1 real frames, then plays 8 frames by itself with the
real key presses (rolling cache, as in play). Scores are the share of pixels equal to the real game, where it matters:
  biome_<name>   whole picture, 8 frames ahead
  act_<name>     Lumi's surroundings (40 x 40) after holding that action for 8 frames, in all 8 biomes
  mon_<name>     the monster's own box, 4 frames ahead
  ev_<name>      Lumi's surroundings (72 x 72) 6 frames after the event; for hearts, motes and damage the HUD must be right too
"""
import copy
from collections import deque

import numpy as np
import torch

from game import ACTION_NAMES, Game, ScriptedPlayer
from game import engine as E
from wm.data import MixedPlayer, hero_box
from wm.diffusion import StreamSampler

BIOMES = ("meadow", "night", "forest", "stone", "desert", "snow", "space", "castle")
MONSTERS = ("mochi", "ghost", "bat", "frog", "jelly", "plant", "seed", "crab", "icicle", "boss")
EVENTS = ("mote", "heart_lost", "heart_up", "kill", "death", "pit", "spring", "crumble", "icicle_falls", "boss_hit", "boss_beaten", "level_won")
H = 8                                                          # frames dreamed per clip
HUD = {"mote": (slice(0, 14), slice(228, 256)), "heart_lost": (slice(0, 14), slice(0, 34)), "heart_up": (slice(0, 14), slice(0, 34)),
       "boss_hit": (slice(4, 12), slice(104, 152))}
_cache = {}


def _around(g, size):
    x, y, w, h = hero_box(g)
    cx, cy = x + w // 2, y + h // 2
    return slice(min(max(cy - size // 2, 0), 144 - size), min(max(cy - size // 2, 0), 144 - size) + size), \
        slice(min(max(cx - size // 2, 0), 256 - size), min(max(cx - size // 2, 0), 256 - size) + size)


def _state(g):
    b = g.boss()
    return dict(motes=g.motes_total, hp=g.hp, mode=g.mode, hearts=len(g.hearts), boss=b.hp if b else None, vy=g.vy, level=g.level_no,
                gone=sum(1 for k in g.crumbles if k[2] == E.CRUMBLE_T), shards=sum(e.kind == E.SHARD and e.vy > 0 for e in g.enemies),
                puffs=sum(p[2] == 0 for p in g.puffs), seeds=sum(e.kind == E.SEED for e in g.enemies), pit=g.pit_death)


def _events(a, b):
    if b["level"] != a["level"]:
        return []
    ev = []
    if b["motes"] > a["motes"]:
        ev.append("mote")
    if b["hp"] < a["hp"] and b["mode"] == "play":
        ev.append("heart_lost")
    if b["hearts"] < a["hearts"] and b["hp"] > a["hp"]:
        ev.append("heart_up")
    if b["mode"] == "dying" and a["mode"] == "play":
        ev.append("pit" if b["pit"] else "death")
    if b["vy"] <= -10.4 < a["vy"]:
        ev.append("spring")
    if b["gone"]:
        ev.append("crumble")
    elif b["puffs"] and b["seeds"] >= a["seeds"] and not b["shards"] < a["shards"]:
        ev.append("kill")
    if b["shards"] > a["shards"]:
        ev.append("icicle_falls")
    if a["boss"] is not None and b["boss"] is None:
        ev.append("boss_beaten")
    elif a["boss"] is not None and b["boss"] < a["boss"]:
        ev.append("boss_hit")
    if b["mode"] == "won" and a["mode"] == "play":
        ev.append("level_won")
    return ev


def collect(T, per=4, max_steps=40000):
    """list of (name, frames (T-1+H), actions, score frame 0..H-1, [boxes])"""
    if T in _cache:
        return _cache[T]
    L, clips, count = T - 1 + H, [], {}
    # ---- biomes and actions ----
    for b, bn in enumerate(BIOMES):
        for k in range(60):
            g, p, prev = Game(9100 + 10 * b + k, biome=b), ScriptedPlayer(np.random.default_rng(k)), 0
            for _ in range(40 if b != 7 else 130):
                prev = p.act(g)
                g.step(prev)
            f, a, ok = [], [], True
            for _ in range(T - 1):
                ok = ok and g.mode == "play" and g.biome == b
                f.append(g.render())
                a.append(prev)
                prev = p.act(g)
                g.step(prev)
            if ok and g.mode == "play" and g.biome == b and g.hurt_t == 0:
                break
        g2, q, fr, ac, pa = copy.deepcopy(g), copy.deepcopy(p), list(f), list(a), prev
        for _ in range(H):
            fr.append(g2.render())
            ac.append(pa)
            pa = q.act(g2)
            g2.step(pa)
        clips.append((f"biome_{bn}", np.stack(fr), ac, H - 1, [(slice(0, 144), slice(0, 256))]))
        for act in range(12):
            g2, fr, ac, pa = copy.deepcopy(g), list(f), list(a), prev
            box = None
            for k in range(H):
                fr.append(g2.render())
                ac.append(pa)
                box = _around(g2, 40)
                pa = act
                g2.step(act)
            clips.append((f"act_{ACTION_NAMES[act]}", np.stack(fr), ac, H - 1, [box]))
    # ---- monsters and events: watch games until everything has happened often enough ----
    want = {f"mon_{m}" for m in MONSTERS} | {f"ev_{e}" for e in EVENTS}
    for b in (7, 2, 3, 4, 5, 6, 0, 1, 7, 3):
        rng = np.random.default_rng(500 + b)
        g = Game(9500 + b, biome=b)
        p = ScriptedPlayer(rng) if b == 7 else MixedPlayer(rng)
        buf, pending, prev, old = deque(maxlen=L + 4), [], 0, _state(g)
        for n in range(max_steps // 10):
            buf.append((g.render(), prev))
            for item in list(pending):
                item["left"] -= 1
                if item.get("mon") is not None and item["left"] == H - 4:          # the monster's box 4 frames ahead
                    e = item["mon"]
                    x, y = int(e.x) - int(g.cam), int(e.y)
                    item["box"] = None if e.dead or e not in g.enemies or x < 0 or y < 0 or x + e.w > 256 or y + e.h > 144 else (slice(y, y + e.h), slice(x, x + e.w))
                    if item["box"] is None:
                        pending.remove(item)
                        count[item["name"]] -= 1
                        continue
                if item["left"] == 0:
                    pending.remove(item)
                    if len(buf) >= L:
                        fr = list(buf)[-L:]
                        boxes = [item["box"]] if "mon" in item else [_around(g, 72)] + ([HUD[item["name"][3:]]] if item["name"][3:] in HUD else [])
                        clips.append((item["name"], np.stack([x for x, _ in fr]), [a for _, a in fr], 3 if "mon" in item else H - 1, boxes))
                    else:
                        count[item["name"]] -= 1
            prev = p.act(g)
            g.step(prev)
            new = _state(g)
            for e in _events(old, new):
                nm = f"ev_{e}"
                if count.get(nm, 0) < per and len(buf) >= T:
                    count[nm] = count.get(nm, 0) + 1
                    pending.append(dict(name=nm, left=H - 1))                       # the event shows in the 2nd dreamed frame
            if g.mode == "play" and n % 5 == 0 and len(buf) >= T:
                for e in g.enemies:
                    nm = f"mon_{MONSTERS[e.kind]}"
                    if e.active and count.get(nm, 0) < per and 20 < e.x - g.cam < 200 and 0 <= e.y < 120:
                        count[nm] = count.get(nm, 0) + 1
                        pending.append(dict(name=nm, left=H, mon=e))
            old = new
            if g.biome != b and b != 7 and n > 600:                                 # stay in the biome we came for
                g = Game(9500 + b + n, biome=b)
                buf.clear()
                for item in pending:
                    count[item["name"]] -= 1
                pending, old = [], _state(g)
            if all(count.get(w, 0) >= per for w in want) and not pending:
                break
    _cache[T] = clips
    return clips


@torch.no_grad()
def suite(model, vae, device, dtype, steps=4, chunk=24):
    """All scores, plus (frames, dreamed) of the 8 biome clips 8 frames ahead for the picture."""
    from wm.train import autocast
    T, clips = model.cfg.T, collect(model.cfg.T)
    scores, skill, first, show = {}, {}, [], {}
    for i in range(0, len(clips), chunk):
        part = clips[i:i + chunk]
        fr = torch.from_numpy(np.stack([c[1] for c in part])).to(device)
        ac = torch.tensor([c[2] for c in part], device=device)
        with autocast(device, dtype):
            s = StreamSampler(model, steps=steps)
            s.reset(vae.encode_norm(fr[:, :T - 1]).float(), ac[:, :T - 1])
            out = torch.stack([vae.decode_norm(s.next(ac[:, T - 1 + k])) for k in range(H)], 1).cpu().numpy()
        for j, (name, frames, _, at, boxes) in enumerate(part):
            real, gen = frames[T - 1 + at], out[j, at]
            sc = [(float((real[b] == gen[b]).mean()), float((real[b] == frames[T - 2][b]).mean())) for b in boxes]      # (model, repeating the last frame)
            scores.setdefault(name, []).append(min(a for a, _ in sc))
            skill.setdefault(name.split("_")[0], []).append(min((a - c) / max(1 - c, 0.02) for a, c in sc))
            if name.startswith("biome_"):
                show[name] = (real, gen)
                first.append(float((frames[T - 1] == out[j, 0]).mean()))
    res = {k: round(float(np.mean(v)), 4) for k, v in scores.items()}
    for g in ("biome", "act", "mon", "ev"):
        v = {k: x for k, x in res.items() if k.startswith(g + "_")}
        res[f"all_{g}"] = round(float(np.mean(list(v.values()))), 4)
    res["next_frame"] = round(float(np.mean(first)), 4)
    res.update({f"skill_{g}": round(float(np.mean(np.clip(v, -1, 1))), 4) for g, v in skill.items()})      # 0 = no better than repeating the last frame, 1 = perfect
    return res, np.stack([show[f"biome_{b}"][0] for b in BIOMES]), np.stack([show[f"biome_{b}"][1] for b in BIOMES])
