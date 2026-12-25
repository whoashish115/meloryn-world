"""Regenerate every image the website uses from the real game (run after any art change).

    python play/site_media.py            # writes to ..\\meloryn-site\\public\\media
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # the project folder: game/

import numpy as np
from PIL import Image

from game import Game, ScriptedPlayer, PALETTE, to_rgb
from game import assets as A
from game import heroine as HERO

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "meloryn-site", "public", "media")
TP = A.TP


def up(idx, scale):
    return Image.fromarray(to_rgb(idx)).resize((idx.shape[1] * scale, idx.shape[0] * scale), Image.NEAREST)


def put(canvas, spr, x, y):
    v = canvas[y:y + spr.shape[0], x:x + spr.shape[1]]
    s = spr[:v.shape[0], :v.shape[1]]
    np.copyto(v, s, where=s != TP)


def rgba(idx):
    a = np.zeros((*idx.shape, 4), np.uint8)
    m = idx != TP
    a[m, :3], a[m, 3] = PALETTE[idx[m]], 255
    return Image.fromarray(a, "RGBA")


def gif(frames, path, scale, ms):
    ims = [up(f, scale) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=ms, loop=0, optimize=True)


def seed_of(theme):
    return next(s for s in range(500) if Game(s).art.name == theme)


def play(seed, n, bot_seed):
    g, p = Game(seed), ScriptedPlayer(np.random.default_rng(bot_seed))
    out = []
    for _ in range(n):
        g.step(p.act(g))
        out.append(g.render())
    return out


def strip(frames, name, cw, ch):
    tiles = []
    for spr, extra in frames:
        c = np.full((ch, cw), TP, np.uint8)
        put(c, spr, 2, ch - spr.shape[0])
        if extra is not None:
            put(c, extra, 2 + spr.shape[1] - 2, ch - spr.shape[0])
        tiles.append(c)
    rgba(np.concatenate(tiles, axis=1)).save(f"{OUT}/{name}.png")


WORLDS = ("day", "night", "forest", "stone", "desert", "snow", "space", "castle")


def worlds():
    """One moment from each of the eight worlds, four per row."""
    shots = [play(seed_of(w), 150, seed_of(w) + 1)[-1] for w in WORLDS]
    return np.concatenate([np.concatenate(shots[r * 4:r * 4 + 4], 1) for r in range(2)], 0)


def main():
    os.makedirs(OUT, exist_ok=True)
    art = A.theme_art(0)
    sky = art.role["sky2"]
    hero = {k: v[0] for k, v in art.hero.items()}

    for theme in ("day", "night"):
        fr = play(seed_of(theme), 420, seed_of(theme) + 3)
        gif(fr[260:], f"{OUT}/gameplay-{theme}.gif", 2, 50)
        Image.fromarray(to_rgb(fr[330])).save(f"{OUT}/frame-{theme}.png")          # exactly 256x144

    clip = play(seed_of("day"), 332, 11)[300:332:2]
    Image.fromarray(to_rgb(np.concatenate(clip, axis=1))).save(f"{OUT}/clip-strip.png")
    noise = (np.random.default_rng(0).random((144, 256, 1)) * 255).astype(np.uint8).repeat(3, 2)
    Image.fromarray(noise).save(f"{OUT}/noise.png")

    sl = art.slash[0]
    strip([(hero["idle0"], None)] * 6 + [(hero["idle1"], None), (hero["idle0"], None)], "lumi-idle", 28, 18)
    strip([(hero[f"run{i}"], None) for i in range(4)], "lumi-run", 28, 18)
    strip([(hero["jump"], None)] * 3 + [(hero["fall"], None)] * 3, "lumi-jump", 28, 18)
    strip([(hero["idle0"], None), (hero["attack"], sl), (hero["attack"], sl), (hero["attack"], None)], "lumi-attack", 28, 18)
    strip([(hero["hurt"], None), (hero["hurt"], None), (hero["idle0"], None), (hero["idle0"], None)], "lumi-hurt", 28, 18)
    strip([(f, None) for f in art.thornling], "mon-mochi", 20, 16)
    strip([(f, None) for f in art.wisp], "mon-ghost", 20, 16)
    strip([(f, None) for f in art.bat], "mon-bat", 20, 16)
    strip([(f, None) for f in art.mote], "mote", 12, 10)

    cyc = []
    for k in ["run0", "run1", "run2", "run3"] * 2 + ["idle0"] * 6 + ["idle1"] * 2 + ["idle0"] * 4:
        c = np.full((20, 16), sky, np.uint8)
        put(c, hero[k], 2, 2)
        cyc.append(c)
    gif(cyc, f"{OUT}/lumi.gif", 8, 110)
    ic = np.full((16, 16), TP, np.uint8)
    put(ic, hero["idle0"], 2, 0)
    rgba(ic).resize((64, 64), Image.NEAREST).save(f"{OUT}/icon.png")

    order = ["idle0", "idle1", "run0", "run1", "run2", "run3", "jump", "fall", "hurt", "attack"]
    sheet = np.full((HERO.H + 6, (HERO.W + 4) * len(order) + 16), sky, np.uint8)
    for j, k in enumerate(order):
        put(sheet, hero[k], 2 + j * (HERO.W + 4), 3)
    put(sheet, sl, 2 + (len(order) - 1) * (HERO.W + 4) + 10, 3)
    tiles = [art.tiles[i] for i in (A.GTOP_L, A.GTOP, A.GTOP_R, A.BLOCK, A.PILLAR_TOP, A.PILLAR, A.LEDGE, A.SPIKES,
                                    A.FLOWER, A.GRASS)] + [art.thornling[0], art.wisp[0], art.bat[0]]
    kit = np.full((20, len(tiles) * 18 + 2), sky, np.uint8)
    for i, t in enumerate(tiles):
        put(kit, t, 2 + i * 18, 2)
    for name, idx, sc in (("lumi_final", sheet, 8), ("kit", kit, 6), ("world_themes", worlds(), 2)):
        up(idx, sc).save(f"{OUT}/{name}.png")
    print("media written to", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
