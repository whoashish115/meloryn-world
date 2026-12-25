"""Title-screen art for the dreamed game, taken straight from the real game, plus its two bundled fonts.

Already built into play/dream/media. Run `python play/dream_media.py` again only if the game art changes
(the fonts come from npm: `npm install` in play/dream/ first).
"""
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # the project folder: game/

import numpy as np
from PIL import Image

from game import assets as A

HERE = os.path.dirname(os.path.abspath(__file__))


def media(out):
    art, fonts = os.path.join(out, "art"), os.path.join(out, "fonts")
    os.makedirs(art, exist_ok=True)                    # only overwrite what this makes: the girls and the head are hand-drawn
    shutil.rmtree(fonts, ignore_errors=True)
    os.makedirs(fonts)

    def save(idx, name):
        px = np.zeros((*idx.shape, 4), np.uint8)
        m = idx != A.TP
        px[m, :3], px[m, 3] = A.PALETTE[idx[m]], 255
        Image.fromarray(px, "RGBA").save(os.path.join(art, name + ".png"))

    def strip(frames, w, h):
        row = []
        for s in frames:
            c = np.full((h, w), A.TP, np.uint8)
            np.copyto(c[h - s.shape[0]:, 2:2 + s.shape[1]], s, where=s != A.TP)
            row.append(c)
        return np.concatenate(row, 1)

    for i in (0, 1):
        t = A.theme_art(i)
        for layer, name in zip(t.make_layers(np.random.default_rng(5)), ("sky", "mid", "near")):
            save(layer, f"{name}-{t.name}")
        save(np.concatenate([np.concatenate([t.tiles[A.GTOP]] * 4, 1), np.concatenate([t.tiles[A.GROUND]] * 4, 1)]), f"ground-{t.name}")
    t = A.theme_art(0)
    save(strip([t.hero[f"run{k}"][0] for k in range(4)], 28, 18), "lumi-run")
    save(strip(t.thornling, 20, 16), "mochi")
    save(strip(t.wisp, 20, 16), "ghost")
    save(strip(t.bat, 20, 16), "bat")
    save(np.concatenate(t.mote, 1), "mote")
    save(t.tiles[A.BLOCK], "block")
    save(t.tiles[A.FLOWER], "flower")
    save(np.concatenate([t.tiles[A.PILLAR_TOP], t.tiles[A.PILLAR]]), "mushroom")
    nm = os.path.join(HERE, "dream", "node_modules", "@fontsource-variable")
    for pkg, name in (("pixelify-sans", "pixelify"), ("nunito", "nunito")):        # SIL Open Font License
        shutil.copy(os.path.join(nm, pkg, "files", f"{pkg}-latin-wght-normal.woff2"), os.path.join(fonts, name + ".woff2"))
        shutil.copy(os.path.join(nm, pkg, "LICENSE"), os.path.join(fonts, name + "-LICENSE.txt"))


if __name__ == "__main__":
    media(os.path.join(HERE, "dream", "media"))
