"""Original art for Meloryn at 256x144: a soft fantasy anime world in white, indigo and pink,
in a day and a night version. Everything is rounded: fluffy ground tops, bubble blocks,
mushroom pillars, cloud platforms, crystal shards, star flowers, and cute round monsters.

Every frame the game renders is a (144, 256) uint8 array of palette indices. The world model's
decoder predicts a palette index per pixel, so the pixel art stays crisp.
"""
import numpy as np

from . import heroine as HERO

TP = TRANSPARENT = 255
SCREEN_W, SCREEN_H, TILE = 256, 144, 16

# ---- colors -----------------------------------------------------------------------------
SHARED = {
    "K": (40, 28, 62), "W": (255, 255, 255),
    "C": (255, 236, 228), "c": (238, 200, 204), "E": (255, 160, 182),
    "V": (214, 200, 255), "M": (170, 150, 240),                       # slash light
    "m": (255, 170, 210), "u": (255, 216, 236), "v": (226, 120, 176), # mochi slime
    "g": (250, 248, 255), "q": (214, 208, 246),                       # puff ghost
    "p": (88, 72, 168), "P": (132, 114, 214), "k": (255, 176, 216),   # round bat
    "L": (255, 244, 252), "l": (246, 170, 222),                       # light motes
    "G": (120, 106, 150),                                             # empty heart
    "1": (132, 212, 140), "2": (64, 136, 108),                        # frog, plants
    "3": (255, 200, 112), "4": (212, 126, 66),                        # crab, seeds, crown
}
SHARED.update(HERO.COLORS)
assert len(SHARED) == len(set(SHARED))

ROLES = ("sky0 sky1 sky2 sky3 cloud cloud2 isle isle2 hill0 hill1 top0 top1 dt0 dt1 dt2 "
         "bk0 bk1 bk2 st0 st1 cap0 cap1 cl0 cl1 cr0 cr1 fl0").split()

THEMES = [
    dict(name="day", kind="meadow",
         sky0=(86, 84, 196), sky1=(132, 128, 226), sky2=(190, 176, 242), sky3=(250, 214, 236),
         cloud=(255, 255, 255), cloud2=(232, 222, 250), moon=(255, 255, 255), star=(255, 255, 255),
         isle=(176, 164, 236), isle2=(150, 136, 220), hill0=(150, 140, 226), hill1=(112, 100, 200),
         top0=(255, 255, 255), top1=(226, 218, 250), dt0=(120, 108, 210), dt1=(92, 80, 180), dt2=(70, 58, 150),
         bk0=(255, 216, 238), bk1=(250, 172, 216), bk2=(214, 122, 182), st0=(255, 255, 255), st1=(220, 214, 246),
         cap0=(255, 140, 200), cap1=(210, 90, 160), cl0=(255, 255, 255), cl1=(220, 214, 248),
         cr0=(255, 196, 234), cr1=(176, 124, 224), fl0=(255, 160, 210), fl1=(255, 255, 255),
         pt0=(255, 204, 238), pt1=(176, 158, 250)),
    dict(name="night", kind="night",
         sky0=(20, 18, 64), sky1=(38, 34, 104), sky2=(70, 56, 146), sky3=(142, 92, 172),
         cloud=(96, 88, 170), cloud2=(74, 66, 146), moon=(255, 250, 255), star=(255, 240, 250),
         isle=(58, 52, 124), isle2=(46, 40, 104), hill0=(52, 46, 120), hill1=(38, 34, 96),
         top0=(226, 220, 252), top1=(176, 166, 230), dt0=(66, 58, 140), dt1=(50, 44, 116), dt2=(36, 30, 90),
         bk0=(232, 180, 232), bk1=(198, 128, 202), bk2=(150, 86, 166), st0=(230, 226, 250), st1=(180, 172, 226),
         cap0=(232, 112, 190), cap1=(170, 70, 146), cl0=(220, 214, 250), cl1=(170, 160, 226),
         cr0=(240, 164, 230), cr1=(140, 96, 200), fl0=(240, 150, 210), fl1=(240, 236, 255),
         pt0=(255, 182, 236), pt1=(150, 130, 240)),
    dict(name="forest", kind="forest",
         sky0=(64, 148, 172), sky1=(116, 196, 190), sky2=(182, 226, 196), sky3=(240, 248, 208),
         cloud=(250, 255, 240), cloud2=(214, 240, 214), isle=(108, 178, 138), isle2=(82, 146, 118), hill0=(88, 160, 116), hill1=(50, 114, 88),
         top0=(170, 228, 108), top1=(110, 186, 82), dt0=(148, 106, 84), dt1=(114, 78, 66), dt2=(82, 54, 52),
         bk0=(216, 170, 116), bk1=(178, 126, 84), bk2=(130, 86, 64), st0=(226, 202, 160), st1=(188, 156, 118),
         cap0=(238, 92, 92), cap1=(180, 56, 76), cl0=(214, 244, 170), cl1=(150, 204, 116), cr0=(250, 170, 110), cr1=(190, 90, 70), fl0=(255, 214, 90)),
    dict(name="stone", kind="stone",
         sky0=(36, 40, 54), sky1=(54, 60, 78), sky2=(78, 86, 106), sky3=(120, 126, 142),
         cloud=(104, 110, 128), cloud2=(84, 90, 108), isle=(94, 100, 118), isle2=(68, 74, 92), hill0=(64, 70, 88), hill1=(46, 50, 66),
         top0=(180, 186, 198), top1=(138, 146, 162), dt0=(112, 118, 134), dt1=(88, 94, 110), dt2=(62, 66, 82),
         bk0=(198, 192, 180), bk1=(150, 146, 138), bk2=(106, 102, 98), st0=(208, 208, 206), st1=(160, 160, 164),
         cap0=(116, 204, 208), cap1=(66, 140, 158), cl0=(170, 176, 190), cl1=(122, 128, 146), cr0=(152, 232, 240), cr1=(78, 150, 190), fl0=(140, 238, 220)),
    dict(name="desert", kind="desert",
         sky0=(84, 164, 222), sky1=(144, 206, 234), sky2=(248, 224, 172), sky3=(255, 196, 128),
         cloud=(255, 246, 224), cloud2=(250, 222, 182), isle=(226, 162, 104), isle2=(194, 126, 84), hill0=(238, 184, 112), hill1=(210, 144, 84),
         top0=(255, 226, 152), top1=(240, 196, 116), dt0=(224, 168, 98), dt1=(198, 138, 80), dt2=(160, 104, 66),
         bk0=(246, 208, 142), bk1=(214, 162, 100), bk2=(168, 114, 74), st0=(110, 182, 96), st1=(74, 140, 84),
         cap0=(250, 120, 150), cap1=(200, 80, 120), cl0=(250, 216, 160), cl1=(214, 166, 112), cr0=(232, 234, 190), cr1=(150, 150, 100), fl0=(255, 110, 120)),
    dict(name="snow", kind="snow",
         sky0=(118, 176, 232), sky1=(166, 208, 244), sky2=(206, 230, 250), sky3=(240, 246, 255),
         cloud=(255, 255, 255), cloud2=(226, 238, 250), isle=(188, 214, 242), isle2=(148, 182, 222), hill0=(172, 206, 238), hill1=(100, 146, 192),
         top0=(255, 255, 255), top1=(212, 232, 250), dt0=(150, 190, 228), dt1=(114, 158, 206), dt2=(82, 124, 176),
         bk0=(208, 246, 255), bk1=(140, 206, 240), bk2=(90, 154, 210), st0=(232, 246, 255), st1=(180, 214, 240),
         cap0=(255, 255, 255), cap1=(196, 222, 244), cl0=(240, 250, 255), cl1=(190, 220, 242), cr0=(180, 240, 255), cr1=(88, 168, 230), fl0=(255, 88, 110)),
    dict(name="space", kind="space",
         sky0=(8, 8, 24), sky1=(18, 14, 46), sky2=(40, 22, 78), sky3=(86, 36, 112),
         cloud=(250, 190, 120), cloud2=(206, 120, 96), isle=(128, 122, 150), isle2=(84, 78, 108), hill0=(60, 56, 88), hill1=(38, 36, 62),
         top0=(120, 242, 232), top1=(58, 170, 180), dt0=(98, 102, 132), dt1=(72, 74, 102), dt2=(48, 50, 76),
         bk0=(232, 238, 250), bk1=(160, 170, 200), bk2=(102, 110, 150), st0=(212, 218, 238), st1=(150, 156, 186),
         cap0=(255, 120, 90), cap1=(200, 70, 70), cl0=(110, 232, 255), cl1=(58, 140, 220), cr0=(255, 242, 120), cr1=(240, 140, 60), fl0=(120, 255, 200)),
    dict(name="castle", kind="castle",
         sky0=(28, 6, 44), sky1=(60, 14, 80), sky2=(108, 28, 118), sky3=(178, 56, 146),
         cloud=(255, 150, 200), cloud2=(220, 96, 170), isle=(72, 24, 94), isle2=(52, 16, 72), hill0=(60, 18, 80), hill1=(36, 10, 54),
         top0=(208, 122, 242), top1=(150, 72, 196), dt0=(94, 46, 130), dt1=(70, 30, 102), dt2=(48, 18, 74),
         bk0=(182, 112, 222), bk1=(132, 72, 176), bk2=(86, 42, 126), st0=(172, 142, 202), st1=(120, 92, 156),
         cap0=(255, 80, 160), cap1=(190, 40, 120), cl0=(192, 132, 232), cl1=(130, 80, 180), cr0=(255, 152, 222), cr1=(200, 40, 130), fl0=(255, 200, 90)),
]

_colors = list(SHARED.values())
_shared_idx = {ch: i for i, ch in enumerate(SHARED)}
_theme_idx = []
for _th in THEMES:
    m = {}
    for role in ROLES:
        m[role] = len(_colors)
        _colors.append(_th[role])
    # always the same colors, so they need no entry per biome
    m.update(moon=_shared_idx["W"], star=_shared_idx["W"], fl1=_shared_idx["W"], pt0=_shared_idx["l"], pt1=_shared_idx["M"])
    _theme_idx.append(m)
PALETTE = np.array(_colors, dtype=np.uint8)
N_COLORS = len(PALETTE)
assert N_COLORS < TP

# ---- tiles -------------------------------------------------------------------------------
(EMPTY, GTOP, GTOP_L, GTOP_R, GROUND, BLOCK, PILLAR, PILLAR_TOP, LEDGE, SPIKES,
 FLOWER, GRASS, SPRING, CRUMBLE, LANTERN_T) = range(15)       # LANTERN_T unused (kept for ids)
N_TILES = 15

_Y, _X = np.mgrid[0:16, 0:16]


def _round_rect(h, w, rad, y0=0, x0=0):
    yy, xx = np.mgrid[0:16, 0:16]
    inside = (yy >= y0) & (yy < y0 + h) & (xx >= x0) & (xx < x0 + w)
    for cy, cx in ((y0 + rad - 0.5, x0 + rad - 0.5), (y0 + rad - 0.5, x0 + w - rad - 0.5),
                   (y0 + h - rad - 0.5, x0 + rad - 0.5), (y0 + h - rad - 0.5, x0 + w - rad - 0.5)):
        corner = ((yy < y0 + rad) if cy < y0 + h / 2 else (yy >= y0 + h - rad)) & \
                 ((xx < x0 + rad) if cx < x0 + w / 2 else (xx >= x0 + w - rad))
        inside &= ~(corner & ((yy - cy) ** 2 + (xx - cx) ** 2 > rad * rad))
    return inside


def _outline(mask):
    pad = np.pad(mask, 1)
    inner = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    return mask & ~inner


def _tiles(r, kind):
    K = _shared_idx["K"]
    W = _shared_idx["W"]
    t = np.full((N_TILES, 16, 16), TP, np.uint8)
    # indigo earth with round pebbles
    g = np.full((16, 16), r["dt1"], np.uint8)
    for (cy, cx) in ((4, 4), (11, 11), (13, 3), (7, 12)):
        g[(_Y - cy) ** 2 + (_X - cx) ** 2 <= 2] = r["dt0"]
    g[(_Y - 9) ** 2 + (_X - 6) ** 2 <= 1] = r["dt2"]
    brick, plank = kind in ("stone", "castle"), kind in ("stone", "castle", "space", "desert")
    if brick:
        g[:] = r["dt1"]
        g[_Y % 8 == 0] = r["dt2"]
        g[(_X + 4 * (_Y // 8)) % 8 == 0] = r["dt2"]
        g[(_Y % 8 == 1) & (g == r["dt1"])] = r["dt0"]
    elif kind == "desert":
        g[:] = r["dt1"]
        g[(_Y + np.round(1.6 * np.sin(_X * np.pi / 4)).astype(int)) % 6 == 0] = r["dt0"]
        g[(_Y == 10) & (_X % 9 == 3)] = r["dt2"]
    elif kind == "snow":
        g[:] = r["dt1"]
        g[(_X + _Y) % 16 < 3] = r["dt0"]
        g[((_Y - 11) ** 2 + (_X - 4) ** 2 <= 2) | ((_Y - 6) ** 2 + (_X - 12) ** 2 <= 1)] = r["dt2"]
    elif kind == "space":
        g[:] = r["dt1"]
        for (cy, cx, rad) in ((5, 5, 3), (11, 12, 2)):
            d2 = (_Y - cy) ** 2 + (_X - cx) ** 2
            g[d2 <= rad * rad] = r["dt2"]
            g[(d2 <= rad * rad) & (_Y > cy)] = r["dt0"]
    t[GROUND] = g
    # fluffy white top with scalloped edge
    top = g.copy()
    depth = 4 + np.round(1.5 * np.cos(np.arange(16) * np.pi / 4)).astype(int)
    for x in range(16):
        top[0:depth[x], x] = r["top0"]
        top[depth[x] - 1, x] = r["top1"]
    top[0, :] = r["top0"]
    if kind == "forest":                                            # blades of grass
        top = g.copy()
        for x, dep in enumerate((3, 6, 4, 7, 3, 5, 8, 4, 3, 6, 4, 7, 5, 3, 7, 4)):
            top[0:dep, x] = r["top0"]
            top[dep - 2:dep, x] = r["top1"]
    elif kind == "snow":                                            # thick snow with drips
        top = g.copy()
        for x, dep in enumerate((7, 8, 9, 8, 6, 5, 5, 6, 8, 11, 12, 10, 7, 5, 5, 6)):
            top[0:dep, x] = r["top0"]
            top[dep - 2:dep, x] = r["top1"]
    elif brick:                                                     # flat slabs
        top = g.copy()
        top[0:4], top[4] = r["top0"], r["top1"]
        top[1:5, 7], top[1:5, 15] = r["top1"], r["dt2"]
    elif kind == "desert":
        top = g.copy()
        for x in range(16):
            dep = 3 + int(round(1.2 * np.sin(x * np.pi / 8)))
            top[0:dep, x], top[dep, x] = r["top0"], r["top1"]
    elif kind == "space":                                           # glowing edge
        top = g.copy()
        top[0:2], top[2], top[3] = r["top0"], r["top1"], r["dt0"]
        top[4:7, 3::8] = r["top1"]
    t[GTOP] = top
    left = top.copy()
    corner = (_Y < 5) & (_X < 5) & ((_Y - 4.5) ** 2 + (_X - 4.5) ** 2 > 25)
    if not plank:
        left[corner] = TP
    edge = (_X == 0) & (_Y >= 5)
    left[edge] = r["dt2"]
    t[GTOP_L] = left
    t[GTOP_R] = left[:, ::-1]
    # pink bubble block: rounded corners, shine, outline
    m = _round_rect(16, 16, 5)
    b = np.full((16, 16), TP, np.uint8)
    b[m] = r["bk1"]
    b[m & ((_Y + _X) < 12)] = r["bk0"]
    b[m & ((_Y + _X) > 21)] = r["bk2"]
    b[_outline(m)] = K
    b[3, 4:7] = W
    b[4, 3] = W
    if kind not in ("meadow", "night"):
        b = np.full((16, 16), r["bk1"], np.uint8)
        b[1:3, 1:15], b[1:15, 1:3] = r["bk0"], r["bk0"]
        b[13:15, 1:15], b[1:15, 13:15] = r["bk2"], r["bk2"]
        if kind == "forest":                                        # wooden crate
            b[(np.abs(_Y - _X) <= 1) & (_Y > 2) & (_Y < 13)] = r["bk2"]
            b[(np.abs(_Y + _X - 15) <= 1) & (_Y > 2) & (_Y < 13)] = r["bk2"]
        elif brick:
            b[7:9, 2:14], b[2:8, 7], b[9:14, 4], b[9:14, 11] = r["bk2"], r["bk2"], r["bk2"], r["bk2"]
        elif kind == "desert":                                      # carved sun
            d2 = (_Y - 7.5) ** 2 + (_X - 7.5) ** 2
            b[d2 <= 14] = r["bk0"]
            b[(d2 > 14) & (d2 <= 22)] = r["bk2"]
        elif kind == "snow":                                        # ice
            b[(_X + _Y >= 9) & (_X + _Y <= 11) & (_Y < 9)] = W
            b[(_X + _Y == 14) & (_Y < 11)] = W
        else:                                                       # panel with rivets
            b[4:12, 4:12] = r["bk0"]
            b[7:9, 4:12] = r["top1"]
            for (y, x) in ((3, 3), (3, 12), (12, 3), (12, 12)):
                b[y, x] = K
        b[0], b[15], b[:, 0], b[:, 15] = K, K, K, K
    t[BLOCK] = b
    # mushroom pillar: white stem + pink cap with dots
    stem = np.full((16, 16), TP, np.uint8)
    stem[:, 4:12] = r["st0"]
    stem[:, 9:12] = r["st1"]
    stem[:, 3] = K
    stem[:, 12] = K
    t[PILLAR] = stem
    cap = stem.copy()
    dome = ((_Y - 9.5) ** 2 / 9.5 ** 2 + (_X - 7.5) ** 2 / 8.0 ** 2 <= 1) & (_Y <= 9)
    cap[dome] = r["cap0"]
    cap[dome & (_Y >= 7)] = r["cap1"]
    cap[_outline(dome)] = K
    for (cy, cx) in ((3, 5), (5, 10), (2, 9)):
        cap[(_Y - cy) ** 2 + (_X - cx) ** 2 <= 1.5] = W
    if kind == "desert":                                            # cactus with a flower
        cap = np.full((16, 16), TP, np.uint8)
        cap[5:, 4:12], cap[5:, 9:12], cap[5:, 3], cap[5:, 12], cap[4, 4:12] = r["st0"], r["st1"], K, K, K
        cap[7::3, 6] = W
        for (y, x) in ((0, 7), (0, 8), (1, 7), (1, 8), (2, 6), (2, 9), (3, 7), (3, 8), (2, 7), (2, 8)):
            cap[y, x] = r["cap0"]
        t[PILLAR][::4, 6] = W
    elif kind in ("stone", "castle", "snow", "space"):              # column
        cap = stem.copy()
        cap[0:7] = r["st0"]
        cap[4:7] = r["st1"]
        cap[1:3, 2:14] = r["cap0"]
        cap[0], cap[7], cap[0:8, 0], cap[0:8, 15] = K, K, K, K
        for x in (5, 8):
            t[PILLAR][:, x] = r["st1"]
            cap[8:, x] = r["st1"]
    t[PILLAR_TOP] = cap
    # fluffy cloud platform (one-way)
    cm_ = np.zeros((16, 16), bool)
    for cx in (3, 8, 12):
        cm_ |= (_Y - 5) ** 2 + (_X - cx) ** 2 <= 16
    cm_ |= (_Y >= 1) & (_Y <= 6)
    cm_ &= _Y <= 9
    l = np.full((16, 16), TP, np.uint8)
    l[cm_] = r["cl0"]
    l[cm_ & (_Y >= 7)] = r["cl1"]
    l[_outline(cm_)] = K
    l = np.concatenate([l[1:], l[:1]])                               # its top row is where Lumi stands: no gap
    if kind in ("stone", "castle", "space"):                         # flat plank
        l = np.full((16, 16), TP, np.uint8)
        l[1:7], l[5:7] = r["cl0"], r["cl1"]
        l[0], l[7] = K, K
        l[2, 2::5] = W
    t[LEDGE] = l
    cr = l.copy()                                                    # crumbling platform: cracked
    for (y, x) in ((2, 4), (3, 5), (4, 4), (5, 5), (2, 11), (3, 10), (4, 11), (5, 10), (3, 8)):
        if cr[y, x] != TP:
            cr[y, x] = K
    t[CRUMBLE] = cr
    sp = np.full((16, 16), TP, np.uint8)                             # bouncy spring
    dome2 = ((_Y - 10) ** 2 / 25.0 + (_X - 7.5) ** 2 / 49.0 <= 1) & (_Y <= 10)
    sp[dome2] = r["cap0"]
    sp[dome2 & (_Y >= 9)] = r["cap1"]
    sp[7, 4:7] = W
    for y in (12, 14):
        sp[y, 4:12] = _shared_idx["3"]
    for y in (11, 13, 15):
        sp[y, 5:11] = _shared_idx["4"]
    sp[_outline(dome2)] = K
    t[SPRING] = sp
    # crystal shards
    s = np.full((16, 16), TP, np.uint8)
    for x0, hgt in ((1, 7), (6, 10), (11, 7)):
        for k in range(hgt):
            y = 15 - k
            half = max(1, (hgt - k) * 2 // hgt + (1 if k < hgt - 2 else 0))
            xl, xr = x0 + 2 - half, x0 + 2 + half
            s[y, xl:x0 + 2] = r["cr0"]
            s[y, x0 + 2:xr] = r["cr1"]
        s[15 - hgt + 1, x0 + 1:x0 + 3] = W
    crys = s != TP
    s[_outline(crys)] = K
    t[SPIKES] = s
    # star flower and white fluff tufts
    f = np.full((16, 16), TP, np.uint8)
    f[11:16, 7] = r["dt0"]
    for (y, x) in ((6, 7), (8, 5), (8, 9), (10, 6), (10, 8), (7, 7), (9, 7)):
        f[y, x] = r["fl0"]
    f[8, 6:9] = r["fl0"]
    f[8, 7] = r["fl1"]
    if kind not in ("meadow", "night"):
        f = np.full((16, 16), TP, np.uint8)
        if kind == "forest":                                        # red toadstool
            f[12:16, 7:9] = r["st0"]
            m2 = ((_Y - 12) ** 2 / 16.0 + (_X - 7.5) ** 2 / 25.0 <= 1) & (_Y <= 12)
            f[m2] = r["cap0"]
            f[10, 6], f[11, 9] = W, W
            f[_outline(m2)] = K
        elif kind == "desert":                                      # small cactus
            f[7:16, 6:10], f[7:16, 8:10] = r["st0"], r["st1"]
            f[10:13, 3:5], f[12, 3:7], f[9:12, 11:13], f[11, 9:13] = r["st0"], r["st0"], r["st1"], r["st1"]
            f[6, 7:9] = r["fl0"]
        elif kind == "stone":                                       # glowing moss and pebbles
            f[14:16, 2:6], f[13:16, 9:14], f[13, 10:13] = r["dt0"], r["top1"], r["top0"]
            f[12, 11], f[13, 3], f[13, 5] = r["fl0"], r["fl0"], r["fl0"]
        elif kind == "snow":                                        # little pine
            for k in range(3):
                for y in range(4):
                    f[4 + k * 3 + y, 7 - y - k // 2:9 + y + k // 2] = r["hill1"]
                f[4 + k * 3, 6:10] = W
            f[15, 7:9] = r["dt2"]
        elif kind == "space":                                       # star crystal
            for y in range(10):
                w2 = 3 - abs(y - 4) // 2
                f[6 + y, 8 - w2:8 + w2] = r["fl0"]
                f[6 + y, 8:8 + w2] = r["cl0"]
            f[7, 7] = W
        else:                                                       # candle
            f[9:16, 6:10], f[9:16, 8:10] = r["st0"], r["st1"]
            f[5:9, 7:9], f[6:8, 6:10] = r["fl0"], r["fl0"]
            f[7, 7:9] = W
    t[FLOWER] = f
    tuft = np.full((16, 16), TP, np.uint8)
    for cx in (3, 7, 12):
        tuft[(_Y - 14) ** 2 + (_X - cx) ** 2 <= 4] = r["top0"]
    tuft[15, :] = r["top1"]
    if kind == "forest":
        tuft[:] = TP
        for x, top_ in ((1, 11), (3, 8), (5, 12), (7, 9), (9, 12), (11, 7), (13, 10), (15, 12)):
            tuft[top_:, x], tuft[top_ + 2:, x - 1] = r["top0"], r["top1"]
    elif kind in ("stone", "castle", "space"):
        tuft[:] = TP
        for (cx, rad) in ((4, 3), (11, 2)):
            tuft[((_Y - 16) ** 2 + (_X - cx) ** 2 <= rad * rad + 2) & (_Y >= 12)] = r["dt0"]
            tuft[((_Y - 16) ** 2 + (_X - cx) ** 2 <= rad * rad - 2) & (_Y >= 12)] = r["top1"]
    t[GRASS] = tuft
    return t


# ---- cute monsters ---------------------------------------------------------------------
MOCHI = [                                  # walking pink slime (16 x 14)
    ["................", "......KKKK......", "....KKuummKK....", "...KuummmmmmK...",
     "..KuummmmmmmmK..", "..KummmmmmmmmK..", ".KmmKKmmmmKKmmK.", ".KmmKWmmmmKWmmK.",
     ".KmEKKmmmmKKEmK.", ".KmmmmmKKmmmmmK.", ".KvmmmmmmmmmmvK.", "..KvvmmmmmmvvK..",
     "...KKKKKKKKKK...", "................"],
    ["................", "................", ".....KKKKKK.....", "...KKuummmmKK...",
     "..KuummmmmmmmK..", ".KummmmmmmmmmmK.", ".KmmKKmmmmKKmmK.", "KmmmKWmmmmKWmmmK",
     "KmmEKKmmmmKKEmmK", "KmmmmmmKKmmmmmmK", "KvmmmmmmmmmmmmvK", ".KvvmmmmmmmmvvK.",
     "..KKKKKKKKKKKK..", "................"],
]
GHOST = [                                  # floating puff ghost (16 x 16)
    ["................", ".....KKKKKK.....", "....KggggggK....", "...KggggggggK...",
     "..KggggggggggK..", "..KggKggggKggK..", "..KggKggggKggK..", "..KgEggggggEgK..",
     "..KggggKKggggK..", "..KggggggggggK..", "..KqggggggggqK..", "..KqqggggggqqK..",
     "..KqKqqKKqqKqK..", "..K.K..K..K.K...", "................", "................"],
    ["................", "................", ".....KKKKKK.....", "....KggggggK....",
     "...KggggggggK...", "..KggggggggggK..", "..KggKggggKggK..", "..KggKggggKggK..",
     "..KgEggggggEgK..", "..KggggKKggggK..", "..KqggggggggqK..", "..KqqggggggqqK..",
     "..KqqKqqqqKqqK..", "...K.KK..KK.K...", "................", "................"],
]
BATTO = [                                  # round bat (16 x 12)
    ["k..............k", "kk....KKKK....kk", "kkk..KPPPPK..kkk", ".kkkKPPPPPPKkkk.",
     "..kKPKKPPKKPKk..", "...KPKWPPKWPK...", "...KPPPPPPPPK...", "...KpEPPPPEpK...",
     "....KppPPppK....", ".....KKKKKK.....", "................", "................"],
    ["................", "......KKKK......", ".....KPPPPK.....", "....KPPPPPPK....",
     "...KPKKPPKKPK...", "..kKPKWPPKWPKk..", ".kkKPPPPPPPPKkk.", "kkkKpEPPPPEpKkkk",
     "kk..KppPPppK..kk", "k....KKKKKK....k", "................", "................"],
]
PUFF = [
    ["................", "................", "................", "................",
     "......LLLL......", ".....L....L.....", "....L..ll..L....", "....L.l..l.L....",
     "....L.l..l.L....", "....L..ll..L....", ".....L....L.....", "......LLLL......",
     "................", "................", "................", "................"],
    ["................", "................", ".....L.LL.L.....", "...L........L...",
     "..L...l..l...L..", "......l..l......", ".L.l........l.L.", "................",
     "................", ".L.l........l.L.", "......l..l......", "..L...l..l...L..",
     "...L........L...", ".....L.LL.L.....", "................", "................"],
    ["....L......L....", ".L............L.", "................", "L..l........l..L",
     "................", "................", "................", "................",
     "................", "................", "................", "................",
     "L..l........l..L", "................", ".L............L.", "....L......L...."],
]
MOTE = [
    ["........", "........", "...ll...", "..lLLl..", "..lLLl..", "...ll...", "........", "........"],
    ["........", "...ll...", "..lLLl..", ".lLWWLl.", ".lLWWLl.", "..lLLl..", "...ll...", "........"],
    ["...ll...", "..lLLl..", ".lLWWLl.", "lLWWWWLl", "lLWWWWLl", ".lLWWLl.", "..lLLl..", "...ll..."],
    ["........", "...ll...", "..lLLl..", ".lLWWLl.", ".lLWWLl.", "..lLLl..", "...ll...", "........"],
]
HEART = ["..KK.KK..", ".KRRKRWK.", "KRRRRRRWK", "KRRRRRRRK", ".KRRRRRK.", "..KRRRK..", "...KRK...", "....K...."]
HEART_EMPTY = [r.replace("R", "G").replace("W", "G") for r in HEART]
DIGITS = [
    ["WWW", "W.W", "W.W", "W.W", "WWW"], [".W.", "WW.", ".W.", ".W.", "WWW"],
    ["WWW", "..W", "WWW", "W..", "WWW"], ["WWW", "..W", "WWW", "..W", "WWW"],
    ["W.W", "W.W", "WWW", "..W", "..W"], ["WWW", "W..", "WWW", "..W", "WWW"],
    ["WWW", "W..", "WWW", "W.W", "WWW"], ["WWW", "..W", "..W", "..W", "..W"],
    ["WWW", "W.W", "WWW", "W.W", "WWW"], ["WWW", "W.W", "WWW", "..W", "WWW"],
]

GATE_W, GATE_H = 48, 64


def _bake(rows, cmap):
    h, w = len(rows), len(rows[0])
    a = np.full((h, w), TP, np.uint8)
    for y, row in enumerate(rows):
        assert len(row) == w, f"ragged row {row!r}"
        for x, ch in enumerate(row):
            if ch != ".":
                a[y, x] = cmap[ch]
    return a


def _gate(r):
    """Goal: a round magic portal in a white arch, with sparkles."""
    g = np.full((GATE_H, GATE_W), TP, np.uint8)
    K, W = _shared_idx["K"], _shared_idx["W"]
    yy, xx = np.mgrid[0:GATE_H, 0:GATE_W]
    cx = (GATE_W - 1) / 2
    outer = ((xx - cx) ** 2 + (yy - 22) ** 2 <= 22 ** 2) | ((yy >= 22) & (np.abs(xx - cx) <= 22))
    inner = ((xx - cx) ** 2 + (yy - 24) ** 2 <= 15 ** 2) | ((yy >= 24) & (np.abs(xx - cx) <= 15))
    g[outer] = r["st0"]
    g[outer & (xx > cx + 10)] = r["st1"]
    g[inner] = r["pt1"]
    for k, col in ((11, "pt0"), (7, "pt1"), (3, "pt0")):
        g[inner & ((xx - cx) ** 2 + (yy - 34) ** 2 <= k * k)] = r[col]
    g[_outline_big(outer)] = K
    g[_outline_big(inner)] = K
    for (y, x) in ((10, 23), (18, 12), (16, 35), (40, 9), (44, 38)):
        g[y, x] = W
    g[60:, :] = K
    g[58:60, 1:47] = r["cap0"]
    return g


def _outline_big(mask):
    pad = np.pad(mask, 1)
    inner = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    return mask & ~inner


_F = ["................", "...KK......KK...", "..K11K....K11K..", "..K1WK....KW1K..", "..K11KKKKKK11K..", ".K111111111111K.",
      ".K1KK111111KK1K.", ".K1KW111111WK1K.", ".K1E11KKKK11E1K.", ".K111111111111K.", ".K211WWWWWW112K.", ".K221111111122K.",
      "KK22KKKKKKKK22KK", "KKKK........KKKK"]
FROG = [_F, _F[1:11] + [".K221111111122K.", "..K22K....K22K..", "..K2K......K2K..", "...K........K..."]]       # hopper (16 x 14)
_J = ["................", ".....KKKKKK.....", "...KKVVVVVVKK...", "..KVWWVVVVVVMK..", "..KVWVVVVVVVMK..", ".KVVVVVVVVVVMMK.",
      ".KVVKKVVVVKKVMK.", ".KVVKWVVVVKWVMK.", ".KVEVVVKKVVVEMK.", ".KMMVVVVVVVVMMK.", "..KKMMKKKKMMKK.."]
JELLYFISH = [_J + ["...KlK.KlK.KlK..", "...KlK.KlK.KlK..", "....K...K...K...", "................", "................"],
             _J + ["..KlK..KlK..KlK.", "..KlK..KlK..KlK.", "...K....K....K..", "................", "................"]]      # 16 x 16
_P = ["................", ".....KKKKKK.....", "....KvEEEEvK....", "...KvEEWEEEvK..."]
_Q = ["....KvEEEEvK....", ".....KKKKKK.....", ".......K1K......", "..KK...K1K..KK..", ".K11KK.K1KKK11K.", ".K2111KK1K1112K.",
      "..KK22111122KK..", "....KKKKKKKK...."]
PLANT = [_P + ["...KEEEEEEEEK...", "...KEKEEEEKEK...", "...KEKEEEEKEK...", "...KvEEKKEEvK..."] + _Q,
         _P + ["...KEEKKKKEEK...", "...KEKKKKKKEK...", "...KEKRRRRKEK...", "...KvEKKKKEvK..."] + _Q]                     # spitter (16 x 16)
SEEDS = ["........", "..KKKK..", ".K33W3K.", ".K3333K.", ".K3344K.", ".K4444K.", "..KKKK..", "........"]
_C = ["KK............KK", "K3K..........K3K", "K33K........K33K", ".KK3KKKKKKKK3KK.", "...K33333333K...", "..K3KK3333KK3K..",
      "..K3KW3333KW3K..", "..K333KKKK333K..", "..K4333333334K..", "...K44444444K..."]
CRABS = [_C + ["..K.KK.KK.KK.K..", ".K..K......K..K."], _C + [".K..KK.KK.KK..K.", "....K......K...."]]                    # 16 x 12


def _boss(ry):
    """Queen Mochi: a big violet slime with a crown (48 x 44)."""
    c = _shared_idx
    b = np.full((44, 48), TP, np.uint8)
    yy, xx = np.mgrid[0:44, 0:48]
    base = 42
    body = ((xx - 23.5) ** 2 / 23.0 ** 2 + (yy - base) ** 2 / (ry * 1.0) ** 2 <= 1) & (yy <= base)
    top = base - ry
    b[body] = c["P"]
    b[body & (yy > base - 7)] = c["p"]
    b[((xx - 15) ** 2 + (yy - top - 8) ** 2 <= 14) & body] = c["V"]
    for ex in (14, 31):                                                    # eyes
        b[top + 14:top + 21, ex:ex + 4] = c["K"]
        b[top + 15:top + 17, ex + 1:ex + 3] = c["W"]
    for k in range(6):                                                     # angry brows
        b[top + 10 + k // 2, 12 + k], b[top + 10 + k // 2, 35 - k] = c["K"], c["K"]
    b[top + 24:top + 26, 19:29], b[top + 23, 18], b[top + 23, 29] = c["K"], c["K"], c["K"]
    b[top + 22:top + 25, 9:12], b[top + 22:top + 25, 36:39] = c["E"], c["E"]
    b[_outline_big(body)] = c["K"]
    for cx in (15, 23, 31):                                                # crown
        for k in range(6):
            b[max(top - 6 + k, 0), cx - k // 2:cx + k // 2 + 2] = c["3"]
        b[max(top - 7, 0), cx:cx + 2] = c["R"]
    b[top:top + 4, 13:35], b[top + 3, 13:35] = c["3"], c["4"]
    crown = (b == c["3"]) | (b == c["4"])
    b[_outline_big(crown) & (yy < top + 3)] = c["4"]
    return b


def _shard(r):
    """Icicle / stalactite trap hanging from the ceiling (10 x 18)."""
    a = np.full((18, 10), TP, np.uint8)
    for y in range(18):
        h = max(0, int(round(4.5 * (1 - y / 17))))
        a[y, 5 - h:5], a[y, 5:5 + h] = r["cr0"], r["cr1"]
    a[_outline_big(a != TP)] = _shared_idx["K"]
    a[2:8, 3] = _shared_idx["W"]
    return a


def _cloud(img, cx, cy, w, r, rng):
    H, Wd = img.shape
    yy, xx = np.mgrid[0:H, 0:Wd]
    dxx = ((xx - cx + Wd // 2) % Wd) - Wd // 2
    mask = np.zeros_like(img, dtype=bool)
    n = int(rng.integers(3, 5))
    for i in range(n):
        ox = -w / 2 + w * (i + 0.5) / n
        rad = (w / n) * (0.8 + 0.5 * np.sin(np.pi * (i + 0.5) / n))
        mask |= (dxx - ox) ** 2 + (yy - (cy - rad * 0.5)) ** 2 <= rad * rad
    mask &= yy <= cy
    img[mask] = r["cloud"]
    img[mask & (yy > cy - 3)] = r["cloud2"]


class ThemeArt:
    def __init__(self, theme: int):
        r = _theme_idx[theme]
        self.theme, self.name, self.role, self.kind = theme, THEMES[theme]["name"], r, THEMES[theme]["kind"]
        self.tiles = _tiles(r, self.kind)
        cm = dict(_shared_idx)
        self.hero = {}
        for k, rows in HERO.frames().items():
            a = _bake(rows, cm)
            self.hero[k] = (a, a[:, ::-1].copy())       # (facing right, facing left)
        s = _bake(HERO.SLASH, cm)
        self.slash = (s, s[:, ::-1].copy())
        self.thornling = [_bake(f, cm) for f in MOCHI]   # ground walker
        self.wisp = [_bake(f, cm) for f in GHOST]        # floater
        self.bat = [_bake(f, cm) for f in BATTO]         # flyer
        self.frog = [_bake(f, cm) for f in FROG]         # hopper
        self.jelly = [_bake(f, cm) for f in JELLYFISH]   # floats up and down
        self.plant = [_bake(f, cm) for f in PLANT]       # spits seeds
        self.seed = _bake(SEEDS, cm)
        self.crab = [_bake(f, cm) for f in CRABS]        # fast walker
        self.shard = _shard(r)                           # falling trap
        self.boss = [_boss(32), _boss(26)]
        self.pip, self.pip_empty = (np.full((4, 5), _shared_idx[c], np.uint8) for c in "RG")
        self.puff = [_bake(f, cm) for f in PUFF]
        self.mote = [_bake(f, cm) for f in MOTE]
        self.heart, self.heart_empty = _bake(HEART, cm), _bake(HEART_EMPTY, cm)
        self.digits = [_bake(d, cm) for d in DIGITS]
        self.gate = _gate(r)
        self.black = _shared_idx["K"]
        self.white = _shared_idx["W"]

    def flash(self, spr):
        """White silhouette of a sprite (enemy hit flash)."""
        return np.where(spr != TP, self.white, TP).astype(np.uint8)

    def make_layers(self, rng):
        """far = sky, moon, sparkles, clouds; mid = floating islands + soft hills; near = closer hills."""
        if self.kind not in ("meadow", "night"):
            return self._biome_layers(rng)
        r = self.role
        night = self.name == "night"
        Wd = 512
        yy, xx = np.mgrid[0:SCREEN_H, 0:Wd]
        checker = (yy + xx) % 2 == 0
        far = np.full((SCREEN_H, Wd), r["sky0"], np.uint8)
        bands = ((40, "sky0", "sky1"), (78, "sky1", "sky2"), (108, "sky2", "sky3"))
        for y1, a, b in bands:
            far[y1:] = r[b]
            band = slice(y1 - 2, y1 + 2)
            far[band] = np.where(checker[band] | (yy[band] >= y1 + 1), r[b], r[a])
        n = 60 if night else 18
        sy, sx = rng.integers(2, 90, n), rng.integers(2, Wd - 2, n)
        far[sy, sx] = r["star"]
        for i in range(0, n, 5):                                       # a few cross sparkles
            far[sy[i] - 1:sy[i] + 2, sx[i]] = r["star"]
            far[sy[i], sx[i] - 1:sx[i] + 2] = r["star"]
        mx, my = int(rng.integers(80, 430)), int(rng.integers(24, 38))
        far[(xx - mx) ** 2 + (yy - my) ** 2 <= 121] = r["moon"]
        far[(xx - mx - 4) ** 2 + (yy - my + 3) ** 2 <= 64] = r["sky0"]   # crescent
        for _ in range(2 if night else 4):
            _cloud(far, int(rng.integers(0, Wd)), int(rng.integers(36, 76)), int(rng.integers(40, 70)), r, rng)
        mid = np.full((SCREEN_H, Wd), TP, np.uint8)
        for _ in range(3):                                             # floating islands
            cx, cy, w = int(rng.integers(0, Wd)), int(rng.integers(52, 80)), int(rng.integers(22, 36))
            dx = ((xx - cx + Wd // 2) % Wd) - Wd // 2
            top = (dx ** 2 / w ** 2 + (yy - cy) ** 2 / 6.0 ** 2 <= 1) & (yy <= cy)
            under = (yy > cy) & (np.abs(dx) <= w * (1 - (yy - cy) / 18.0))
            mid[top | under] = r["isle"]
            mid[under] = r["isle2"]
            mid[top & (yy <= cy - 4)] = r["cloud"]
        x = np.arange(Wd)
        ph = rng.uniform(0, 2 * np.pi, 3)
        top0 = 100 + 7 * np.sin(2 * np.pi * x / Wd * 3 + ph[0]) + 4 * np.sin(2 * np.pi * x / Wd * 7 + ph[1])
        mid[yy >= top0[None, :].astype(int)] = r["hill0"]
        near = np.full((SCREEN_H, Wd), TP, np.uint8)
        bumps = 118 - 7 * np.abs(np.sin(np.pi * x / 40 + ph[2]))            # scalloped hills
        near[yy >= bumps[None, :].astype(int)] = r["hill1"]
        return far, mid, near


    def _biome_layers(self, rng):
        r, kind, Wd = self.role, self.kind, 512
        yy, xx = np.mgrid[0:SCREEN_H, 0:Wd]
        checker = (yy + xx) % 2 == 0
        W = _shared_idx["W"]
        d = lambda cx: ((xx - int(cx) + Wd // 2) % Wd) - Wd // 2
        x = np.arange(Wd)
        tri = lambda p: np.abs(((x / p) % 1) * 2 - 1)                         # 0..1 zigzag
        far = np.full((SCREEN_H, Wd), r["sky0"], np.uint8)
        for y1, a, b in ((40, "sky0", "sky1"), (78, "sky1", "sky2"), (108, "sky2", "sky3")):
            far[y1:] = r[b]
            band = slice(y1 - 2, y1 + 2)
            far[band] = np.where(checker[band] | (yy[band] >= y1 + 1), r[b], r[a])
        mid, near = np.full((SCREEN_H, Wd), TP, np.uint8), np.full((SCREEN_H, Wd), TP, np.uint8)
        under = lambda layer, top, col: layer.__setitem__(yy >= np.asarray(top)[None, :].astype(int), col)
        ri = lambda a, b: int(rng.integers(a, b))
        if kind == "forest":
            for _ in range(3):
                _cloud(far, ri(0, Wd), ri(34, 60), ri(36, 60), r, rng)
            for k in range(13):                                               # round trees
                cx, cy, rad = k * 40 + ri(-8, 9), ri(62, 84), ri(15, 23)
                mid[(np.abs(d(cx)) <= 3) & (yy > cy)] = r["isle2"]
                for ox, oy in ((0, 0), (-rad * 0.6, 7), (rad * 0.6, 7)):
                    mid[(d(cx + ox)) ** 2 + (yy - cy - oy) ** 2 <= (rad * 0.8) ** 2] = r["isle"]
            for k in range(6):                                                # big near trunks
                near[np.abs(d(k * 86 + ri(-14, 15))) <= 5] = r["hill1"]
            near[yy < (8 + 7 * np.abs(np.sin(np.pi * x / 32)))[None, :].astype(int)] = r["hill1"]
            under(mid, 112 + 4 * np.sin(2 * np.pi * x / Wd * 4), r["hill0"])
            under(near, 122 - 9 * np.abs(np.sin(np.pi * x / 32)), r["hill1"])
        elif kind == "stone":
            for k in range(9):                                                # pillars of rock
                cx, w = k * 57 + ri(-10, 11), ri(6, 12)
                flare = np.maximum(0, np.abs(yy - 72) - 34) // 4
                mid[np.abs(d(cx)) <= w + flare] = r["isle2"]
                mid[(d(cx) >= -w - flare) & (d(cx) <= -w - flare + 3)] = r["isle"]
            for k in range(22):                                               # stalactites
                cx, ln, w = k * 23 + ri(-6, 7), ri(14, 42), ri(5, 10)
                near[np.abs(d(cx)) <= w * (1 - yy / ln)] = r["hill1"]
            near[yy < 6] = r["hill1"]
            for _ in range(26):                                               # glowing crystals
                far[ri(30, 118), ri(0, Wd)] = r["fl0"]
            under(mid, 120 - 10 * tri(64), r["hill0"])
            under(near, 128 - 16 * tri(32), r["hill1"])
        elif kind == "desert":
            cx = ri(90, 420)
            far[(d(cx)) ** 2 + (yy - 36) ** 2 <= 225] = W
            far[((d(cx)) ** 2 + (yy - 36) ** 2 > 225) & ((d(cx)) ** 2 + (yy - 36) ** 2 <= 324) & checker] = W
            for _ in range(2):
                _cloud(far, ri(0, Wd), ri(30, 50), ri(40, 60), r, rng)
            for k in range(4):                                                # pyramids
                cx, top = k * 128 + ri(-24, 25), ri(62, 84)
                m = (yy > top) & (np.abs(d(cx)) <= (yy - top) * 1.1)
                mid[m] = r["isle"]
                mid[m & (d(cx) > (yy - top) * 0.15)] = r["isle2"]
                mid[m & ((yy - top) % 9 == 0)] = r["isle2"]
            under(mid, 110 + 7 * np.sin(2 * np.pi * x / Wd * 3 + 1), r["hill0"])
            for k in range(7):                                                # cacti
                cx, h = k * 73 + ri(-16, 17), ri(20, 34)
                near[(np.abs(d(cx)) <= 3) & (yy > 124 - h)] = r["st1"]
                near[(np.abs(d(cx - 8)) <= 2) & (yy > 124 - h + 8) & (yy < 124 - h + 18)] = r["st1"]
                near[(d(cx) <= 0) & (d(cx) >= -10) & (np.abs(yy - (124 - h + 17)) <= 1)] = r["st1"]
                near[(np.abs(d(cx + 8)) <= 2) & (yy > 124 - h + 4) & (yy < 124 - h + 14)] = r["st1"]
                near[(d(cx) >= 0) & (d(cx) <= 10) & (np.abs(yy - (124 - h + 13)) <= 1)] = r["st1"]
            under(near, 122 + 5 * np.sin(2 * np.pi * x / Wd * 5) + 3 * np.sin(2 * np.pi * x / Wd * 2), r["hill1"])
        elif kind == "snow":
            for _ in range(3):
                _cloud(far, ri(0, Wd), ri(30, 54), ri(40, 66), r, rng)
            for k in range(6):                                                # white peaks
                cx, top = k * 86 + ri(-20, 21), ri(42, 70)
                m = (yy > top) & (np.abs(d(cx)) <= (yy - top) * 0.95)
                mid[m] = r["isle2"]
                mid[m & (d(cx) < 0)] = r["isle"]
                mid[m & (yy < top + 16 + 4 * ((xx // 4) % 2))] = r["cloud"]
            under(mid, 116 + 4 * np.sin(2 * np.pi * x / Wd * 3), r["hill0"])
            for k in range(13):                                               # pines
                cx, h = k * 40 + ri(-9, 10), ri(26, 46)
                for t in range(3):
                    y0 = 130 - h + t * h // 4
                    m = (yy >= y0) & (yy <= y0 + h // 2) & (np.abs(d(cx)) <= (yy - y0) * 0.55)
                    near[m] = r["hill1"]
                    near[m & (yy <= y0 + 3)] = r["cloud2"]
            under(near, 126 - 4 * np.abs(np.sin(np.pi * x / 64)), r["top1"])
        elif kind == "space":
            n = 130
            sy, sx = rng.integers(2, 132, n), rng.integers(2, Wd - 2, n)
            far[sy, sx] = W
            for i in range(0, n, 9):
                far[sy[i] - 1:sy[i] + 2, sx[i]], far[sy[i], sx[i] - 1:sx[i] + 2] = W, W
            for rad, cy in ((ri(20, 27), ri(44, 58)), (ri(7, 11), ri(22, 36))):  # planets
                cx = ri(0, Wd)
                m = (d(cx)) ** 2 + (yy - cy) ** 2 <= rad * rad
                far[m] = r["cloud2"]
                far[m & ((d(cx + rad * 0.3)) ** 2 + (yy - cy + rad * 0.3) ** 2 <= (rad * 0.85) ** 2)] = r["cloud"]
                far[m & ((yy - cy) % 8 == 3)] = r["cloud2"]
                if rad > 15:                                                  # ring
                    e = (d(cx) / (rad * 1.9)) ** 2 + ((yy - cy) / (rad * 0.38)) ** 2
                    far[(e <= 1) & (e >= 0.72) & (~m | (yy > cy))] = r["top0"]
            for k in range(8):                                                # asteroids
                cx, cy, a, b = k * 64 + ri(-18, 19), ri(50, 100), ri(8, 17), ri(5, 10)
                m = (d(cx) / a) ** 2 + ((yy - cy) / b) ** 2 <= 1
                mid[m] = r["isle2"]
                mid[m & ((d(cx + 2) / a) ** 2 + ((yy - cy + 2) / b) ** 2 <= 0.6)] = r["isle"]
            top = 124 - 8 * np.abs(np.sin(np.pi * x / 64))
            under(near, top, r["hill1"])
            for k in range(10):                                               # craters
                cx = k * 51 + ri(-10, 11)
                near[((d(cx) / 9.0) ** 2 + ((yy - 134) / 3.0) ** 2 <= 1)] = r["hill0"]
        else:                                                                 # castle
            cx = ri(90, 420)
            far[(d(cx)) ** 2 + (yy - 40) ** 2 <= 400] = r["cloud"]
            far[(d(cx - 7)) ** 2 + (yy - 36) ** 2 <= 24] = r["cloud2"]
            far[(d(cx + 8)) ** 2 + (yy - 47) ** 2 <= 30] = r["cloud2"]
            for i in range(24):
                far[ri(2, 80), ri(0, Wd)] = W
            for k in range(8):                                                # towers with lit windows
                cx, top, w = k * 64 + ri(-12, 13), ri(46, 82), ri(10, 17)
                mid[(np.abs(d(cx)) <= w) & (yy > top)] = r["isle"]
                mid[(np.abs(d(cx)) <= (yy - top + 22) * 0.6) & (yy <= top) & (yy > top - 22)] = r["isle2"]
                for wy in range(top + 8, 112, 16):
                    for ox in (-5, 5):
                        mid[(np.abs(d(cx + ox)) <= 1) & (yy >= wy) & (yy < wy + 5)] = r["fl0"]
            under(mid, np.full(Wd, 112), r["hill0"])
            under(near, 118 + 7 * ((x // 10) % 2), r["hill1"])
        return far, mid, near


_CACHE = {}


def theme_art(theme: int) -> ThemeArt:
    if theme not in _CACHE:
        _CACHE[theme] = ThemeArt(theme)
    return _CACHE[theme]


def to_rgb(frame_idx: np.ndarray) -> np.ndarray:
    """(…, H, W) palette indices -> (…, H, W, 3) uint8 RGB."""
    return PALETTE[frame_idx]
