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
}
SHARED.update(HERO.COLORS)
assert len(SHARED) == len(set(SHARED))

ROLES = ("sky0 sky1 sky2 sky3 cloud cloud2 moon star isle isle2 hill0 hill1 top0 top1 "
         "dt0 dt1 dt2 bk0 bk1 bk2 st0 st1 cap0 cap1 cl0 cl1 cr0 cr1 fl0 fl1 pt0 pt1").split()

THEMES = [
    dict(name="day",
         sky0=(86, 84, 196), sky1=(132, 128, 226), sky2=(190, 176, 242), sky3=(250, 214, 236),
         cloud=(255, 255, 255), cloud2=(232, 222, 250), moon=(255, 255, 255), star=(255, 255, 255),
         isle=(176, 164, 236), isle2=(150, 136, 220), hill0=(150, 140, 226), hill1=(112, 100, 200),
         top0=(255, 255, 255), top1=(226, 218, 250), dt0=(120, 108, 210), dt1=(92, 80, 180), dt2=(70, 58, 150),
         bk0=(255, 216, 238), bk1=(250, 172, 216), bk2=(214, 122, 182), st0=(255, 255, 255), st1=(220, 214, 246),
         cap0=(255, 140, 200), cap1=(210, 90, 160), cl0=(255, 255, 255), cl1=(220, 214, 248),
         cr0=(255, 196, 234), cr1=(176, 124, 224), fl0=(255, 160, 210), fl1=(255, 255, 255),
         pt0=(255, 204, 238), pt1=(176, 158, 250)),
    dict(name="night",
         sky0=(20, 18, 64), sky1=(38, 34, 104), sky2=(70, 56, 146), sky3=(142, 92, 172),
         cloud=(96, 88, 170), cloud2=(74, 66, 146), moon=(255, 250, 255), star=(255, 240, 250),
         isle=(58, 52, 124), isle2=(46, 40, 104), hill0=(52, 46, 120), hill1=(38, 34, 96),
         top0=(226, 220, 252), top1=(176, 166, 230), dt0=(66, 58, 140), dt1=(50, 44, 116), dt2=(36, 30, 90),
         bk0=(232, 180, 232), bk1=(198, 128, 202), bk2=(150, 86, 166), st0=(230, 226, 250), st1=(180, 172, 226),
         cap0=(232, 112, 190), cap1=(170, 70, 146), cl0=(220, 214, 250), cl1=(170, 160, 226),
         cr0=(240, 164, 230), cr1=(140, 96, 200), fl0=(240, 150, 210), fl1=(240, 236, 255),
         pt0=(255, 182, 236), pt1=(150, 130, 240)),
]

_colors = list(SHARED.values())
_shared_idx = {ch: i for i, ch in enumerate(SHARED)}
_theme_idx = []
for _th in THEMES:
    m = {}
    for role in ROLES:
        m[role] = len(_colors)
        _colors.append(_th[role])
    _theme_idx.append(m)
PALETTE = np.array(_colors, dtype=np.uint8)
N_COLORS = len(PALETTE)
assert N_COLORS < TP

# ---- tiles -------------------------------------------------------------------------------
(EMPTY, GTOP, GTOP_L, GTOP_R, GROUND, BLOCK, PILLAR, PILLAR_TOP, LEDGE, SPIKES,
 FLOWER, GRASS, TORO, LANTERN_B, LANTERN_T) = range(15)       # TORO / LANTERN_* unused (kept for ids)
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


def _tiles(r):
    K = _shared_idx["K"]
    W = _shared_idx["W"]
    t = np.full((N_TILES, 16, 16), TP, np.uint8)
    # indigo earth with round pebbles
    g = np.full((16, 16), r["dt1"], np.uint8)
    for (cy, cx) in ((4, 4), (11, 11), (13, 3), (7, 12)):
        g[(_Y - cy) ** 2 + (_X - cx) ** 2 <= 2] = r["dt0"]
    g[(_Y - 9) ** 2 + (_X - 6) ** 2 <= 1] = r["dt2"]
    t[GROUND] = g
    # fluffy white top with scalloped edge
    top = g.copy()
    depth = 4 + np.round(1.5 * np.cos(np.arange(16) * np.pi / 4)).astype(int)
    for x in range(16):
        top[0:depth[x], x] = r["top0"]
        top[depth[x] - 1, x] = r["top1"]
    top[0, :] = r["top0"]
    t[GTOP] = top
    left = top.copy()
    corner = (_Y < 5) & (_X < 5) & ((_Y - 4.5) ** 2 + (_X - 4.5) ** 2 > 25)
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
    t[LEDGE] = l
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
    t[FLOWER] = f
    tuft = np.full((16, 16), TP, np.uint8)
    for cx in (3, 7, 12):
        tuft[(_Y - 14) ** 2 + (_X - cx) ** 2 <= 4] = r["top0"]
    tuft[15, :] = r["top1"]
    tuft[tuft == TP] = TP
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
        self.theme, self.name, self.role = theme, THEMES[theme]["name"], r
        self.tiles = _tiles(r)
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


_CACHE = {}


def theme_art(theme: int) -> ThemeArt:
    if theme not in _CACHE:
        _CACHE[theme] = ThemeArt(theme)
    return _CACHE[theme]


def to_rgb(frame_idx: np.ndarray) -> np.ndarray:
    """(…, H, W) palette indices -> (…, H, W, 3) uint8 RGB."""
    return PALETTE[frame_idx]
