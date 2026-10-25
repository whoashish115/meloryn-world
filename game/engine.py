"""Meloryn: an original chibi anime 2D action platformer, built to feed a world model.

Headless and fast (pure numpy). One `step(action)` is one frame at 20 fps.
`render()` returns a (144, 256) uint8 array of palette indices (see assets.PALETTE).
"""
import math

import numpy as np

from . import assets as A
from . import heroine as HERO
from .assets import (EMPTY, GTOP, GTOP_L, GTOP_R, GROUND, BLOCK, PILLAR, PILLAR_TOP, LEDGE, SPIKES,
                     FLOWER, GRASS, TORO, LANTERN_B, LANTERN_T, TP, SCREEN_W, SCREEN_H, TILE)

ROWS = SCREEN_H // TILE          # 9
FPS = 20

# 12 actions = move {none, left, right} x jump {0,1} x attack {0,1}
N_ACTIONS = 12
_MOVES = ("", "left", "right")
ACTION_NAMES = tuple("+".join(p for p in (_MOVES[a // 4], "jump" if (a // 2) % 2 else "",
                                          "attack" if a % 2 else "") if p) or "noop" for a in range(N_ACTIONS))


def encode_action(dx: int, jump: bool, attack: bool) -> int:
    return {0: 0, -1: 1, 1: 2}[dx] * 4 + int(jump) * 2 + int(attack)


def decode_action(a: int):
    return (0, -1, 1)[a // 4], bool((a // 2) % 2), bool(a % 2)


SOLID = np.zeros(A.N_TILES, bool)
SOLID[[GTOP, GTOP_L, GTOP_R, GROUND, BLOCK, PILLAR, PILLAR_TOP]] = True

# physics, pixels per frame
ACC_GROUND, ACC_AIR, FRICTION, MAX_VX = 0.7, 0.5, 0.8, 3.2
JUMP_V, G_HOLD, G_FALL, MAX_FALL = 8.4, 0.55, 1.1, 8.0
SPR_DX, SPR_DY, PW, PH = HERO.HITBOX   # heroine hitbox; sprite drawn at (px - SPR_DX, py - SPR_DY)
MAX_HP = 3
FADE_FRAMES, DIE_FRAMES, WIN_FRAMES = 8, 22, 26
ATTACK_FRAMES, ATTACK_CD = 7, 10
THORNLING, WISP, BAT = 0, 1, 2

_BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])
BAYER = np.tile(_BAYER, (SCREEN_H // 4, SCREEN_W // 4))


class Level:
    __slots__ = ("grid", "W", "theme", "enemies", "motes", "goal_col", "goal_row")


def generate_level(seed: int) -> Level:
    rng = np.random.default_rng(seed)
    W = int(rng.integers(110, 171))
    g = np.zeros((ROWS, W), np.uint8)
    enemies, motes = [], []

    def ground(c, h):
        g[h:, c] = GROUND

    def deco(c, h):
        if g[h - 1, c] != EMPTY or g[h, c] != GROUND:
            return
        r = rng.random()
        if r < 0.25:
            g[h - 1, c] = GRASS
        elif r < 0.31:
            g[h - 1, c] = FLOWER

    def mote_row(c0, n, row):
        for c in range(c0, c0 + n):
            if 0 <= row < ROWS and 0 <= c < W and g[row, c] == EMPTY:
                motes.append((c * TILE + 4, row * TILE + 4))

    h = 7
    for c in range(12):
        ground(c, h)
        if c > 1:
            deco(c, h)
    x, end, last = 12, W - 22, "flat"
    while x < end:
        r = rng.random()
        if r < 0.32 or last in ("pit", "bridge"):
            n = min(int(rng.integers(4, 11)), end - x)
            if n <= 0:
                break
            for c in range(x, x + n):
                ground(c, h)
            if n >= 6 and rng.random() < 0.22:                         # thorn patch
                c0 = x + int(rng.integers(2, n - 2))
                for c in range(c0, c0 + int(rng.integers(1, 3))):
                    g[h - 1, c] = SPIKES
            if n >= 4 and rng.random() < 0.45 and h - 3 >= 1:           # one-way ledges
                c0, m = x + int(rng.integers(0, max(1, n - 3))), int(rng.integers(2, 5))
                for c in range(c0, min(c0 + m, x + n)):
                    g[h - 3, c] = LEDGE
                if rng.random() < 0.5:
                    mote_row(c0, m, h - 4)
                if rng.random() < 0.3 and h - 6 >= 1:
                    for c in range(c0 + 1, min(c0 + m + 2, x + n)):
                        g[h - 6, c] = LEDGE
            elif rng.random() < 0.4:
                mote_row(x + 1, int(rng.integers(2, 6)), h - 2)
            for c in range(x, x + n):
                deco(c, h)
            if n >= 5:
                e = rng.random()
                if e < 0.40:
                    enemies.append((THORNLING, (x + int(rng.integers(2, n))) * TILE, h * TILE - 14))
                elif e < 0.62:
                    enemies.append((WISP, (x + int(rng.integers(2, n))) * TILE, (h - 3) * TILE))
                elif e < 0.74 and h - 5 >= 0:
                    enemies.append((BAT, (x + int(rng.integers(2, n))) * TILE, max(h - 5, 1) * TILE))
            x += n
            last = "flat"
        elif r < 0.46:                                                  # pit
            n = int(rng.integers(2, 5))
            if rng.random() < 0.35:
                for c in range(x, x + n):
                    g[h - 2, c] = LEDGE
                last = "bridge"
            else:
                if rng.random() < 0.5:
                    mote_row(x, n, h - 4)
                last = "pit"
            x += n
        elif r < 0.60:                                                  # terrace up / down
            h = int(np.clip(h + rng.choice([-2, -1, 1, 2]), 4, 7))
            n = min(int(rng.integers(3, 7)), end - x)
            for c in range(x, x + n):
                ground(c, h)
                deco(c, h)
            x += n
            last = "step"
        elif r < 0.72:                                                  # ruined pillar
            k = int(rng.integers(2, 4))
            for c in range(x, x + 5):
                ground(c, h)
            g[h - k, x + 2] = PILLAR_TOP
            g[h - k + 1:h, x + 2] = PILLAR
            deco(x, h)
            deco(x + 4, h)
            x += 5
            last = "pillar"
        else:                                                           # carved-block stairs
            sh = int(rng.integers(2, 4))
            down = rng.random() < 0.6
            span = sh * 2 + 1 if down else sh + 1
            for i in range(span):
                ground(x + i, h)
                step = min(i + 1, sh, span - i) if down else min(i + 1, sh)
                g[h - step:h, x + i] = BLOCK
            if rng.random() < 0.4:
                mote_row(x + sh - 1, 3, h - sh - 2)
            x += span
            last = "stairs"
    for c in range(x, W):                                               # finish area
        ground(c, h)
    goal = W - 10
    for c in range(x, W):
        if not goal - 2 <= c <= goal + 3:
            deco(c, h)
    # auto-tile the ground surface: mossy top + rounded edges
    for c in range(W):
        rows = np.nonzero(g[:, c] == GROUND)[0]
        if len(rows) == 0:
            continue
        top = rows[0]
        if top > 0 and SOLID[g[top - 1, c]]:
            continue                                                    # covered by block/pillar
        l_open = c == 0 or g[top, c - 1] != GROUND
        r_open = c == W - 1 or g[top, c + 1] != GROUND
        g[top, c] = GTOP_L if (l_open and not r_open) else GTOP_R if (r_open and not l_open) else GTOP
    L = Level()
    L.grid, L.W, L.goal_col, L.goal_row = g, W, goal, h
    L.theme = int(rng.integers(len(A.THEMES)))
    L.enemies, L.motes = enemies, motes
    return L


class Enemy:
    __slots__ = ("kind", "x", "y", "vx", "vy", "hp", "t", "active", "dead", "flash", "base_y", "home_x", "w", "h")

    def __init__(self, kind, x, y):
        self.kind, self.x, self.y = kind, float(x), float(y)
        self.vx = {THORNLING: -0.9, WISP: 0.0, BAT: -1.6}[kind]
        self.vy, self.t, self.active, self.dead, self.flash = 0.0, 0, False, False, 0
        self.hp = 2 if kind == THORNLING else 1
        self.base_y, self.home_x = float(y), float(x)
        self.w, self.h = {THORNLING: (16, 14), WISP: (16, 16), BAT: (16, 12)}[kind]

    def hitbox(self):
        return self.x + 3, self.y + 3, self.w - 6, self.h - 5


def _overlap(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


class Game:
    """Full game state. Deterministic given (seed, action sequence)."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.motes_total, self.level_no, self.deaths = 0, 0, 0
        self.frame_no = 0
        self._load_level(new_seed=True)

    # ---- level management -----------------------------------------------------------
    def _load_level(self, new_seed: bool):
        if new_seed:
            self.level_seed = int(self.rng.integers(2 ** 31))
        L = generate_level(self.level_seed)
        self.grid, self.W = L.grid.copy(), L.W
        self.art = A.theme_art(L.theme)
        t = self.art.tiles[self.grid]                                    # (ROWS, W, 16, 16)
        self.fg = np.ascontiguousarray(t.transpose(0, 2, 1, 3).reshape(SCREEN_H, self.W * TILE))
        gx, gy = (L.goal_col - 1) * TILE, L.goal_row * TILE - A.GATE_H
        self._blit(self.fg, self.art.gate, gx, gy)
        self.goal_x = gx + A.GATE_W // 2
        far, mid, near = self.art.make_layers(np.random.default_rng(self.level_seed + 1))
        self.layers = [np.concatenate([lay, lay], axis=1) for lay in (far, mid, near)]
        self.enemies = [Enemy(*e) for e in L.enemies]
        self.motes = [list(m) for m in L.motes]
        self.puffs = []
        self.px, self.py = 40.0, float(7 * TILE - PH)
        self.vx = self.vy = 0.0
        self.on_ground, self.facing, self.run_phase = True, 1, 0.0
        self.hp, self.invuln, self.hurt_t = MAX_HP, 0, 0
        self.attack_t, self.attack_cd = 0, 0
        self.cam = 0.0
        self.pit_death = False
        self.mode, self.mode_t = "fadein", FADE_FRAMES

    # ---- collision ------------------------------------------------------------------
    def solid(self, r, c):
        if c < 0 or c >= self.W:
            return True
        if r < 0 or r >= ROWS:
            return False
        return bool(SOLID[self.grid[r, c]])

    def _move_x(self, x, y, w, h, vx):
        nx = x + vx
        if vx == 0:
            return nx, False
        r0, r1 = int(y // TILE), int((y + h - 1e-3) // TILE)
        c = int((nx + w - 1e-3) // TILE) if vx > 0 else int(nx // TILE)
        if any(self.solid(r, c) for r in range(r0, r1 + 1)):
            return (float(c * TILE - w) if vx > 0 else float((c + 1) * TILE)), True
        return nx, False

    def _move_y(self, x, y, w, h, vy, oneway=True):
        ny = y + vy
        if vy == 0:
            return ny, False
        c0, c1 = int(x // TILE), int((x + w - 1e-3) // TILE)
        if vy > 0:
            r = int((ny + h - 1e-3) // TILE)
            top = r * TILE
            for c in range(c0, c1 + 1):
                if self.solid(r, c) or (oneway and 0 <= r < ROWS and 0 <= c < self.W
                                        and self.grid[r, c] == LEDGE and y + h <= top + 1e-3):
                    return float(top - h), True
        else:
            r = int(ny // TILE)
            if any(self.solid(r, c) for c in range(c0, c1 + 1)):
                return float((r + 1) * TILE), True
        return ny, False

    def _hits_spikes(self):
        c0, c1 = int(self.px // TILE), int((self.px + PW - 1e-3) // TILE)
        r0, r1 = int(self.py // TILE), int((self.py + PH - 1e-3) // TILE)
        for r in range(max(r0, 0), min(r1, ROWS - 1) + 1):
            for c in range(max(c0, 0), min(c1, self.W - 1) + 1):
                if self.grid[r, c] == SPIKES and self.py + PH > r * TILE + 9:
                    return True
        return False

    # ---- simulation -------------------------------------------------------------------
    def step(self, action: int):
        self.frame_no += 1
        dx, jump, attack = decode_action(int(action))
        self._update_puffs()
        if self.mode == "fadein":
            self.mode_t -= 1
            if self.mode_t <= 0:
                self.mode = "play"
            return
        if self.mode == "dying":
            self.mode_t -= 1
            if not self.pit_death and self.mode_t < DIE_FRAMES - 4:
                self.vy = min(self.vy + 0.5, MAX_FALL)
                self.py = min(self.py + self.vy, SCREEN_H)
            if self.mode_t <= 0:
                self.deaths += 1
                self._load_level(new_seed=False)
            return
        if self.mode == "won":
            self.mode_t -= 1
            self._physics(1, False, max_vx=1.6)
            if self.mode_t <= 0:
                self.level_no += 1
                self._load_level(new_seed=True)
            return

        # --- play ---
        if self.hurt_t > 0:
            self.hurt_t -= 1
            dx, jump, attack = 0, False, False
        self.invuln = max(self.invuln - 1, 0)
        self.attack_cd = max(self.attack_cd - 1, 0)
        if self.attack_t > 0:
            self.attack_t -= 1
        if attack and self.attack_cd == 0:
            self.attack_t, self.attack_cd = ATTACK_FRAMES, ATTACK_CD
        self._physics(dx, jump, MAX_VX * (0.5 if self.attack_t and self.on_ground else 1.0))
        self._collect_motes()
        target = self.px - 96
        if target > self.cam:
            self.cam = min(target, float(self.W * TILE - SCREEN_W))
        self._update_enemies()
        if self.mode != "play":
            return
        if self.invuln == 0 and self._hits_spikes():
            self._damage(self.px + PW / 2 + self.facing)              # knock back, upward
        if self.py > SCREEN_H + 6:
            self._die(pit=True)
        elif self.hp <= 0:
            self._die(pit=False)
        elif self.px + PW / 2 >= self.goal_x:
            self.mode, self.mode_t = "won", WIN_FRAMES

    def _physics(self, dx, jump, max_vx):
        acc = ACC_GROUND if self.on_ground else ACC_AIR
        if dx:
            if not self.attack_t:
                self.facing = dx
            self.vx += dx * acc
            if dx * self.vx < 0 and self.on_ground:
                self.vx += dx * FRICTION
        elif self.on_ground:
            self.vx = 0.0 if abs(self.vx) <= FRICTION else self.vx - math.copysign(FRICTION, self.vx)
        self.vx = max(-max_vx, min(max_vx, self.vx))
        if jump and self.on_ground:
            self.vy, self.on_ground = -JUMP_V, False
        self.vy = min(self.vy + (G_HOLD if (jump and self.vy < 0) else G_FALL), MAX_FALL)
        nx, hit = self._move_x(self.px, self.py, PW, PH, self.vx)
        if hit:
            self.vx = 0.0
        if nx < self.cam:
            nx, self.vx = self.cam, max(self.vx, 0.0)
        self.px = nx
        ny, hit = self._move_y(self.px, self.py, PW, PH, self.vy)
        self.on_ground = hit and self.vy > 0
        if hit:
            self.vy = 0.0
        self.py = ny
        if self.on_ground:
            self.run_phase += abs(self.vx)

    def _damage(self, src_x):
        self.hp -= 1
        self.invuln, self.hurt_t = 24, 6
        self.vx = 3.0 if self.px + PW / 2 >= src_x else -3.0
        self.vy, self.on_ground = -4.5, False
        self.attack_t = 0

    def _die(self, pit):
        self.mode, self.mode_t, self.pit_death = "dying", DIE_FRAMES, pit
        self.vx, self.vy = 0.0, -4.0

    def _collect_motes(self):
        box = (self.px, self.py, PW, PH)
        for m in self.motes:
            if _overlap(box, (m[0], m[1], 8, 8)):
                m[0] = None
                self.motes_total = min(self.motes_total + 1, 999)
        self.motes = [m for m in self.motes if m[0] is not None]

    def _slash_box(self):
        if not (ATTACK_FRAMES - 4 <= self.attack_t <= ATTACK_FRAMES - 1):
            return None
        dx, dy, w, h = HERO.SLASH_BOX
        x = self.px + PW + dx if self.facing > 0 else self.px - dx - w
        return x, self.py + dy, w, h

    def _update_enemies(self):
        slash = self._slash_box()
        me = (self.px, self.py, PW, PH)
        for e in self.enemies:
            if not e.active:
                if e.x < self.cam + SCREEN_W + 24:
                    e.active = True
                else:
                    continue
            e.t += 1
            e.flash = max(e.flash - 1, 0)
            if e.kind == THORNLING:
                e.vy = min(e.vy + G_FALL, MAX_FALL)
                e.x, hit = self._move_x(e.x, e.y, e.w, e.h, e.vx)
                front = e.x + (e.w if e.vx > 0 else -1)
                below = int((e.y + e.h + 2) // TILE)
                if hit or not self.solid(below, int(front // TILE)):
                    e.vx = -e.vx
                e.y, hit = self._move_y(e.x, e.y, e.w, e.h, e.vy, oneway=False)
                if hit:
                    e.vy = 0.0
            elif e.kind == WISP:
                d = (self.px + PW / 2) - (e.x + 8)
                if abs(d) < 120:
                    e.x += math.copysign(min(0.7, abs(d)), d)
                e.y = e.base_y + 5.0 * math.sin(e.t * 0.25)
            else:
                e.x += e.vx
                e.y = e.base_y + 10.0 * math.sin(e.t * 0.3)
                if abs(e.x - e.home_x) > 96:
                    e.vx = -e.vx
            if e.y > SCREEN_H or e.x < self.cam - 48:
                e.dead = True
                continue
            hb = e.hitbox()
            if slash is not None and e.flash == 0 and _overlap(slash, hb):
                e.hp -= 1
                e.flash = 3
                e.x += 4 * self.facing
                if e.hp <= 0:
                    e.dead = True
                    self.puffs.append([e.x, e.y + e.h / 2 - 8, 0])
                    continue
            if self.invuln == 0 and self.mode == "play" and _overlap(me, hb):
                self._damage(e.x + e.w / 2)
        self.enemies = [e for e in self.enemies if not e.dead]

    def _update_puffs(self):
        for p in self.puffs:
            p[2] += 1
        self.puffs = [p for p in self.puffs if p[2] < 6]

    # ---- rendering ----------------------------------------------------------------------
    @staticmethod
    def _blit(f, spr, x, y):
        h, w = spr.shape
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, f.shape[1]), min(y + h, f.shape[0])
        if x0 >= x1 or y0 >= y1:
            return
        s = spr[y0 - y:y1 - y, x0 - x:x1 - x]
        np.copyto(f[y0:y1, x0:x1], s, where=s != TP)

    def _text(self, f, digits, x, y):
        for d in digits:
            gl = self.art.digits[d]
            self._blit(f, np.where(gl != TP, self.art.black, TP).astype(np.uint8), x + 1, y + 1)
            self._blit(f, gl, x, y)
            x += 4

    def _hero_sprite(self):
        art = self.art
        if self.mode == "dying" or self.hurt_t > 0:
            key = "hurt"
        elif self.attack_t > 0:
            key = "attack" if self.on_ground else "attack_air"
        elif not self.on_ground:
            key = "jump" if self.vy < 0 else "fall"
        elif abs(self.vx) > 0.4:
            key = "run%d" % (int(self.run_phase / 7) % 4)
        else:
            key = "idle%d" % ((self.frame_no // 12) % 2)
        return art.hero[key][0 if self.facing > 0 else 1]

    def render(self) -> np.ndarray:
        art = self.art
        cam = int(self.cam)
        o = (cam // 10) % 512
        f = self.layers[0][:, o:o + SCREEN_W].copy()
        for lay, k in ((self.layers[1], 0.3), (self.layers[2], 0.6)):
            o = int(cam * k) % 512
            v = lay[:, o:o + SCREEN_W]
            np.copyto(f, v, where=v != TP)
        v = self.fg[:, cam:cam + SCREEN_W]
        np.copyto(f, v, where=v != TP)
        mf = art.mote[(self.frame_no // 3) % 4]
        for mx, my in self.motes:
            if cam - 8 < mx < cam + SCREEN_W:
                self._blit(f, mf, int(mx) - cam, int(my))
        for e in self.enemies:
            if not e.active:
                continue
            if e.kind == THORNLING:
                spr = art.thornling[(e.t // 4) % 2]
                spr = spr if e.vx < 0 else spr[:, ::-1]
            elif e.kind == WISP:
                spr = art.wisp[(e.t // 3) % 2]
            else:
                spr = art.bat[(e.t // 3) % 2]
            if e.flash:
                spr = art.flash(spr)
            self._blit(f, spr, int(e.x) - cam, int(e.y))
        if not (self.mode == "dying" and self.pit_death):
            if not (self.mode == "won" and self.px + PW / 2 > self.goal_x + 10):
                self._blit(f, self._hero_sprite(), int(self.px) - SPR_DX - cam, int(self.py) - SPR_DY)
        if self.attack_t >= ATTACK_FRAMES - 4 and self.mode == "play":
            sl = art.slash[0 if self.facing > 0 else 1]
            sw = sl.shape[1]
            sx = int(self.px) + PW if self.facing > 0 else int(self.px) - sw
            self._blit(f, sl, sx - cam, int(self.py) - SPR_DY)
        for x, y, t in self.puffs:
            self._blit(f, art.puff[min(t // 2, 2)], int(x) - cam, int(y))
        for i in range(MAX_HP):                                          # HUD
            self._blit(f, art.heart if i < self.hp else art.heart_empty, 4 + i * 11, 4)
        self._blit(f, art.mote[1], SCREEN_W - 26, 3)
        n = self.motes_total
        self._text(f, [n // 100, (n // 10) % 10, n % 10], SCREEN_W - 16, 5)
        fade = 0
        if self.mode == "fadein":
            fade = 16 * self.mode_t // FADE_FRAMES
        elif self.mode in ("dying", "won") and self.mode_t < FADE_FRAMES:
            fade = 16 * (FADE_FRAMES - self.mode_t) // FADE_FRAMES
        if fade:
            f[BAYER < fade] = art.black
        return f


class ScriptedPlayer:
    """Exploration policy for data collection: mostly tries to beat the level (jumping gaps,
    slashing enemies), mixed with random persistent actions so the world model sees every
    action in every situation."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.deaths = -1
        self.mode, self.timer, self.cur, self.rep, self.hold = "run", 0, 0, 0, 0
        self.skill = 0.8

    def act(self, g: Game) -> int:
        rng = self.rng
        if g.deaths != self.deaths:
            self.deaths = g.deaths
            self.skill = rng.uniform(0.6, 0.99)
        if self.timer <= 0:
            m = rng.random()
            if m < 0.60:
                self.mode, self.timer = "run", int(rng.integers(20, 120))
            elif m < 0.80:
                self.mode, self.timer = "random", int(rng.integers(10, 50))
            elif m < 0.88:
                self.mode, self.timer = "idle", int(rng.integers(5, 30))
            elif m < 0.94:
                self.mode, self.timer = "left", int(rng.integers(5, 25))
            else:
                self.mode, self.timer = "fight", int(rng.integers(10, 40))
        self.timer -= 1
        if self.mode == "random":
            if self.rep <= 0:
                self.cur, self.rep = int(rng.integers(N_ACTIONS)), int(rng.integers(1, 12))
            self.rep -= 1
            return self.cur
        if self.mode == "idle":
            return encode_action(0, rng.random() < 0.05, rng.random() < 0.08)
        d = -1 if self.mode == "left" else (0 if self.mode == "fight" and rng.random() < 0.5 else 1)
        atk = self._enemy_ahead(g, 40) and rng.random() < 0.5 + 0.4 * self.skill
        atk = atk or rng.random() < (0.25 if self.mode == "fight" else 0.03)
        if self.hold > 0:
            self.hold -= 1
            return encode_action(d, True, atk)
        jump = False
        if g.mode == "play" and g.on_ground and d >= 0:
            if self._should_jump(g):
                if rng.random() < self.skill:
                    self.hold = int(rng.integers(8, 16))
                    jump = True
                elif rng.random() < 0.5:
                    self.hold, jump = int(rng.integers(1, 6)), True
            elif rng.random() < 0.03:
                self.hold, jump = int(rng.integers(2, 12)), True
        if self.mode == "run" and not jump and rng.random() < 0.04:
            d = 0
        return encode_action(d, jump, atk)

    @staticmethod
    def _enemy_ahead(g: Game, dist):
        fx = g.px + PW / 2
        for e in g.enemies:
            if e.active and 0 < (e.x + e.w / 2 - fx) * g.facing < dist and abs(e.y + e.h / 2 - g.py - PH / 2) < 20:
                return True
        return False

    def _should_jump(self, g: Game) -> bool:
        fx, feet = g.px + PW, g.py + PH
        rf = int((feet - 1) // TILE)
        for dx in (2, 8, 14):
            c = int((fx + dx) // TILE)
            if g.solid(rf, c) or g.solid(rf - 1, c):
                return True
            if 0 <= c < g.W and g.grid[rf, c] == SPIKES:
                return True
        rb = int(feet // TILE)
        for dx in (4, 14):
            c = int((fx + dx) // TILE)
            if not any(g.solid(r, c) for r in range(rb, ROWS)):
                return True
        if self._enemy_ahead(g, 36) and self.rng.random() < 0.3:
            return True
        c = int((g.px + PW / 2) // TILE)
        r_head = int(g.py // TILE)
        if any(0 <= r < ROWS and 0 <= c < g.W and g.grid[r, c] == LEDGE for r in range(max(r_head - 2, 0), r_head)):
            return self.rng.random() < 0.15
        return False
