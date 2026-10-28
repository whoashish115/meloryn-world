"""Lumi, the heroine: a small, simple, original chibi girl (12 x 16 px, facing right).

Short white bob with a shine, red flower clip, violet eyes, a small red mouth, plain purple dress,
a black open jacket, a white chain, little hands, a white frilled hem and shoes. Egg-shaped and about one tile tall.
"""

W, H = 12, 16
HITBOX = (2, 2, 8, 14)          # x offset, y offset, width, height inside the sprite

COLORS = dict(
    F=(255, 255, 255),                                           # hair shine
    A=(242, 240, 253), a=(204, 200, 236), Z=(160, 150, 210),     # white hair
    I=(200, 140, 250), J=(104, 54, 172),                         # violet eyes
    S=(128, 86, 190), s=(62, 56, 74),                            # purple dress, black jacket
    O=(250, 248, 255), o=(210, 204, 238),                        # white collar / frills
    R=(236, 58, 100), Q=(168, 30, 70), Y=(255, 214, 110),        # flower, ribbon
    N=(116, 74, 96),                                             # shoes
)

HEAD = [
    "....KKKK....",
    "..KKAAAAKK..",
    ".KAARFFAAAK.",
    "KARYRAAAAAAK",
    "KAARaAAaAAaK",
    "KAaCaCCaCCAK",
    "KACCJJCJJCAK",
    "KACCIWCIWCAK",
    "KAECIICIIEAK",
    ".KACCRRCCAK.",
]
BODY = {                                   # rows 10-15: black open jacket (s) over the purple dress (S), white chain (O)
    "stand": ["..KsOSSOsK..", ".KssSOOSssK.", ".KCsSSSSsCK.", "..KsSSSSsK..", "..KOoOoOoK..", "...NK..KN..."],
    "run_a": ["..KsOSSOsK..", ".KssSOOSssK.", ".KCsSSSSsCK.", "..KsSSSSsK..", "..KOoOoOoK..", ".NK.....KN.."],
    "run_b": ["..KsOSSOsK..", ".KssSOOSssK.", ".KCsSSSSsCK.", "..KsSSSSsK..", "..KOoOoOoK..", "....KNNK...."],
    "jump":  ["..KsOSSOsK..", "KsssSOOSsssK", "KCKsSSSSsKCK", "..KsSSSSsK..", ".KOoOoOoOoK.", "..NK....KN.."],
    "fall":  ["..KsOSSOsK..", ".KssSOOSssK.", ".KCsSSSSsCK.", "..KsSSSSsK..", ".KOoOoOoOoK.", "...N....N..."],
    "attack": ["..KsOSSOsKKK", ".KssSOOSssCK", ".KCsSSSSsKK.", "..KsSSSSsK..", "..KOoOoOoK..", ".NK.....KN.."],
}


def _edit(rows, edits):
    out = [list(r) for r in rows]
    for (r, c), ch in edits.items():
        out[r][c] = ch
    return ["".join(r) for r in out]


_EYES = [(r, c) for r in (7, 8) for c in (4, 5, 7, 8)]


# a small crescent of light in front of her during the attack (12 x 16)
SLASH = [
    "....WW......",
    "......VW....",
    ".......MVW..",
    "........MVW.",
    "........MVW.",
    ".........MVW",
    ".........MVW",
    ".........MVW",
    ".........MVW",
    ".........MVW",
    "........MVW.",
    "........MVW.",
    ".......MVW..",
    "......VW....",
    "....WW......",
    "............",
]
SLASH_BOX = (0, -2, 14, 18)      # attack hitbox relative to the hitbox's front edge: dx, dy, w, h


RUN_LEGS = [".NK.....KN..", "...KNNK.....", "..KN....NK..", ".....KNNK..."]


def frames():
    blink = _edit(HEAD, {rc: "C" for rc in _EYES})
    hurt_edits = {rc: "C" for rc in _EYES}
    hurt_edits.update({(6, c): "C" for c in (4, 5, 7, 8)})
    hurt_edits.update({(6, 4): "K", (7, 5): "K", (8, 4): "K", (6, 8): "K", (7, 7): "K", (8, 8): "K",
                       (9, 5): "K", (9, 6): "K"})
    hurt = _edit(HEAD, hurt_edits)
    run_body = BODY["run_a"][:4]
    hems = ["..KOoOoOoK.."] * 4
    f = {
        "idle0": HEAD + BODY["stand"],
        "idle1": blink + BODY["stand"],
        "jump": HEAD + BODY["jump"],
        "fall": HEAD + BODY["fall"],
        "attack": HEAD + BODY["attack"],
        "attack_air": HEAD + BODY["attack"][:4] + BODY["jump"][4:],
        "hurt": hurt + BODY["fall"],
    }
    for i in range(4):
        f["run%d" % i] = HEAD + run_body + [hems[i], RUN_LEGS[i]]
    for k, v in f.items():
        assert len(v) == H and all(len(r) == W for r in v), (k, [len(r) for r in v])
    return f
