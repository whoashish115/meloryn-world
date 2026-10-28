"""Extra looks for the game and for the dream: palette swaps at display time, like in old consoles.

The world model draws palette numbers, not colors. Showing the same numbers with another color table gives a new time of
day or mood without any training. Lumi, the monsters and the HUD use shared colors and never change.
"""
import numpy as np

from game import assets as A

_DAY, _NIGHT = A.THEMES[0], A.THEMES[1]
LOOKS = {
    "day": _DAY,
    "dawn": dict(_DAY, sky0=(120, 132, 220), sky1=(168, 168, 238), sky2=(216, 200, 248), sky3=(255, 232, 226),
                 cloud=(255, 250, 252), cloud2=(246, 226, 238), isle=(188, 184, 240), isle2=(166, 160, 226), hill0=(176, 166, 234), hill1=(140, 130, 214),
                 top0=(255, 252, 255), top1=(240, 228, 248), dt0=(146, 136, 220), dt1=(118, 108, 196), dt2=(92, 82, 168)),
    "sunset": dict(_DAY, sky0=(96, 62, 150), sky1=(168, 84, 168), sky2=(238, 128, 164), sky3=(255, 196, 170),
                   cloud=(255, 226, 222), cloud2=(246, 184, 196), moon=(255, 240, 214), star=(255, 232, 220),
                   isle=(176, 104, 178), isle2=(148, 80, 158), hill0=(152, 82, 160), hill1=(112, 58, 136),
                   top0=(255, 232, 226), top1=(246, 196, 206), dt0=(132, 70, 146), dt1=(104, 52, 124), dt2=(78, 38, 100),
                   st0=(255, 236, 230), st1=(242, 198, 208)),
    "rose": dict(_DAY, sky0=(214, 116, 178), sky1=(238, 156, 206), sky2=(250, 196, 226), sky3=(255, 232, 242),
                 cloud2=(252, 224, 238), isle=(228, 160, 212), isle2=(206, 132, 192), hill0=(214, 138, 198), hill1=(180, 102, 172),
                 top1=(252, 222, 238), dt0=(190, 104, 172), dt1=(160, 80, 148), dt2=(128, 60, 122), st1=(246, 216, 234)),
    "night": _NIGHT,
    "aurora": dict(_NIGHT, sky0=(14, 22, 62), sky1=(24, 52, 104), sky2=(40, 104, 138), sky3=(120, 196, 184),
                   cloud=(86, 132, 176), cloud2=(64, 104, 152), isle=(44, 74, 122), isle2=(34, 58, 102), hill0=(40, 66, 120), hill1=(28, 48, 96),
                   top0=(216, 244, 248), top1=(160, 206, 226), dt0=(56, 78, 144), dt1=(42, 60, 118), dt2=(30, 44, 92)),
}
DAY_LOOKS, NIGHT_LOOKS = ("day", "dawn", "sunset", "rose"), ("night", "aurora")


def palette(day="day", night="night"):
    """(252, 3) uint8 color table: what day levels and night levels are shown as."""
    out = A.PALETTE.copy()
    for theme, look in ((0, day), (1, night)):
        for role, i in ((r, A._theme_idx[theme][r]) for r in A.ROLES):
            out[i] = LOOKS[look][role]
    return out


def cycle(t, period=120.0, order=("dawn", "day", "sunset", "night", "aurora")):
    """Color table after t seconds of a day that passes by itself: every level slides smoothly through `order`."""
    x = (t / period) % 1.0 * len(order)
    i, f = int(x), x - int(x)
    f = min(1.0, max(0.0, (f - 0.6) / 0.4))                    # stay a while, then fade into the next
    a, b = (palette(order[k % len(order)], order[k % len(order)]).astype(np.float32) for k in (i, i + 1))
    return np.round(a + (b - a) * f).astype(np.uint8)
