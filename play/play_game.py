"""Play the real Meloryn game (the thing the world model learns to imitate).

    python play/play_game.py
Controls: Left/Right or A/D move, Space/Z/Up jump, X/J attack, B toggles the bot, Esc quits.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # the project folder: game/

import numpy as np
import pygame

from game import Game, ScriptedPlayer, PALETTE, FPS, SCREEN_W, SCREEN_H, encode_action


def keys_to_action(keys) -> int:
    left = keys[pygame.K_LEFT] or keys[pygame.K_a]
    right = keys[pygame.K_RIGHT] or keys[pygame.K_d]
    jump = keys[pygame.K_SPACE] or keys[pygame.K_z] or keys[pygame.K_UP] or keys[pygame.K_w]
    attack = keys[pygame.K_x] or keys[pygame.K_j]
    dx = (1 if right else 0) - (1 if left else 0)
    return encode_action(dx, bool(jump), bool(attack))


def show(win, frame_idx):
    surf = pygame.surfarray.make_surface(PALETTE[frame_idx].transpose(1, 0, 2))
    win.blit(pygame.transform.scale(surf, win.get_size()), (0, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--frames", type=int, default=0, help="quit after N frames (testing)")
    args = ap.parse_args()
    pygame.init()
    win = pygame.display.set_mode((SCREEN_W * args.scale, SCREEN_H * args.scale))
    pygame.display.set_caption("Meloryn (real game)")
    clock = pygame.time.Clock()
    game, bot, autoplay = Game(args.seed), ScriptedPlayer(np.random.default_rng(args.seed)), False
    n = 0
    while not args.frames or n < args.frames:
        n += 1
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                return
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_b:
                autoplay = not autoplay
        a = bot.act(game) if autoplay else keys_to_action(pygame.key.get_pressed())
        game.step(a)
        show(win, game.render())
        pygame.display.flip()
        clock.tick(FPS)


if __name__ == "__main__":
    main()
