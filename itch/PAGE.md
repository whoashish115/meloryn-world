# itch.io page for the dreamed game

**Title:** Meloryn, dreamed
**Short description:** A platformer with no game engine. A neural network dreams every frame from your keys.
**Kind of project:** HTML, viewport 768 x 432, tick "This file will be played in the browser" and "Fullscreen button"
**Genre:** Platformer. **Tags:** pixel-art, cute, experimental, 2d, singleplayer
**Upload:** `meloryn-dream.zip` (from `python make_dream.py`, after training)
**Cover:** `cover-630x500.png` (art from the original game). **Screenshots:** take them from the dream itself, not the original game.

## Page text

There are no levels, no physics and no sprites in here. A small neural network looks at the last few frames and the keys
you are holding, and draws the next frame. It learned from a scripted player in the original Meloryn. It remembers less
than a second, so turn around and the world may have changed behind you.

Needs a browser with WebGPU (Chrome or Edge on a computer with a graphics card). The first load is large (the build prints its size).

**Controls:** arrows or A/D move, Space jump, X slash, R new dream, Esc pause

## Before you publish

- Train and evaluate the model first. Until then there is nothing to publish.
- Upload as a Draft and play it on itch.io on more than one computer.
- itch.io asks whether generative AI was used (code, graphics, text). Answer that truthfully.
- Choose a license. Fonts: Pixelify Sans and Nunito (SIL Open Font License, texts in `fonts/`).
