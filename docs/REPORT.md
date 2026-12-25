# Meloryn: technical report

Meloryn is an original 2D platformer (heroine Lumi, eight worlds, a final boss) and an action-conditioned world model
trained on it: a 180M-parameter diffusion transformer that, given the last 31 frames and the button being pressed,
generates the next frame. Run in a loop, it lets a level be played inside the network with no game engine.

## Examples

Left: the real game. Right: the model's dream of the same button presses. Each clip is the best of six 4-second tries
in its world, made with `play/example_clips.py`.

| | |
| --- | --- |
| ![Meadow](examples/meadow.gif) | ![Forest](examples/forest.gif) |
| ![Space](examples/space.gif) | ![Castle](examples/castle.gif) |

Pixels right: meadow 95.6%, forest 90.2%, space 98.7%, castle 98.9%.

## Environment

Frames are 256x144 pixels in a 252-colour palette at 20 frames per second. There are 12 actions (move none, left or
right, times jump, times slash). Each level is generated from a seed in one of eight worlds (meadow, night, forest,
stone, desert, snow, space, and a castle with the final boss) and is 80 to 125 tiles long. Seven kinds of monster and
the boss live in them. The game is written in numpy, runs headless and produces about 3,400 frames per second on one
CPU core (measured on the development PC).

## Data

CPU workers play the real game with a scripted player and stream frames and button presses straight into training.
Half of the time the player behaves more like a person: it goes left as readily as right, stops, turns around, and
taps or holds jump (on its own the scripted player pressed left only 5% of the time). Each worker runs 16 games and
emits random windows of 16 frames (32 in the fine phase). Nothing is stored, and no clip is seen twice: over both
phases the model saw about 95 million frames.

## Architecture

![How Meloryn dreams a frame](media/meloryn-architecture.png)

*Figure 1. One frame of play. Reading the key-value cache of the 31 past frames, and given the action and the noise level τ, the ST-DiT turns noise into the next latent in two Euler steps; the decoder draws it on screen. One more pass of the new latent, with a little noise, adds its keys and values to the cache. The encoder is used only at the start of a dream, to fill the cache from real frames.*

## Tokenizer

`wm/vae.py`, 1.7M parameters. A convolutional autoencoder (channels 32-64-128, two 2x downsamplings) maps a frame to
an 8x36x64 latent. The decoder predicts one of the 252 palette colours for every pixel, so decoded frames are always
exact pixel art. Rare colours count more in the loss, because Lumi covers only 0.5% of the picture.

## World model

`wm/dit.py`, 180M parameters. A diffusion transformer with 12 blocks of width 768 and 12 heads. Each block applies
spatial attention within a frame, causal attention across frames with rotary positions, and an MLP, all modulated by
adaptive layer norm from the frame's noise level and the action that produced it.

![Inside the ST-DiT](media/meloryn-st-dit-block.png)

*Figure 2. The ST-DiT and one of its 12 blocks. Spatial attention, causal temporal attention and the feedforward layer are each modulated by scale, shift and gate values regressed from the noise level and the action (adaLN-Zero).*

![Spatial and causal temporal attention](attention.svg)

*Figure 3. The two attentions. Spatial attention works within one frame; causal temporal attention links the same position across the frame and earlier frames, so past frames never depend on later ones and can be cached.*

The objective is rectified flow with a separate noise level for every frame, in the style of diffusion forcing: a
nearly clean context (t below 0.1) followed by noised frames that the loss is computed on. Actions are dropped 10% of
the time. Latent cells that held Lumi, a monster or a mote one frame earlier count nine times in the loss.

## Training

Two phases on the same weights:

| Phase | Tokens | Memory | Steps | Batch |
| --- | --- | --- | ---: | --- |
| Coarse (`base`) | one per 16x16 pixels (144 per frame) | 15 frames, 0.75 s | 47,445 | 64 clips of 16 frames |
| Fine (`sharp`) | one per 8x8 pixels (576 per frame) | 31 frames, 1.55 s | 183,057 | 8 clips of 32 frames |

The fine phase starts from the coarse weights, grown with `wm/grow.py`, and ends with a learning-rate cool-down. From
7 h into the coarse phase and 5 h into the fine one, 30% of the steps started from the model's own generated frames,
so errors pile up less in play. AdamW (beta 0.9 and 0.99, weight decay 0.01), bf16, EMA 0.9999, one-thousand-step
warm-up.

Training ran on online cloud GPUs: about 38 H100-equivalent hours in all (about $110 at $2.89 per H100-hour), 29
of them (about $84) on the world model. The curves are in the Weights & Biases project [Meloryn-S-180M](https://wandb.ai/whoashish115-base/Meloryn-S-180M).

## Play

`wm/fast.py`. Each past frame is encoded once and its keys and values are kept in a ring buffer. A new frame is
integrated from noise in 2 Euler steps, and the whole frame, denoising and decoding together, is replayed as one CUDA
graph. Context frames get light noise (t = 0.04).

## Results

Final checkpoints, measured with `python -m wm.evaluate` on fixed held-out clips from all eight worlds. The raw reports
are in the model repo's `eval/`.

| | Coarse (`base`) | Final (`sharp`) |
| --- | ---: | ---: |
| Validation loss | 0.0416 | **0.0270** |
| Pixels right, 1 / 8 / 32 frames ahead | 99.85 / 98.5 / 91.3% | 99.76 / **99.0** / 87.4% |
| Lumi drawn right, 1 / 4 frames ahead | 93.2 / 78.5% | **99.6 / 99.1%** |
| Reacts to move / jump like the game (1.0 = the same) | 1.00 / 4.30 | **0.99 / 1.14** |
| Events drawn: mote / heart lost / death | 25 / 13 / 75% | **88 / 88 / 100%** |
| Picture intact after 20 s of free play | 98.2% | **99.8%** |

*Pixels right* compares every pixel of a rollout under the real actions with the real game. *Lumi drawn right* does
the same inside the box around the heroine. *Reacts* divides how much an action changes the dream by how much it
changes the real game from the same state. *Events drawn* checks that a pickup, a lost heart or a death and restart
appears when the game says it happens. *Picture intact* is the share of a 20-second free-play dream that is still a
valid game picture.

The coarse and the fine model also differ in training length, so their comparison is not a controlled test of token
size alone.

## Drawing steps

Over 20 s of free play against the real game with the same keys, on an RTX 3050:

| Steps | Motes per picture (real game 5.3) | The world | Frames/s |
| --- | ---: | --- | ---: |
| 1 | 0.25 | an empty road after a few seconds | 15.2 |
| **2 (default)** | **6.3** | flowers, monsters and motes keep coming | **10.5** |
| 3 | 4.1 | busy, but the floor broke up after 20 s | 7.9 |

With one step every new part of the world is the model's average guess, and the average of a gap, a monster, a block
and nothing looks like plain ground. Alternating one and two steps did not help (0.25 motes per picture).

This comparison used 2 clips. The automatic 20-second test below uses 8 other clips and, for 2 steps, counted only 0.1
motes per picture against 3.1 in the real game. That figure is noise, not a real difference: motes come in clusters,
so in each clip the count is either 0 or between 10 and 21, and an 8-clip average swings widely from one run to the next.
Rerunning the same 8 clips gave 6.5 motes per picture with the evaluation's sampler and 5.8 with the faster one used for
play (real game 3.1). Both agree with the hands-on 6.3: with 2 steps the model draws somewhat more motes than the game,
not fewer, and the two samplers behave the same.

## Full evaluation

Every metric that `python -m wm.evaluate` reports, for the final checkpoint of each phase. The raw files are
`eval/final.json` and `eval/coarse.json` in the model repo.

### Protocol

| Test | Clips | Setup |
| --- | ---: | --- |
| Validation loss | 8 | fixed held-out clips (seed 4242), flow-matching loss without action dropout |
| Pixel accuracy | 8 | one clip per world; 32 frames rolled out after the context with the real actions, 8 drawing steps |
| Play-mode accuracy | 8 | the same, with the rolling cache used for playing |
| Reaction to keys | 6 | from the same moment, left against right and jump against no jump, 8 frames ahead, 4 steps |
| Lumi accuracy | 8 | pixels inside the box around Lumi, 1 and 4 frames ahead, at 1, 2 and 4 steps |
| Game events | 8 per event | the counter (mote) or the hearts (heart lost, death) match the real game 8 frames after the event, 4 steps |
| Free play | 8 | 20 s (400 frames) on the model's own frames, under keys chosen in another game |
| Speed | 1 | frames per second at batch 1, decoding included, on the evaluation GPU |

### Accuracy by horizon

Share of pixels identical to the real game, k frames after the context.

| k frames ahead | 1 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coarse | 99.85% | 99.27% | 98.48% | 96.57% | 91.34% |
| Final | 99.76% | 98.55% | **98.98%** | 96.25% | 87.37% |
| Coarse, play mode | 99.84% | | 98.59% | | 90.84% |
| Final, play mode | 99.78% | | 97.47% | | 86.80% |

### Lumi accuracy by drawing steps

Pixels right inside the box around Lumi. The tokenizer alone gets 99.67% (coarse run) and 99.80% (final run), the best
the model could reach.

| Steps | Coarse, 1 / 4 frames ahead | Final, 1 / 4 frames ahead |
| ---: | ---: | ---: |
| 1 | 93.23 / 78.52% | **99.61 / 99.09%** |
| 2 | 90.49 / 71.61% | 99.48 / 99.28% |
| 4 | 96.48 / 79.62% | 99.28 / 98.44% |

### Reaction to keys and game events

| | Coarse | Final |
| --- | ---: | ---: |
| Move, dream change divided by real change (1.0 = the same) | 1.00 | 0.99 |
| Jump, dream change divided by real change | 4.30 | 1.14 |
| Mote pick-up drawn | 25% | 88% |
| Heart loss drawn | 13% | 88% |
| Death and restart drawn | 75% | 100% |
| Pixels right in the frame after a death | 95.47% | 98.17% |

### Free play

20 s on the model's own frames. *Lumi on screen* is the share of the last 60 frames where she is clearly visible, next
to the real game under the same keys. *Intact* is the share of pixels that survive a re-encode, measured at 1, 4 and 20 s
(real frames score 99.99%). *ctx* is how uncertain the model treats its own past frames (0.04 is the play setting).

| Model | Steps | ctx | Lumi on screen (real) | Intact at 1 / 4 / 20 s | Hearts per picture (real) | Motes per picture (real) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Coarse | 1 | 0.04 | 97.3% (91.2%) | 99.92 / 99.57 / 98.24% | | |
| Coarse | 2 | 0.04 | 73.8% (91.2%) | 99.92 / 99.84 / 98.55% | | |
| Coarse | 4 | 0.04 | 47.9% (91.2%) | 99.91 / 99.83 / 99.18% | | |
| Final | 1 | 0.04 | 84.8% (90.4%) | 99.77 / 99.82 / 99.81% | 0.000 (0.287) | 2.5 (3.1) |
| Final | 2 | 0.04 | 86.0% (90.4%) | 99.97 / 99.97 / 99.77% | 0.138 (0.287) | 0.1* (3.1) |
| Final | 4 | 0.04 | 96.0% (90.4%) | 99.95 / 99.92 / 99.87% | 0.500 (0.287) | 8.8 (3.1) |
| Final | 2 | 0.10 | 100.0% (90.4%) | 99.97 / 99.96 / 99.92% | 0.125 (0.287) | 7.9 (3.1) |
| Final | 4 | 0.10 | 97.7% (90.4%) | 99.97 / 99.95 / 99.91% | 0.175 (0.287) | 6.4 (3.1) |

The coarse report predates the heart and mote counts. *A rerun of the same clips gave 6.5 (5.8 with the play-time
sampler); the per-clip counts are 0 or 10 to 21, so this column is noisy (see the drawing-steps section).

### Speed

Frames per second at batch 1, decoding included.

| | 1 step | 2 steps | 4 steps |
| --- | ---: | ---: | ---: |
| Coarse, evaluation GPU | 82.9 | 57.0 | 35.0 |
| Final, evaluation GPU | 51.5 | 34.9 | 21.3 |
| Final, RTX 3050 (in the player) | 15.2 | 10.5 | 7.9 at 3 steps |

### Tokenizer

After a short decoder-only training (`wm/finedec.py`), the tokenizer reconstructs 99.97% of all pixels and 99.75% of
Lumi's pixels exactly, with a bit-identical encoder, so the world model did not have to relearn its latents.

## Limitations

- The memory is 1.55 s. Beyond it the dream drifts (87.4% of pixels right 32 frames ahead), and scrolling back can
  show a different level.
- With 2 drawing steps it draws heart pick-ups about half as often as the game (0.14 against 0.29 per picture), and
  the score counter can drift.
- It only models Meloryn, an environment that is simple by design.
