<h1 align="center">Meloryn</h1>

<p align="center">An original 2D platformer, dreamed frame by frame by a 180M-parameter world model.</p>

<p align="center">
  <a href="https://huggingface.co/whoashish115/Meloryn-S-180M">Model</a> ·
  <a href="https://huggingface.co/spaces/whoashish115/Meloryn-World">Space</a> ·
  <a href="https://wandb.ai/whoashish115-base/Meloryn-S-180M">Weights &amp; Biases</a> ·
  <a href="https://github.com/whoashish115/meloryn-world-site">Page</a> ·
  <a href="https://huggingface.co/collections/whoashish115/meloryn-6b099479117a4352e659617c">Collection</a> ·
  <a href="docs/REPORT.md">Report</a>
</p>

<p align="center"><img src="docs/worlds.gif" alt="All eight worlds: the real game above, the model's dream below" width="100%"></p>

<p align="center"><sub>The eight worlds in the final evaluation: the real game above, the model's dream of the same inputs below.</sub></p>

## Table of contents

- [Overview](#overview)
- [Highlights](#highlights)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Training](#training)
- [Evaluation](#evaluation)
- [Architecture](#architecture)
- [Repository structure](#repository-structure)
- [Documentation](#documentation)
- [Citation](#citation)
- [License](#license)

## Overview

Meloryn is an original 2D platformer (heroine Lumi, eight worlds, a final boss) and an action-conditioned world model
trained on it. Given the last 31 frames and the button being pressed, the model generates the next frame. Run in a
loop, a whole level is played inside the network with no game engine running.

## Highlights

- A 180M-parameter diffusion transformer with a 1.7M palette tokenizer that keeps the pixel art exact.
- Trained on 95 million frames generated on the fly by the game itself, with no stored dataset.
- 99.0% of pixels right eight frames ahead, and the heroine drawn correctly 99.6% of the time one frame ahead.
- Plays at about 10 frames per second on an RTX 3050.
- About 38 H100-equivalent hours of training on online cloud GPUs (about $110), with scripts that run the whole pipeline on one RunPod H100.

## Results

Final checkpoints, measured with `python -m wm.evaluate` on fixed held-out clips from all eight worlds.

| Metric | Coarse (`base`) | Final (`sharp`) |
| --- | ---: | ---: |
| Validation loss | 0.0416 | **0.0270** |
| Pixels right, 1 / 8 / 32 frames ahead | 99.85 / 98.5 / 91.3% | 99.76 / **99.0** / 87.4% |
| Lumi drawn right, 1 / 4 frames ahead | 93.2 / 78.5% | **99.6 / 99.1%** |
| Reacts to move / jump like the game (1.0 = the same) | 1.00 / 4.30 | **0.99 / 1.14** |
| Events drawn: mote / heart lost / death | 25 / 13 / 75% | **88 / 88 / 100%** |
| Picture intact after 20 s of free play | 98.2% | **99.8%** |

The drawing-steps study, the metric definitions and the limitations are in the [technical report](docs/REPORT.md).

## Installation

```powershell
git clone https://github.com/whoashish115/meloryn-world
cd meloryn-world
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

For GPU play, install the CUDA build of PyTorch (the command is on pytorch.org).

## Usage

```powershell
python play\play_game.py                                          # the real game
python play\play_wm.py --repo whoashish115/Meloryn-S-180M           # the dream in a window
python play\play_wm.py --repo whoashish115/Meloryn-S-180M --compare # the real game and the dream side by side
python play\serve_wm.py --repo whoashish115/Meloryn-S-180M          # the dream in a browser; open the printed link
```

With local weights, use `--model runs\play\ema_fp16.pt --vae runs\play\vae.pt` instead of `--repo`. Other options:
`--steps` (drawing steps, default 2), `--seed` (level) and `--scale` (window size).

Controls: arrows or A/D move, Space/Z/Up jump, X/J slash, R starts a new dream, Esc quits.

## Training

The whole pipeline runs on one RunPod H100 and is driven from your PC:

```powershell
.\runpod.ps1 -Login             # RunPod, W&B and Hugging Face keys, stored encrypted
.\runpod.ps1 -Create            # billing starts
.\runpod.ps1 -Train -AutoKill   # tokenizer, coarse phase, fine phase, evaluation, backup, then the pod deletes itself
.\runpod.ps1 -Live              # live training log
```

The run resumes after crashes, backs up to a private Hugging Face repo every 2 h and logs to Weights & Biases. On any
other Linux machine with an NVIDIA GPU, run `bash runpod/run.sh`. All options are in the [guide](docs/GUIDE.md).

## Evaluation

```powershell
python -m wm.evaluate --model runs\play\ema_fp16.pt --vae runs\play\vae.pt --out runs\play\eval
```

The report covers pixel accuracy several frames ahead, the heroine's accuracy, the reaction to each key, game events,
long free play and speed at 1, 2 and 4 drawing steps.

## Architecture

<p align="center"><img src="docs/overview.svg" alt="Overview of the Meloryn world model" width="100%"></p>
<p align="center"><em>Figure 1. One frame of play. Reading the key-value cache of the 31 past frames, and given the action and the noise level τ, the ST-DiT turns noise into the next latent in two Euler steps; the decoder draws it on screen. One more pass of the new latent, with a little noise, adds its keys and values to the cache. The encoder is used only at the start of a dream, to fill the cache from real frames.</em></p>

<p align="center"><img src="docs/dit-block.svg" alt="The ST-DiT and one of its blocks" width="85%"></p>
<p align="center"><em>Figure 2. The ST-DiT and one of its 12 blocks. Spatial attention, causal temporal attention and the feedforward layer are each modulated by scale, shift and gate values regressed from the noise level and the action (adaLN-Zero).</em></p>

- **Tokenizer** (`wm/vae.py`): a convolutional autoencoder that maps a 256x144 frame to an 8x36x64 latent and decodes
  one of the game's 252 palette colours per pixel.
- **World model** (`wm/dit.py`): a 12-layer diffusion transformer of width 768 with attention within each frame, causal
  attention across frames and the action fed into every layer.
- **Objective** (`wm/diffusion.py`): rectified flow with a separate noise level for every frame, in the style of
  diffusion forcing.
- **Training** (`wm/train.py`, `wm/grow.py`): a coarse phase with 16x16-pixel tokens and 15 frames of memory, then the
  same weights grown to 8x8-pixel tokens and 31 frames. Part of each phase trains on the model's own frames.
- **Inference** (`wm/fast.py`): cached context and 2 denoising steps per frame, replayed as one CUDA graph.

## Repository structure

```
game/                 the game: numpy, headless, plus the scripted players
wm/                   tokenizer, diffusion transformer, training, evaluation, fast play, backups
play/                 the real game, the dream in a window or a browser, the Hugging Face Space, the example clips
runpod.ps1, runpod/   training on one rented RunPod H100
docs/                 the technical report, the guide and the example clips
previews/             art previews
make_site_media.py    pictures and GIFs for the project page
```

## Documentation

- [Technical report](docs/REPORT.md): environment, data, tokenizer, world model, training, results and limitations.
- [Guide](docs/GUIDE.md): repository structure, playing, training on RunPod, evaluation, publishing and troubleshooting.

## Citation

```bibtex
@misc{meloryn2026,
  title  = {Meloryn: a platformer dreamed by a neural network},
  author = {Ashish Kumar},
  year   = {2026},
  url    = {https://github.com/whoashish115/meloryn-world}
}
```

## License

Released under the [Apache License 2.0](LICENSE): the code, the game, its art and levels, and the model weights on
Hugging Face. All of it is original work made for this project.
