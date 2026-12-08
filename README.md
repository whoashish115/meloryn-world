# Meloryn

A small 2D platformer I made, and a 180M-parameter world model that learned to play it back. Given the last 31 frames
and the button you press, the model draws the next frame, so a whole level can be played inside the network with no
game engine running.

| | |
| --- | --- |
| ![Meadow](docs/examples/meadow.gif) | ![Forest](docs/examples/forest.gif) |
| ![Space](docs/examples/space.gif) | ![Castle](docs/examples/castle.gif) |

Left: the real game. Right: the model's dream of the same button presses. Each clip is the best of six 4-second tries
in its world (pixels right: meadow 95.6%, forest 90.2%, space 98.7%, castle 98.9%).

## Links

- Model weights, evaluation reports and examples: [whoashish115/Meloryn-180M](https://huggingface.co/whoashish115/Meloryn-180M)
- Demo: [Meloryn World](https://huggingface.co/spaces/whoashish115/Meloryn) (Hugging Face Space)
- Everything together: [Meloryn collection](https://huggingface.co/collections/whoashish115/meloryn-6b099479117a4352e659617c)
- Project page: [meloryn-world-site](https://github.com/whoashish115/meloryn-world-site)
- Training curves: the Weights & Biases project `meloryn`

These are private for now.

## Contents

```
game/                 the game: numpy, headless, about 3,400 frames/s on one CPU core, plus the scripted players
wm/                   the world model: tokenizer, diffusion transformer, training, evaluation, fast play, backups
play/                 play_game.py    the real game
                      play_wm.py      the dream in a window
                      serve_wm.py     the dream in a browser (page in play/dream/)
                      hf_space.py     the Hugging Face Space
                      space_clips.py  the example clips
runpod.ps1, runpod/   train on one rented RunPod H100, from your PC
docs/                 the example clips on this page
previews/             art previews
make_site_media.py    pictures and GIFs for the project page
```

## How it works

- **Data.** CPU workers play the real game with a scripted player (half the time it plays more like a person) and
  stream frames and button presses straight into training. Nothing is stored, and no clip is seen twice.
- **Tokenizer** (`wm/vae.py`, 1.7M parameters). Compresses a 256x144 frame to an 8x36x64 latent. The decoder picks one
  of the game's 252 palette colours for every pixel, so the output is always exact pixel art.
- **World model** (`wm/dit.py`, 180M parameters). A 12-layer diffusion transformer of width 768: attention within each
  frame, causal attention across frames, and the button pressed fed into every layer. Trained with flow matching, every
  frame at its own noise level (diffusion forcing). Cells that held Lumi, a monster or a mote one frame earlier count
  nine times in the loss.
- **Two phases, one model.** Coarse (`base`): one token per 16x16 pixels and 15 frames of memory, to step 47,445. Then
  grown (`wm/grow.py`) to fine (`sharp`): one token per 8x8 pixels and 31 frames (1.55 s), to step 183,057. From 7 h
  into the coarse phase and 5 h into the fine one, 30% of the steps started from the model's own frames, so errors pile
  up less in play.
- **Play** (`wm/fast.py`). Past frames are cached; each new frame (2 denoising steps and the decoder) runs as one
  replayed CUDA graph.

## Results

Final checkpoints, measured with `python -m wm.evaluate` (the reports are in the model repo's `eval/`).

| | Coarse (`base`) | Final (`sharp`) |
| --- | ---: | ---: |
| Validation loss | 0.0416 | **0.0270** |
| Pixels right, 1 / 8 / 32 frames ahead | 99.85 / 98.5 / 91.3% | 99.76 / **99.0** / 87.4% |
| Lumi drawn right, 1 / 4 frames ahead | 93.2 / 78.5% | **99.6 / 99.1%** |
| Reacts to move / jump like the game (1.0 = the same) | 1.00 / 4.30 | **0.99 / 1.14** |
| Events drawn: mote / heart lost / death | 25 / 13 / 75% | **88 / 88 / 100%** |
| Picture intact after 20 s of free play | 98.2% | **99.8%** |

Training took about 38 H100-equivalent hours in all (about $110 at RunPod's $2.89 per H100-hour), 29 of them (about
$84) on the world model, over 95 million frames.

Drawing steps, over 20 s of free play against the real game with the same keys, on an RTX 3050:

| Steps | Motes per picture (real game 5.3) | The world | Frames/s |
| --- | ---: | --- | ---: |
| 1 | 0.25 | an empty road after a few seconds | 15.2 |
| **2 (default)** | **6.3** | flowers, monsters and motes keep coming | **10.5** |
| 3 | 4.1 | busy, but the floor broke up after 20 s | 7.9 |

Limits: the memory is 1.55 s, so 32 frames ahead it drifts (87.4% of pixels right) and scrolling back can show a
different level. With 2 steps it draws heart pick-ups about half as often as the game (0.14 against 0.29 per picture),
and the score counter can drift.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

For GPU play, install the CUDA build of PyTorch (the command is on pytorch.org).

## Play

```powershell
python play\play_game.py                                          # the real game
python play\play_wm.py --repo whoashish115/Meloryn-180M           # the dream in a window
python play\play_wm.py --repo whoashish115/Meloryn-180M --compare # real game on the left, dream on the right
python play\serve_wm.py --repo whoashish115/Meloryn-180M          # the dream in a browser: open the printed link
```

With local weights use `--model runs\play\ema_fp16.pt --vae runs\play\vae.pt` instead of `--repo`. Other options:
`--steps` (drawing steps, default 2), `--seed` (level), `--scale` (window size). To reach `serve_wm.py` from another
machine add `--host 0.0.0.0`; a play key is always required (`--key` or `WM_PLAY_KEY`), and one GPU serves one player.

Controls: arrows or A/D move, Space/Z/Up jump, X/J slash, R starts a new dream, Esc quits. In the real game, B lets
the bot play.

## Train

Everything on one RunPod H100, run from your PC (`.\runpod.ps1` with no options lists them all):

```powershell
.\runpod.ps1 -Login             # RunPod, W&B and Hugging Face keys, stored encrypted for your Windows user
.\runpod.ps1 -Check             # H100 prices and availability, and anything still running
.\runpod.ps1 -Create            # billing starts
.\runpod.ps1 -Train -AutoKill   # -FromHub continues a run saved on Hugging Face
.\runpod.ps1 -Live              # loss, tests, GPU, hours and dollars; Ctrl+C closes the view, training goes on
.\runpod.ps1 -Status
.\runpod.ps1 -Destroy           # only if the pod did not delete itself
```

On the pod (`runpod/run.sh`, kept alive by `runpod/keep.sh`): the tokenizer trains first (about 1 h, longer until
Lumi is drawn 97.5% right), then the largest batch that fits is found, the coarse phase runs, and the fine phase gets
80% of the budget (`-HoursFine`). Both are evaluated, backed up to a private Hugging Face repo and, with `-AutoKill`,
the pod deletes itself. It resumes after any crash: checkpoints every 15 min, backups every 2 h, logs to Weights &
Biases. Budget: `-BudgetHours` (default 24) and optionally `-MaxDollars`; `-Cloud COMMUNITY` is cheaper. These
scripts have not yet run on a real pod.

On any other Linux machine with an NVIDIA GPU: `bash runpod/run.sh` from the project folder (the settings at its top
can be set as environment variables).

## Evaluate

```powershell
python -m wm.evaluate --model runs\play\ema_fp16.pt --vae runs\play\vae.pt --out runs\play\eval
```

## Publish

Uploads happen only with your own login (`hf auth login`), and everything stays private unless you add `--public`.

```powershell
python play\space_clips.py      # on a GPU: the best real-vs-dream clip of every world
python -m wm.hub model --repo USER/Meloryn-180M --vae runs\play\vae.pt --model runs\play\ema_fp16.pt --report runs\sharp\eval\report.json --samples runs\sharp\eval --push --license apache-2.0
python -m wm.hub space --repo USER/Meloryn --model-repo USER/Meloryn-180M --push --license apache-2.0
```

Try the Space here first: `$env:MODEL_DIR = "release\model"; python play\hf_space.py`. While the model repo is
private, the Space needs a read token as its secret `HF_TOKEN`.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| Out of memory | the pod halves the batch by itself, or pass a smaller `-Batch` / `-BatchFine` to `-Train` |
| `torch.compile` errors | it falls back to eager by itself |
| Pod stopped or restarted | `.\runpod.ps1 -Status`, then `-Train`: it resumes from the last checkpoint |
| "game's colors changed since this tokenizer was trained" | the art was edited: retrain the tokenizer and the world model |
| The dream ignores the keys | check `control_ratio` in the evaluation report |

## Citation

```bibtex
@misc{meloryn2026,
  title  = {Meloryn: a platformer dreamed by a neural network},
  author = {Ashish Kumar},
  year   = {2026},
  note   = {Personal project},
  url    = {https://github.com/whoashish115/meloryn-world}
}
```
