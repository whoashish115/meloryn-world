# Meloryn — a neural world model of an original platformer

Meloryn is a small original 2D platformer (heroine **Lumi**; eight worlds: meadow, night, forest, stone, desert, snow,
space and a violet castle with the final boss) built for one purpose: to teach a neural network to *be* the game.
After training, `play/play_wm.py` lets you play a level where **every frame is dreamed by the model**
from your keyboard input — no game engine involved.

| | |
| --- | --- |
| ![Meadow](docs/examples/meadow.gif) | ![Forest](docs/examples/forest.gif) |
| ![Space](docs/examples/space.gif) | ![Castle](docs/examples/castle.gif) |

In each clip the real game is on the left and the model's dream of the same buttons on the right: the best of six
4-second tries per world, made by `play/space_clips.py` (pixels right: meadow 95.6%, forest 90.2%, space 98.7%,
castle 98.9%).

```
game/          the real game (numpy, headless, about 3,400 frames/s on one CPU core) + scripted player
wm/            the world model: tokenizer, diffusion transformer, training, evaluation
runpod.ps1     train on one rented H100 (RunPod)    runpod/   what runs on the pod (training, live view)
play/          play_game.py: the real game · play_wm.py: the dream in a window (any NVIDIA GPU)
               serve_wm.py: the dream in a browser, with the themed page in play/dream/
               hf_space.py: the Hugging Face Space (real game next to the dream)
previews/      art previews
```

The project website lives in `..\meloryn-site` (Next.js; `npm run dev` there).

## How it works

1. **Data, for free and forever.** CPU workers run the real game, half with a scripted player
   (runs, jumps gaps, slashes monsters) and half with one that plays like a person, and stream 256x144 frames +
   actions straight into training. Nothing is stored or downloaded; the model never sees the same
   clip twice.
2. **Frame tokenizer** (`wm/vae.py`, 1.7M params). Compresses a 256x144 frame to an 8x36x64 latent. Its decoder predicts a
   *palette color per pixel*, so decoded frames stay crisp pixel art. Rare colors count more in the loss: Lumi is 0.5% of
   the picture. 252 colors. After a short training of only the decoder (`wm/finedec.py`): 99.97% of all pixels, 99.75% of
   Lumi's.
3. **Dynamics model** (`wm/dit.py`, ~180M params, 12 layers). A diffusion transformer over the latest latent frames
   (15 in the coarse phase, 31 in the final fine one): spatial attention inside each frame, causal attention across time,
   conditioned on your action. It draws one new frame at a time. Trained with flow matching and diffusion-forcing-style per-frame
   noise so long dreams stay stable. The loss counts Lumi, monsters and other small things more, at the places
   where they were one frame earlier (weighting where they turn out to be would teach that rare things are common).
4. **Real-time play** (`wm/fast.py`). Past frames are cached, and the whole frame (denoising + decoding) is
   recorded once as a CUDA graph and replayed, so Python does not slow it down.

## Two phases, one 180M model

1. **Coarse** (`base`): one token per 16x16 pixels, 15 frames (0.75 s) of memory. Learns physics and controls cheaply and is
   the fast version.
2. **Fine** (`sharp`): the same weights grown to one token per 8x8 pixels (`wm/grow.py`) with 31 frames (1.55 s) of memory;
   Lumi's 24-frame invulnerability fits inside it.

Frames per second on an **RTX 3050 (6 GB)**, decoding included, measured with untrained weights (speed does not depend on
the weights; the fine model was measured with 16 frames of memory). The real game runs at 20.

| Model | 4 steps | 2 steps | 1 step |
| --- | --- | --- | --- |
| `base` (coarse) | **20** | **31** | 43 |
| `sharp` (fine) | 7 | 11 | 17 |

Measure any GPU: `python -m wm.evaluate --speed`. How many steps look right is only known after training; the evaluation
reports it (`hero_acc_4@1steps`, `@2steps`, `@4steps`).

## Results (final, 27 Nov 2026)

Trained online on one rented GPU: about 38 H100-equivalent hours in all (about $110 at RunPod's $2.89 per H100-hour), 29 of them
(about $84) on the world model: the coarse phase
to step 47,445, then the fine phase to step 183,057 (about 47 million frames). From `runs/*/eval/report.json`; drawing with 1 step unless noted.

| | Coarse (`base`) | Fine (`sharp`, final) |
| --- | --- | --- |
| Validation loss | 0.0416 | **0.0270** |
| Pixels right, 1 / 8 / 32 frames ahead | 99.85% / 98.5% / 91.3% | 99.76% / **99.0%** / 87.4% |
| Lumi drawn right, 1 / 4 frames ahead | 93.2% / 78.5% | **99.6% / 99.1%** |
| Reacts to keys like the real game, move / jump (1.0 = the same) | 1.00 / 4.30 | **0.99 / 1.14** |
| Events seen: mote / heart lost / death | 25% / 13% / 75% | **88% / 88% / 100%** |
| Picture intact after 20 s of free play | 98.2% | **99.8%** |

**Play setting: 2 drawing steps** (`ctx_t` 0.04), the default everywhere. With 1 step every new part of the world is the
model's average guess, so after a few seconds of play the road is empty: measured over 20 s of free play against the
real game under the same keys, 1 step drew 0.25 motes per picture and no new monsters (real game 5.3), 2 steps 6.3 with
flowers and monsters coming as in the game, 3 steps 4.1 but its floor broke up after 20 s. Mixing 1- and 2-step frames
did not help (0.25). On an RTX 3050 the player runs at 15.2 / 10.5 / 7.9 frames/s with 1 / 2 / 3 steps (the game: 20).

Weak points: 32 frames (1.6 s) ahead it drifts to 87%, beyond what fits in its memory; in free play with 2 drawing steps it
draws heart pick-ups about half as often as the real game (0.14 against 0.29 per picture); the score counter can drift. No further training is planned: the last hourly
tests had flattened.

## How it was trained

Online, on one rented GPU, in about 38 H100-equivalent hours (about $110 at RunPod's $2.89 per H100-hour): the tokenizer first, then the coarse model, then the fine
model grown from it for most of the time, ending with a learning-rate cool-down, then evaluation and a verified backup to
a private Hugging Face repo. From a few hours into each phase, 30% of the steps start from the model's own dreamed frames, so
errors do not pile up in play (`dream_history`); the hourly benchmark measures it (`long_test`: 8 s of free play).
The RunPod scripts below run the same pipeline on one H100.

## Training on RunPod (one H100)

`runpod.ps1` does everything from this PC (run it with no options for the full list). The pod trains on its own: it
resumes after a crash, backs up to a private Hugging Face repo every 2 h, logs to Weights & Biases, and with `-AutoKill`
deletes itself once the final backup is verified, which is what stops the billing.

```powershell
.\runpod.ps1 -Login                  # paste the RunPod, W&B and Hugging Face keys (hidden, encrypted for your Windows user)
.\runpod.ps1 -Check                  # H100 prices and availability, anything running (free)
.\runpod.ps1 -Create                 # billing starts; tries H100 SXM, then PCIe, then NVL
.\runpod.ps1 -Train -AutoKill        # add -FromHub to continue the run saved on Hugging Face
.\runpod.ps1 -Live                   # live log: loss, tests, GPU, hours and dollars (Ctrl+C closes it; training goes on)
.\runpod.ps1 -Status
.\runpod.ps1 -Destroy                # only if it did not delete itself
```

What it does on the pod (`runpod/run.sh`, kept going by `runpod/keep.sh`): installs the few Python packages the RunPod
PyTorch image lacks, checks the GPU, trains the tokenizer (~1 h, more if Lumi is below 97.5%), times eager against
compiled training and finds the largest batch that fits, trains the coarse model, grows it to the fine one for most of the
time (`-HoursFine`, default 80% of the budget), evaluates both, backs up and with `-AutoKill` deletes the pod. Everything
is on the pod's volume (`/workspace`), so a restart of the pod loses nothing; `-Train` starts the loop again and it
resumes from the last checkpoint.

Budget: `-BudgetHours` (default 24) and optionally `-MaxDollars`. RunPod's listed prices on 25 Nov 2026: H100 SXM $4.39/h,
PCIe $2.89/h (Secure Cloud; Community is cheaper and `-Cloud COMMUNITY` uses it), so 24 h is about $70 to $105. `-Check`
shows today's prices. The fine model needed 88 GB at batch 8 in the original run; on an 80 GB H100 the batch is halved
automatically until it fits.

**Not yet tested on a real pod** (it needs a RunPod key and costs money): the steps on the pod are the ones that completed
the original training run. Run `-Create` and `-Train`, then watch the first hour with `-Live`.

## Runbook

**What has been tested:** the game; the tokenizer, world model, resume and evaluation scripts on CPU with tiny settings;
on an RTX 3050 the tokenizer, the 180M training step, saving, the real-time player and the browser play server with the
final model; and on the training GPU the whole training pipeline, W&B, the backups and the self-delete. **What has not:**
`runpod.ps1` on a real pod.

### 0. Once, on your PC

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

### 1. Train

See "Training on RunPod" above. Training on any other Linux machine with an NVIDIA GPU works the same way:
`bash runpod/run.sh` from the project folder (set `BUDGET_H` and the other values at its top as environment variables).

### 2. Play it

**On your PC** (RTX 3050 or any NVIDIA GPU). Install the CUDA build of PyTorch (command from pytorch.org), then:

```powershell
python play\play_wm.py --model runs\play\ema_fp16.pt --vae runs\play\vae.pt --compare     # left: real game, right: the dream
python play\play_wm.py --model runs\play\ema_fp16.pt --vae runs\play\vae.pt --steps 1     # faster, but the world empties out
```

**In a browser, with the model on this PC or any GPU machine** (the themed page in `play/dream/`):

```powershell
python play\serve_wm.py --model runs\play\ema_fp16.pt --vae runs\play\vae.pt              # open the link it prints
```

On a rented machine add `--host 0.0.0.0` and set `WM_PLAY_KEY`. One player per GPU; the key is always required.

## Publishing and tracking

Nothing here uploads anything unless you run it with your own login. Log in yourself; never put a key in a file.

**Weights & Biases:** `runpod.ps1 -Login` stores your key and `-Train` passes it to the pod, where one run continues
across restarts. No code, git or machine details are sent. Use a key you can revoke.

**Hugging Face** (`.\.venv\Scripts\hf auth login` once). The model repo holds the weights, the evaluation reports,
sample GIFs and the best clip of every world; the code stays here. Each command only builds a folder in `release/` to
check; add `--push --license <id>` to upload it privately, and `--public` when you are ready:

```powershell
.\.venv\Scripts\python play\space_clips.py                       # once, on a GPU: the best real-vs-dream clips of every world
.\.venv\Scripts\python -m wm.hub model --repo USER/Meloryn-180M --vae runs\play\vae.pt --model runs\play\ema_fp16.pt --report runs\sharp\eval\report.json --samples samples
.\.venv\Scripts\python -m wm.hub space --repo USER/Meloryn --model-repo USER/Meloryn-180M
```

The Space (`play/hf_space.py`) shows the real game next to the model's dream of the same inputs. Try it here first:
`$env:MODEL_DIR = "release\model"; python play\hf_space.py`. On free CPU hardware dreaming is slow. While the model repo
is private, set the Space secret `HF_TOKEN` (a read token) so the Space can load it.

## If something goes wrong

| Problem | Fix |
| --- | --- |
| Out of memory | the pod halves the batch by itself; or pass a smaller `-Batch` / `-BatchFine` to `-Train` |
| `torch.compile` errors | it falls back to eager automatically |
| Pod stopped or restarted | `.\runpod.ps1 -Status`; `-Train` starts the loop again and it resumes (checkpoints every 15 min) |
| "game's colors changed since this tokenizer was trained" | you edited the art: retrain the tokenizer (and the world model) |
| Dream ignores inputs | check `control_ratio` in the eval report; train longer |

## Playing the real game

```powershell
python play\play_game.py
```

Arrows/A-D move · Space/Z/Up jump · X/J slash · B lets the bot play · Esc quits.
