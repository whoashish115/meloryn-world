# Meloryn: guide

How to set up, play, train, evaluate and publish. For the method and the results see [REPORT.md](REPORT.md).

## Repository structure

```
game/                 the game: numpy, headless, plus the scripted players
wm/                   the world model: tokenizer, diffusion transformer, training, evaluation, fast play, backups
play/                 play_game.py      the real game
                      play_wm.py        the dream in a window
                      serve_wm.py       the dream in a browser (page in play/dream/)
                      hf_space.py       the Hugging Face Space
                      example_clips.py  the real-vs-dream example clips of every world (the Space and the model card)
                      dream_media.py    the dream page's title art and fonts, drawn from the game
                      site_media.py     the project page's pictures and GIFs, drawn from the game
runpod/               train on one rented RunPod H100, from your PC (runpod.ps1) and on the pod
docs/                 this guide, the report and the example clips
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

For GPU play, install the CUDA build of PyTorch (the command is on pytorch.org).

## Playing

```powershell
python play\play_game.py                                          # the real game
python play\play_wm.py --repo whoashish115/Meloryn-S-180M           # the dream in a window
python play\play_wm.py --repo whoashish115/Meloryn-S-180M --compare # real game on the left, dream on the right
python play\serve_wm.py --repo whoashish115/Meloryn-S-180M          # the dream in a browser: open the printed link
```

With local weights use `--model runs\play\ema_fp16.pt --vae runs\play\vae.pt` instead of `--repo`. Other options:
`--steps` (drawing steps, default 2), `--seed` (level), `--scale` (window size). To reach `serve_wm.py` from another
machine add `--host 0.0.0.0`; a play key is always required (`--key` or `WM_PLAY_KEY`), and one GPU serves one player.

Controls: arrows or A/D move, Space/Z/Up jump, X/J slash, R starts a new dream, Esc quits. In the real game, B lets
the bot play.

## Training on RunPod

Everything on one RunPod H100, run from your PC (`.\runpod\runpod.ps1` with no options lists them all):

```powershell
.\runpod\runpod.ps1 -Login             # RunPod, W&B and Hugging Face keys, stored encrypted for your Windows user
.\runpod\runpod.ps1 -Check             # H100 prices and availability, and anything still running
.\runpod\runpod.ps1 -Create            # billing starts
.\runpod\runpod.ps1 -Train -AutoKill   # -FromHub continues a run saved on Hugging Face
.\runpod\runpod.ps1 -Live              # loss, tests, GPU, hours and dollars; Ctrl+C closes the view, training goes on
.\runpod\runpod.ps1 -Status
.\runpod\runpod.ps1 -Destroy           # only if the pod did not delete itself
```

On the pod (`runpod/run.sh`, kept alive by `runpod/keep.sh`): the tokenizer trains first (about 1 h, longer until
Lumi is drawn 97.5% right), then the largest batch that fits is found, the coarse phase runs, and the fine phase gets
80% of the budget (`-HoursFine`). Both are evaluated, backed up to a private Hugging Face repo and, with `-AutoKill`,
the pod deletes itself. It resumes after any crash: checkpoints every 15 min, backups every 2 h, logs to Weights &
Biases. Budget: `-BudgetHours` (default 24) and optionally `-MaxDollars`; `-Cloud COMMUNITY` is cheaper. These
scripts have not yet run on a real pod.

On any other Linux machine with an NVIDIA GPU: `bash runpod/run.sh` from the project folder (the settings at its top
can be set as environment variables).

## Evaluation

```powershell
python -m wm.evaluate --model runs\play\ema_fp16.pt --vae runs\play\vae.pt --out runs\play\eval
python -m wm.evaluate --speed   # frames per second of each model size on this GPU (untrained weights run at the same speed)
```

The first command writes `report.json` and the eight-world GIF. Every metric and the test protocol are described in the
[report](REPORT.md#full-evaluation).

## Publishing

Uploads happen only with your own login (`hf auth login`), and everything stays private unless you add `--public`.

```powershell
python play\example_clips.py    # on a GPU: the best real-vs-dream clip of every world
python -m wm.hub model --repo USER/Meloryn-S-180M --vae runs\play\vae.pt --model runs\play\ema_fp16.pt --report runs\sharp\eval\report.json --samples runs\sharp\eval --push --license apache-2.0
python -m wm.hub space --repo USER/Meloryn-World --model-repo USER/Meloryn-S-180M --push --license apache-2.0
```

Try the Space here first: `$env:MODEL_DIR = "release\model"; python play\hf_space.py`. While the model repo is
private, the Space needs a read token as its secret `HF_TOKEN`.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| Out of memory | the pod halves the batch by itself, or pass a smaller `-Batch` / `-BatchFine` to `-Train` |
| `torch.compile` errors | it falls back to eager by itself |
| Pod stopped or restarted | `.\runpod\runpod.ps1 -Status`, then `-Train`: it resumes from the last checkpoint |
| "game's colors changed since this tokenizer was trained" | the art was edited: retrain the tokenizer and the world model |
| The dream ignores the keys | check `control_ratio` in the evaluation report |
