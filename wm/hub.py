"""Build (and only with --push, upload) the Hugging Face model, dataset and Space.

    python -m wm.hub model   --repo USER/Meloryn-180M --vae vae.pt --model ema_fp16.pt --report runs/sharp/eval/report.json
    python -m wm.hub dataset --repo USER/Meloryn-Clips --clips 200
    python -m wm.hub space   --repo USER/Meloryn      --model-repo USER/Meloryn-180M

Without --push this only writes a folder under release/ for you to look at. With --push the repo is created
PRIVATE unless you add --public, and --license is required. Log in first with: hf auth login
"""
import argparse
import json
import os
import shutil

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _fresh(path):
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)
    return path


def _write(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _copy_code(out):
    for pkg in ("game", "wm"):
        shutil.copytree(os.path.join(ROOT, pkg), os.path.join(out, pkg), ignore=shutil.ignore_patterns("__pycache__"))


# ---- model -----------------------------------------------------------------------------------
CODE = ("game", "wm", "play", "runpod", "runpod.ps1", "requirements.txt")      # everything needed to play and to retrain
ROWS = [  # (report key, what it measures, how to show it)
    ("val_loss", "Validation flow loss ↓", "{:.4f}"),
    ("acc@1", "Pixels right, 1 frame ahead ↑", "pct2"),
    ("acc@8", "Pixels right, 8 frames ahead ↑", "pct"),
    ("acc@32", "Pixels right, 32 frames ahead ↑", "pct"),
    ("hero_acc_1@1steps", "Lumi drawn right, 1 frame ahead ↑", "pct"),
    ("hero_acc_4@1steps", "Lumi drawn right, 4 frames ahead ↑", "pct"),
    ("control_ratio.move", "Reacts to *move* like the game (1.0 = same)", "{:.2f}"),
    ("control_ratio.jump", "Reacts to *jump* like the game (1.0 = same)", "{:.2f}"),
    ("event_mote", "Mote pick-up drawn ↑", "pct0"),
    ("event_heart", "Heart loss drawn ↑", "pct0"),
    ("event_death", "Death and restart drawn ↑", "pct0"),
    ("long_ok_400@1steps", "Picture intact after 20 s of free play ↑", "pct"),
]


def _get(report, key):
    v = report
    for k in key.split("."):
        v = v.get(k) if isinstance(v, dict) else None
    return v


def _fmt(v, how):
    if v is None:
        return "–"
    if how.startswith("pct"):
        d = int(how[3:] or 1)
        return f"{int(100 * v * 10 ** d + 0.5) / 10 ** d:.{d}f}%"         # half up: 12.5% shows as 13%
    return how.format(v)


def results_table(report, base=None):
    if not report:
        return "**Not evaluated.** No evaluation report was supplied when this card was built."
    if base:
        head = "| Metric | Coarse phase | **Final (fine phase)** |\n| --- | ---: | ---: |"
        rows = [f"| {name} | {_fmt(_get(base, k), how)} | **{_fmt(_get(report, k), how)}** |" for k, name, how in ROWS]
    else:
        head = "| Metric | Final |\n| --- | ---: |"
        rows = [f"| {name} | {_fmt(_get(report, k), how)} |" for k, name, how in ROWS]
    return head + "\n" + "\n".join(rows)


def model_card(repo, license_, cfg, n_params, report, base=None, dataset=None, space=None, author=None, gifs=()):
    T, ctx = cfg["T"], cfg["T"] - 1
    tokens = (cfg["lat_h"] // cfg["patch"]) * (cfg["lat_w"] // cfg["patch"])
    name = repo.split("/")[-1]
    links = [f"[Space]({'https://huggingface.co/spaces/' + space})" if space else "",
             f"[Dataset]({'https://huggingface.co/datasets/' + dataset})" if dataset else "",
             "Code: in this repository (`game/`, `wm/`, `play/`, `runpod/`)"]
    teaser = "\n".join(f"![{g}](samples/{g})" for g in gifs[:1])
    meta_data = f"datasets: [{dataset}]\n" if dataset else ""
    bib_author = f"  author = {{{author}}},\n" if author else ""            # no name unless one is given
    return f"""---
license: {license_}
library_name: pytorch
tags: [world-model, diffusion, diffusion-transformer, game, pixel-art, video-prediction, interactive]
pipeline_tag: image-to-video
{meta_data}---

# {name}: a world model that dreams an original 2D platformer

**Meloryn** is an original 2D platformer (heroine Lumi, eight worlds, a final boss) built to be learned, and this is the
{round(n_params, -1):.0f}M-parameter action-conditioned diffusion transformer trained on it. Given the last {ctx} frames
({ctx / 20:.2f} s at 20 fps) and the button being pressed, it draws the next frame. Run it in a loop and the whole game is
played inside the network: no engine, no levels, no physics.

{" · ".join(x for x in links if x)}

{teaser}

## At a glance

| | |
| --- | --- |
| Parameters | {n_params:.1f}M (dynamics, fp16 EMA) + 1.7M (tokenizer) |
| Frames | 256×144, 252-colour palette, 20 fps |
| Actions | 12 = move {{none, left, right}} × jump × slash |
| Memory | {ctx} frames ({ctx / 20:.2f} s) |
| Tokens per frame | {tokens} (one per {256 // (cfg["lat_w"] // cfg["patch"])}×{256 // (cfg["lat_w"] // cfg["patch"])} pixels) |
| Play speed | about 10 frames/s on an RTX 3050 (6 GB) with 2 drawing steps (the game runs at 20) |
| Training | about 38 H100-equivalent hours (about $110 at RunPod's $2.89 per H100-hour), 95M frames in all |

## Results

Final checkpoints, produced by `python -m wm.evaluate` (raw reports in `eval/`). The coarse phase is the same weights
before they were grown to finer tokens and longer memory.

{results_table(report, base)}

**Drawing steps at play time** (20 s of free play against the real game under the same keys, measured on an RTX 3050):

| Steps | Motes per picture (real game 5.3) | What the world looks like | Frames/s |
| --- | ---: | --- | ---: |
| 1 | 0.25 | an empty road after a few seconds | 15.2 |
| **2 (default)** | **6.3** | flowers, monsters and motes keep coming | **10.5** |
| 3 | 4.1 | busiest, but the floor broke up after 20 s | 7.9 |

## Quick start

```bash
git clone https://huggingface.co/{repo} && cd {name}          # weights and code together (git lfs)
pip install -r requirements.txt                                # plus the CUDA build of PyTorch from pytorch.org
python play/play_wm.py --repo .                                # play the dream in a window
python play/play_wm.py --repo . --compare                      # the real game on the left, the dream on the right
python play/serve_wm.py --repo .                               # the same in a browser page; open the printed link
python play/play_game.py                                       # the real game
```

Controls: arrows or A/D move, Space/Z/Up jump, X/J slash, R starts a new dream, Esc quits.

```python
from wm.hub import load_release
vae, model = load_release(".")          # tokenizer and world model, ready for wm.fast.FastStream
```

## What is in this repository

| Path | What it is |
| --- | --- |
| `dynamics.safetensors` | world model weights, fp16 EMA |
| `tokenizer.safetensors` | frame tokenizer (encoder + palette decoder) |
| `config.json` | both configurations |
| `eval/` | the raw evaluation reports of the final and the coarse model |
| `samples/` | real game (top) against the model's dream (bottom) in all eight worlds |
| `game/` | the real game: numpy, headless, about 3,400 frames/s on one CPU core, plus the scripted players |
| `wm/` | tokenizer, diffusion transformer, training, evaluation, fast play |
| `play/` | play in a window, in a browser, or as a Space |
| `runpod.ps1`, `runpod/` | the whole training run on one RunPod H100, start to finish |

## Method

- **Tokenizer** (`wm/vae.py`). A convolutional autoencoder (channels 32-64-128, two 2× downsamplings) maps a frame to an
  8×36×64 latent. The decoder predicts a *palette colour per pixel* (252-way classification), so decoded frames are
  always exact pixel art. Rare colours count more in the loss: Lumi is 0.5% of the picture.
- **Dynamics** (`wm/dit.py`). {cfg["depth"]} transformer blocks of width {cfg["dim"]}: spatial attention inside each frame,
  causal attention across frames with rotary positions, adaLN-Zero conditioning on each frame's noise level and the
  action that produced it.
- **Objective** (`wm/diffusion.py`). Rectified flow with a separate noise level per frame, in the style of diffusion
  forcing: a nearly clean context and noised frames to predict. Actions are dropped 10% of the time. Cells holding Lumi,
  monsters and motes are weighted more, at the place they were one frame earlier.
- **Play** (`wm/fast.py`). Past frames are encoded once and their keys and values kept in a ring buffer; each new frame
  is integrated from noise in 2 Euler steps, and the whole frame (denoising and decoding) is replayed as a CUDA graph.
  Context frames get light noise (t = 0.04).

## Training

Data is generated on the fly: CPU workers run the real game with a scripted player (half the time it plays more like a
person: left as often as right, stops, turns around) and stream frames and actions straight into training. Nothing is
stored, and no recorded human play or third-party footage is used.

Two phases on the same weights: **coarse**, one token per 16×16 pixels and 15 frames of memory, to step 47,445; then the
weights are **grown** (`wm/grow.py`) to one token per 8×8 pixels and 31 frames of memory, and trained to step 183,057
with a learning-rate cool-down. From a few hours into each phase, 30% of the steps start from the model's own dreamed
frames, so errors do not pile up in play. AdamW (β = 0.9, 0.99, weight decay 0.01), bf16, EMA 0.9999; batch 64 × 16
frames (coarse) and 8 × 32 frames (fine). About 38 H100-equivalent hours in all (about $110 at RunPod's $2.89 per H100-hour), 29 of them (about $84) on the world
model.

`runpod.ps1` reproduces the run on one RunPod H100: it creates the pod, trains the tokenizer, both phases and the
evaluation, backs up to a private Hugging Face repo and deletes the pod at the end.

## Evaluation

`wm.evaluate` runs on fixed held-out clips from all eight worlds. *Pixels right k frames ahead*: the model rolls out
with the real actions and every pixel is compared with the real game. *Lumi drawn right*: the same inside the box
around the heroine. *Reacts to keys*: how much a different action changes the dream, divided by how much it changes the
real game from the same state. *Events*: whether a mote pick-up, a lost heart or a death and restart shows up when the
game says it happens. *Picture intact*: the share of a 20-second free-play dream that is still a valid game picture.

## Limitations

- The memory is {ctx} frames ({ctx / 20:.1f} s). Beyond it the dream drifts (87% of pixels right 32 frames ahead), and
  scrolling back can show a different level.
- In free play with 2 drawing steps it draws heart pick-ups about half as often as the real game, and the score
  counter can drift.
- It only models Meloryn, an environment that is simple by design.

## Citation

```bibtex
@misc{{meloryn2026,
  title  = {{Meloryn: a platformer dreamed by a neural network}},
  note   = {{Personal project}},
{bib_author}  year   = {{2026}},
  url    = {{https://huggingface.co/{repo}}}
}}
```

## License

{license_}. The game, its art, the levels, the code and the weights are original work made for this project.
"""


def build_model(out, repo, vae_path, model_path, license_, report_path=None, samples=None, base_report=None,
                dataset=None, space=None, author=None, code=True):
    from safetensors.torch import save_file
    _fresh(out)
    vae = torch.load(vae_path, map_location="cpu")
    ck = torch.load(model_path, map_location="cpu")
    sd = ck.get("ema") or ck["model"]
    save_file({k: v.contiguous().clone() for k, v in vae["state"].items()}, f"{out}/tokenizer.safetensors")
    save_file({k: v.half().contiguous().clone() for k, v in sd.items()}, f"{out}/dynamics.safetensors")
    vcfg = {k: list(v) if isinstance(v, tuple) else v for k, v in vae["config"].items()}
    _write(f"{out}/config.json", json.dumps({"tokenizer": vcfg, "dynamics": ck["config"]}, indent=2))
    report = json.load(open(report_path, encoding="utf-8")) if report_path else None
    base = json.load(open(base_report, encoding="utf-8")) if base_report else None
    os.makedirs(f"{out}/eval")
    for r, nm in ((report, "final"), (base, "coarse")):
        if r:
            _write(f"{out}/eval/{nm}.json", json.dumps({k: v for k, v in r.items() if k != "model"}, indent=2))
    gifs = []
    if samples and os.path.isdir(samples):
        os.makedirs(f"{out}/samples")
        for root, _, files in os.walk(samples):
            for g in sorted(files):
                if g.endswith(".gif") and g not in gifs:
                    shutil.copy(os.path.join(root, g), f"{out}/samples/{g}")
                    gifs.append(g)
        gifs.sort(key=lambda g: g != "worlds.gif")                      # the eight-world picture first
    if code:
        skip = shutil.ignore_patterns("__pycache__", "node_modules", "*.pyc")
        for p in CODE:
            src = os.path.join(ROOT, p)
            (shutil.copytree(src, f"{out}/{p}", ignore=skip) if os.path.isdir(src) else shutil.copy(src, f"{out}/{p}"))
    n = sum(v.numel() for v in sd.values()) / 1e6
    _write(f"{out}/README.md", model_card(repo, license_, ck["config"], n, report, base, dataset, space, author, gifs))
    _write(f"{out}/.gitattributes", "*.safetensors filter=lfs diff=lfs merge=lfs -text\n*.gif filter=lfs diff=lfs merge=lfs -text\n"
           "*.png filter=lfs diff=lfs merge=lfs -text\n*.woff2 filter=lfs diff=lfs merge=lfs -text\n")
    return out


def load_release(folder, device="cpu"):
    """Load (tokenizer, world model) from a downloaded model repo."""
    from safetensors.torch import load_file
    from wm.dit import dit_from_cfg
    from wm.vae import vae_from_ckpt
    with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    vae = vae_from_ckpt({"config": cfg["tokenizer"], "state": load_file(os.path.join(folder, "tokenizer.safetensors"))})
    model = dit_from_cfg(cfg["dynamics"])
    model.load_state_dict({k: v.float() for k, v in load_file(os.path.join(folder, "dynamics.safetensors")).items()})
    return vae.to(device), model.to(device).eval().requires_grad_(False)


def load_play(device, model=None, vae=None, repo=None):
    """(tokenizer, world model) from local files, or from a published model repo (downloads it)."""
    if repo:
        from huggingface_hub import snapshot_download
        v, m = load_release(repo if os.path.isdir(repo) else snapshot_download(repo), device)
        return v.eval().requires_grad_(False), m
    if not (model and vae):
        raise SystemExit("give --model and --vae, or --repo USER/Meloryn-180M")
    from wm.evaluate import load_model
    from wm.vae import vae_from_ckpt
    return vae_from_ckpt(torch.load(vae, map_location="cpu")).to(device), load_model(model, device)


# ---- dataset ---------------------------------------------------------------------------------
def build_dataset(out, license_, clips=200, T=64, seed=4242):
    from game import ACTION_NAMES, PALETTE
    from wm.data import ClipStream
    _fresh(out)
    it, per = iter(ClipStream(T, seed=seed)), 50
    for s in range(0, clips, per):
        fr, ac = zip(*[next(it) for _ in range(min(per, clips - s))])
        np.savez_compressed(f"{out}/clips-{s // per:03d}.npz", frames=torch.stack(fr).numpy(), actions=torch.stack(ac).numpy())
    _write(f"{out}/palette.json", json.dumps(PALETTE.tolist()))
    _write(f"{out}/actions.json", json.dumps(list(ACTION_NAMES)))
    _write(f"{out}/README.md", f"""---
license: {license_}
tags: [game, pixel-art, world-model]
---

# Meloryn gameplay clips

{clips} clips of {T} frames (256x144, 20 fps) from Meloryn, an original 2D platformer, played by a scripted agent.
Each `clips-*.npz` holds `frames` (uint8 palette indices, shape clips x {T} x 144 x 256; colors in `palette.json`) and
`actions` (index into `actions.json`; `actions[t]` is the input that produced frame t).

This is a fixed sample made with seed {seed}. Training does not use these files: it generates fresh clips on the fly.
""")
    return out


# ---- space -----------------------------------------------------------------------------------
def build_space(out, model_repo, license_):
    import gradio
    _fresh(out)
    _copy_code(out)
    shutil.copy(os.path.join(ROOT, "play", "hf_space.py"), f"{out}/app.py")
    shutil.copy(os.path.join(ROOT, "play", "dream", "media", "art", "head.png"), f"{out}/head.png")    # logo and tab icon
    clips = os.path.join(ROOT, "play", "space_clips")                     # made by play/space_clips.py on a GPU
    if os.path.isfile(os.path.join(clips, "clips.json")):
        shutil.copytree(clips, f"{out}/space_clips")
    else:
        print("no play/space_clips yet: the Space will only show the real game until you run play/space_clips.py")
    _write(f"{out}/requirements.txt", "torch>=2.3\nnumpy>=1.26\npillow>=10\nsafetensors\nhuggingface_hub\n")
    _write(f"{out}/README.md", f"""---
title: Meloryn World
emoji: 🌀
colorFrom: indigo
colorTo: indigo
sdk: gradio
sdk_version: {gradio.__version__}
app_file: app.py
license: {license_}
short_description: A platformer dreamed by a neural network
models: [{model_repo}]
---

# Meloryn World

An original 2D platformer, dreamed frame by frame by a 180M-parameter world model. Pick a level and the buttons the
player presses, and the Space shows the real game next to the model's dream of the same inputs.

- **What the model does:** it looks at its last 31 frames (about 1.5 s) and the button being pressed, and draws the next
  frame. No game engine runs while it dreams.
- **Drawing steps:** how many times each frame is refined. 2 keeps the world full; 1 is faster but the road empties out.
- **Speed:** this Space draws the frames in one go after you press Dream. The full player in the model repo runs at
  about 10 frames per second on an RTX 3050.

Weights, code, results and the full write-up: [{model_repo}](https://huggingface.co/{model_repo}).

The dream loads the weights from `{model_repo}` (variable `MODEL_REPO`). While that repo is private, add a read token
as the Space secret `HF_TOKEN`; without weights only the real game is shown.
""")
    _write(f"{out}/model_repo.txt", model_repo)
    return out


def push(kind, folder, repo, public):
    from huggingface_hub import HfApi
    api = HfApi()
    extra = {"space_sdk": "gradio"} if kind == "space" else {}
    api.create_repo(repo, repo_type=kind, private=not public, exist_ok=True, **extra)
    api.upload_folder(folder_path=folder, repo_id=repo, repo_type=kind, commit_message=f"Upload Meloryn {kind}")
    print(f"pushed {kind} to {repo} ({'public' if public else 'private'})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["model", "dataset", "space"])
    ap.add_argument("--repo", required=True, help="USER/name on Hugging Face")
    ap.add_argument("--model-repo", default=None, help="space: the model repo to load")
    ap.add_argument("--vae")
    ap.add_argument("--model")
    ap.add_argument("--report")
    ap.add_argument("--samples", help="folder of real|dream GIFs")
    ap.add_argument("--report-base", help="model: the coarse model's report, shown next to the final one")
    ap.add_argument("--dataset-repo", help="model: the dataset repo to link")
    ap.add_argument("--space-repo", help="model: the Space to link")
    ap.add_argument("--author", help="model: author for the citation")
    ap.add_argument("--clips", type=int, default=200)
    ap.add_argument("--license", default=None, help="e.g. mit, apache-2.0, cc-by-nc-4.0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--push", action="store_true", help="actually upload (private unless --public)")
    ap.add_argument("--public", action="store_true")
    a = ap.parse_args()
    if a.push and not a.license:
        raise SystemExit("--push needs --license (choose how others may use this)")
    lic, out = a.license or "other", a.out or os.path.join(ROOT, "release", a.kind)
    if a.kind == "model":
        if not (a.vae and a.model):
            raise SystemExit("model needs --vae and --model")
        build_model(out, a.repo, a.vae, a.model, lic, a.report, a.samples, a.report_base, a.dataset_repo,
                    a.space_repo, a.author)
    elif a.kind == "dataset":
        build_dataset(out, lic, a.clips)
    else:
        build_space(out, a.model_repo or a.repo, lic)
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs) / 2 ** 20
    print(f"built {a.kind} in {out} ({size:.1f} MB)")
    if a.push:
        push(a.kind, out, a.repo, a.public)
    else:
        print("not uploaded (add --push --license <id> to upload it privately)")


if __name__ == "__main__":
    main()
