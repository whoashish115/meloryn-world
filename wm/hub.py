"""Build (and only with --push, upload) the Hugging Face model (weights, card, examples) and the Space.

    python -m wm.hub model   --repo USER/Meloryn-S-180M --vae vae.pt --model ema_fp16.pt --report runs/sharp/eval/report.json
    python -m wm.hub space   --repo USER/Meloryn-World --model-repo USER/Meloryn-S-180M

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
        return "-"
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


def model_card(repo, license_, cfg, n_params, report, base=None, github=None, space=None, author=None, gifs=(), examples=(),
               wandb=None, site=None, collection=None):
    ctx = cfg["T"] - 1
    tokens = (cfg["lat_h"] // cfg["patch"]) * (cfg["lat_w"] // cfg["patch"])
    code = github or "the Meloryn code repository"
    links = [(name, url) for name, url in (("Space", f"https://huggingface.co/spaces/{space}" if space else None),
                                           ("Weights &amp; Biases", wandb), ("Code", github), ("Page", site),
                                           ("Collection", collection),
                                           ("Report", f"{github}/blob/main/docs/REPORT.md" if github else None)) if url]
    row = " ·\n".join(f'  <a href="{u}">{n}</a>' for n, u in links)
    teaser = next((f"samples/{g}" for g in gifs if g == "worlds.gif"), f"samples/{gifs[0]}" if gifs else "")
    cells = [f"![{w}](examples/{fn})<br>**{w}**" for w, fn in examples]
    rows = ["| " + " | ".join(cells[i:i + 2] + [""] * (2 - len(cells[i:i + 2]))) + " |" for i in range(0, len(cells), 2)]
    gallery = ("## Examples\n\nThe best 4-second clip of each world: the real game on the left, the model's dream of the same "
               "buttons on the right.\n\n| | |\n| --- | --- |\n" + "\n".join(rows) + "\n") if cells else ""
    bib_author = f"  author = {{{author}}},\n" if author else ""            # no name unless one is given
    bib_url = f"  url    = {{{github}}}\n" if github else f"  url    = {{https://huggingface.co/{repo}}}\n"
    return f"""---
license: {license_}
library_name: pytorch
tags: [world-model, diffusion, diffusion-transformer, game, pixel-art, video-prediction, interactive]
pipeline_tag: image-to-video
---

<h1 align="center">{repo.split("/")[-1]}</h1>

<p align="center">An original 2D platformer, dreamed frame by frame by a {round(n_params, -1):.0f}M-parameter world model.</p>

<p align="center">
{row}
</p>

<p align="center"><img src="{teaser}" alt="All eight worlds: the real game above, the model's dream below" width="100%"></p>

<p align="center"><sub>The eight worlds in the final evaluation: the real game above, the model's dream of the same inputs below.</sub></p>

## Overview

An action-conditioned diffusion transformer trained on Meloryn, an original platformer built to be learned. Given the
last {ctx} frames ({ctx / 20:.2f} s at 20 fps) and the button being pressed, it draws the next frame; run in a loop, a whole
level is played inside the network with no game engine. The method, training and evaluation are described in the
[report]({github}/blob/main/docs/REPORT.md).

| | |
| --- | --- |
| Parameters | {n_params:.1f}M world model (fp16 EMA) and a 1.7M tokenizer |
| Frames | 256x144, 252-colour palette, 20 fps, 12 actions |
| Memory | {ctx} frames, {tokens} tokens per frame |
| Speed | about 10 frames/s on an RTX 3050 with 2 drawing steps (the game runs at 20) |
| Training | about 38 H100-equivalent hours on online cloud GPUs (about $110 at $2.89 per H100-hour), 95M frames |

## Results

Final checkpoints, measured with `wm.evaluate`; the raw reports are in `eval/`.

{results_table(report, base)}

{gallery}
## Usage

```bash
git clone {code} && cd meloryn-world
pip install -r requirements.txt                       # plus the CUDA build of PyTorch
python play/play_wm.py --repo {repo}       # the dream in a window
python play/serve_wm.py --repo {repo}      # the dream in a browser
```

```python
from huggingface_hub import snapshot_download
from wm.hub import load_release          # from the code repository
vae, model = load_release(snapshot_download("{repo}"))
```

## Files

| Path | Contents |
| --- | --- |
| `dynamics.safetensors` | world model weights, fp16 EMA |
| `tokenizer.safetensors` | frame tokenizer |
| `config.json` | both configurations |
| `eval/` | evaluation reports of the final and the coarse model |
| `samples/` | evaluation GIFs |
| `examples/` | the best real-vs-dream clip of each world |

## Limitations

- The memory is {ctx / 20:.2f} s: further ahead the dream drifts (87.4% of pixels right 32 frames ahead), and scrolling back
  can show a different level.
- With 2 drawing steps it draws heart pick-ups about half as often as the game, and the score counter can drift.
- It only models Meloryn.

## Citation

```bibtex
@misc{{meloryn2026,
  title  = {{Meloryn: a platformer dreamed by a neural network}},
{bib_author}  year   = {{2026}},
{bib_url}}}
```

## License

{license_}. The game, its art, the levels, the code and the weights are original work made for this project.
"""


def build_model(out, repo, vae_path, model_path, license_, report_path=None, samples=None, base_report=None,
                github=None, space=None, author=None, examples=None, wandb=None, site=None, collection=None):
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
    shown = []                                                             # the best clip of every world (play/space_clips.py)
    index = os.path.join(examples or "", "clips.json")
    if examples and os.path.isfile(index):
        os.makedirs(f"{out}/examples")
        for c in json.load(open(index, encoding="utf-8")):
            w = c["world"]
            if w not in [x for x, _ in shown]:                             # clips.json lists each world's best first
                shutil.copy(os.path.join(examples, c["file"]), f"{out}/examples/{w.lower()}.gif")
                shown.append((w, f"{w.lower()}.gif"))
    n = sum(v.numel() for v in sd.values()) / 1e6
    _write(f"{out}/README.md", model_card(repo, license_, ck["config"], n, report, base, github, space, author, gifs, shown,
                                                  wandb, site, collection))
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
        raise SystemExit("give --model and --vae, or --repo USER/Meloryn-S-180M")
    from wm.evaluate import load_model
    from wm.vae import vae_from_ckpt
    return vae_from_ckpt(torch.load(vae, map_location="cpu")).to(device), load_model(model, device)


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
emoji: 🪻
colorFrom: indigo
colorTo: indigo
sdk: gradio
sdk_version: {gradio.__version__}
app_file: app.py
license: {license_}
short_description: A platformer dreamed by a neural network
models: [{model_repo}]
---

<h1 align="center">Meloryn World</h1>

<p align="center">An original 2D platformer, dreamed frame by frame by a 180M-parameter world model.</p>

<p align="center">
  <a href="https://huggingface.co/{model_repo}">Model</a> ·
  <a href="https://wandb.ai/whoashish115-base/Meloryn-S-180M">Weights &amp; Biases</a> ·
  <a href="https://github.com/whoashish115/meloryn-world">Code</a> ·
  <a href="https://github.com/whoashish115/meloryn-world-site">Page</a> ·
  <a href="https://huggingface.co/collections/whoashish115/meloryn-6b099479117a4352e659617c">Collection</a>
</p>

The Space opens on the best real-vs-dream clip of a random world; Random world shows another. Dream starts from a real
moment of a level and runs the game and the model on the same buttons, side by side. Drawing steps sets how many times
each frame is refined: 2 keeps the world full, 1 is faster but the road empties out.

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
    ap.add_argument("kind", choices=["model", "space"])
    ap.add_argument("--repo", required=True, help="USER/name on Hugging Face")
    ap.add_argument("--model-repo", default=None, help="space: the model repo to load")
    ap.add_argument("--vae")
    ap.add_argument("--model")
    ap.add_argument("--report")
    ap.add_argument("--samples", help="folder of real|dream GIFs")
    ap.add_argument("--report-base", help="model: the coarse model's report, shown next to the final one")
    ap.add_argument("--github", default="https://github.com/whoashish115/meloryn-world", help="model: where the code lives")
    ap.add_argument("--examples", default=os.path.join(ROOT, "play", "space_clips"), help="model: folder made by play/space_clips.py")
    ap.add_argument("--space-repo", help="model: the Space to link")
    ap.add_argument("--wandb", default="https://wandb.ai/whoashish115-base/Meloryn-S-180M", help="model: the training curves")
    ap.add_argument("--site", default="https://github.com/whoashish115/meloryn-world-site", help="model: the project page")
    ap.add_argument("--collection", default="https://huggingface.co/collections/whoashish115/meloryn-6b099479117a4352e659617c",
                    help="model: the collection")
    ap.add_argument("--author", help="model: author for the citation")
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
        build_model(out, a.repo, a.vae, a.model, lic, a.report, a.samples, a.report_base, a.github,
                    a.space_repo, a.author, a.examples, a.wandb, a.site, a.collection)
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
