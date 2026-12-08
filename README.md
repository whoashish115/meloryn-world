<h1 align="center">Meloryn</h1>

<p align="center">An original 2D platformer, dreamed frame by frame by a 180M-parameter world model.</p>

<p align="center">
  <a href="https://huggingface.co/whoashish115/Meloryn-180M">Model</a> ·
  <a href="https://huggingface.co/spaces/whoashish115/Meloryn">Space</a> ·
  <a href="https://wandb.ai/whoashish115/meloryn">Weights &amp; Biases</a> ·
  <a href="https://github.com/whoashish115/meloryn-world-site">Project page</a> ·
  <a href="https://huggingface.co/collections/whoashish115/meloryn-6b099479117a4352e659617c">Collection</a> ·
  <a href="docs/REPORT.md">Report</a>
</p>

<p align="center"><img src="docs/worlds.gif" alt="All eight worlds: the real game above, the model's dream below" width="100%"></p>

<p align="center"><sub>The eight worlds in the final evaluation: the real game above, the model's dream of the same inputs below.</sub></p>

## Overview

Meloryn is a small platformer built to be learned, and a world model that plays it back: given the last 31 frames and
the button being pressed, it draws the next frame, with no game engine running. The final model gets 99.0% of pixels
right eight frames ahead, draws the heroine correctly 99.6% of the time one frame ahead, and plays at about 10 frames
per second on an RTX 3050. It trained in about 38 H100-equivalent hours (about $110).

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt                    # plus the CUDA build of PyTorch for GPU play
python play\play_game.py                                          # the real game
python play\play_wm.py --repo whoashish115/Meloryn-180M           # the dream in a window
python play\serve_wm.py --repo whoashish115/Meloryn-180M          # the dream in a browser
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
