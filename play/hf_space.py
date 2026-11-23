"""Hugging Face Space: the real game next to the world model's dream of the same inputs.

Built into a Space folder by `python -m wm.hub space` (it becomes app.py there, next to game/ and wm/).
Try it on this PC first, with a model folder built by `python -m wm.hub model`:
    $env:MODEL_DIR = "release/model"; python play/hf_space.py
"""
import copy
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE if os.path.isdir(os.path.join(HERE, "game")) else os.path.dirname(HERE))

import gradio as gr
import numpy as np
import torch
from PIL import Image

from game import Game, ScriptedPlayer, encode_action, to_rgb

try:                                            # ZeroGPU Spaces
    import spaces
    gpu = spaces.GPU(duration=60)
except Exception:
    def gpu(fn):
        return fn

_repo_file = os.path.join(HERE, "model_repo.txt")
MODEL_REPO = os.environ.get("MODEL_REPO") or (open(_repo_file).read().strip() if os.path.exists(_repo_file) else "")
LOCAL = os.environ.get("MODEL_DIR")             # a local release folder, for testing
_loaded = None

PRESETS = {
    "Run right": lambda t, r: encode_action(1, False, False),
    "Run and jump": lambda t, r: encode_action(1, t % 16 < 8, False),
    "Run and slash": lambda t, r: encode_action(1, False, t % 12 == 0),
    "Walk left": lambda t, r: encode_action(-1, False, False),
    "Random": lambda t, r: int(r.integers(12)),
}


def models():
    """(tokenizer, world model), or None if no weights have been published."""
    global _loaded
    if _loaded is None:
        from wm.hub import load_release
        try:
            if LOCAL:
                folder = LOCAL
            elif MODEL_REPO:
                from huggingface_hub import snapshot_download
                folder = snapshot_download(MODEL_REPO)
            else:
                return None
            _loaded = load_release(folder)
        except Exception as e:
            print(f"no weights available: {type(e).__name__}: {e}")
            return None
    return _loaded


def gif(frames, scale=2):
    path = tempfile.NamedTemporaryFile(suffix=".gif", delete=False).name
    ims = [Image.fromarray(f).resize((f.shape[1] * scale, f.shape[0] * scale), Image.NEAREST) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=50, loop=0)
    return path


def real_game(seed, seconds):
    g, p = Game(int(seed)), ScriptedPlayer(np.random.default_rng(int(seed)))
    frames = []
    for _ in range(10 + int(seconds * 20)):
        g.step(p.act(g))
        frames.append(to_rgb(g.render()))
    return gif(frames[10:])


@gpu
def dream(seed, preset, n_frames, steps):
    m = models()
    if m is None:
        return None, "The world model has not been published yet, so there is nothing to dream with. Try the Real game tab."
    from wm.diffusion import rollout
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vae, model = m[0].to(device), m[1].to(device)
    T, n, rng = model.cfg.T, int(n_frames), np.random.default_rng(int(seed))
    g, bot, prev, ctx, acts = Game(int(seed)), ScriptedPlayer(np.random.default_rng(int(seed))), 0, [], []
    for _ in range(30):
        prev = bot.act(g)
        g.step(prev)
    for _ in range(T - 1):
        ctx.append(g.render())
        acts.append(prev)
        prev = bot.act(g)
        g.step(prev)
    real, todo, g2 = [], [], copy.deepcopy(g)
    for t in range(n):                           # todo[t] is the input that produced real[t]
        real.append(g2.render())
        todo.append(prev)
        prev = PRESETS[preset](t, rng)
        g2.step(prev)
    fr = torch.from_numpy(np.stack(ctx + real))[None].to(device)
    ac = torch.tensor(acts + todo)[None].to(device)
    t0 = time.time()
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        out = rollout(model, vae, fr, ac, n_ctx=T - 1, steps=int(steps))[0, T - 1:].cpu().numpy()
    dt = time.time() - t0
    sep = np.full((144, 4, 3), 255, np.uint8)
    frames = [np.concatenate([to_rgb(a), sep, to_rgb(b)], axis=1) for a, b in zip(real, out)]
    return gif(frames), f"Left: real game. Right: dream. {n} frames in {dt:.1f} s ({n / dt:.2f} frames/s on {device})."


with gr.Blocks(title="Meloryn") as demo:
    gr.Markdown("# Meloryn\nAn original 2D platformer, and a small world model that learns to predict it from your inputs.")
    with gr.Tab("Dream"):
        gr.Markdown("Same starting moment, same inputs: the real game on the left, the model's prediction on the right. On a CPU this is slow.")
        with gr.Row():
            d_seed = gr.Number(1, label="Level seed", precision=0)
            d_preset = gr.Dropdown(list(PRESETS), value="Run and jump", label="Inputs")
            d_n = gr.Slider(1, 32, 8, step=1, label="Frames to dream")
            d_steps = gr.Slider(1, 4, 2, step=1, label="Drawing steps")
        d_btn = gr.Button("Dream", variant="primary")
        d_img, d_msg = gr.Image(label="Real | Dream", type="filepath"), gr.Markdown()
        d_btn.click(dream, [d_seed, d_preset, d_n, d_steps], [d_img, d_msg])
    with gr.Tab("Real game"):
        with gr.Row():
            r_seed, r_sec = gr.Number(1, label="Level seed", precision=0), gr.Slider(1, 10, 4, step=1, label="Seconds")
        r_btn, r_img = gr.Button("Play a clip", variant="primary"), gr.Image(label="Real game (scripted player)", type="filepath")
        r_btn.click(real_game, [r_seed, r_sec], r_img)

if __name__ == "__main__":
    demo.launch()
