"""Hugging Face Space: the real game next to the world model's dream of the same inputs.

Built into a Space folder by `python -m wm.hub space` (it becomes app.py there, next to game/ and wm/).
Try it on this PC first, with a model folder built by `python -m wm.hub model`:
    $env:MODEL_DIR = "release/model"; python play/hf_space.py
"""
import base64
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


# ---- the page: a game screen on top, one line of controls under it, in the violet of the Meloryn site -------------
BRAND = "#5654c4"          # violet, the site's accent
BRAND_LIGHT = "#a39df7"    # the same on dark pages
GRADIENT = "linear-gradient(100deg, #8f89ee 0%, #5654c4 55%, #3b3a8a 100%)"           # light to dark violet
GRADIENT_HOVER = "linear-gradient(100deg, #7c79dd 0%, #4846a8 55%, #2e2d6b 100%)"
VIOLET = gr.themes.Color(c50="#ecebfa", c100="#dddcf6", c200="#c4c2ef", c300="#a39df7", c400="#7c79dd", c500="#5654c4",
                         c600="#4846a8", c700="#3b3a8a", c800="#2e2d6b", c900="#24233a", c950="#1d1c2e", name="meloryn_violet")
_logo = os.path.join(HERE, "head.png")
if not os.path.exists(_logo):                                   # in the repository the art sits next to the page
    _logo = os.path.join(HERE, "dream", "media", "art", "head.png")
LOGO = "data:image/png;base64," + base64.b64encode(open(_logo, "rb").read()).decode() if os.path.exists(_logo) else ""

THEME = gr.themes.Soft(
    primary_hue=VIOLET, secondary_hue=VIOLET, neutral_hue="zinc", text_size=gr.themes.sizes.text_md,
    spacing_size=gr.themes.sizes.spacing_sm,
    font=[gr.themes.GoogleFont("Nunito"), "Segoe UI", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    button_primary_background_fill=GRADIENT, button_primary_background_fill_hover=GRADIENT_HOVER,
    button_primary_background_fill_dark=GRADIENT, button_primary_background_fill_hover_dark=GRADIENT_HOVER,
    button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
    slider_color=BRAND, slider_color_dark=BRAND_LIGHT, checkbox_background_color_selected=BRAND, color_accent=BRAND,
)
HEAD = '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Pixelify+Sans:wght@400..700&display=swap">'
PIXEL = '"Pixelify Sans", monospace'
# the pixel font draws small, so everything set in it is a size larger than the text around it
CSS = f"""
.gradio-container {{max-width: 1040px !important; margin: 0 auto !important}}
.html-container {{padding: 0 !important}}
#mh-top {{display: flex; align-items: center; gap: 14px; margin: 4px 0 2px}}
#mh-top img {{flex: none; width: 48px; height: 45px; image-rendering: pixelated}}
#mh-top h1 {{font-family: {PIXEL}; font-size: 2.6rem; font-weight: 700; line-height: 1; margin: 0; color: {BRAND}}}
.dark #mh-top h1 {{color: {BRAND_LIGHT}}}
#mh-top p {{margin: 3px 0 0; font-size: .95rem; line-height: 1.3; color: var(--body-text-color-subdued)}}
#mh-screen {{border: 3px solid #3b3a8a; border-radius: 14px; overflow: hidden; background: #1d1c2e}}
#mh-screen img {{width: 100%; height: auto; object-fit: contain; image-rendering: pixelated}}
#mh-go, #mh-real {{font-family: {PIXEL}; font-size: 1.25rem; font-weight: 600; min-height: 44px}}
#mh-go {{border: none}}
.mh-status {{margin: 0; font-size: .9rem; line-height: 1.35; color: var(--body-text-color-subdued)}}
.mh-stats {{display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px}}
.mh-stat {{padding: 8px 12px; border: 1px solid var(--border-color-primary); border-radius: 10px; background: var(--background-fill-primary)}}
.mh-stat b {{display: block; font-family: {PIXEL}; font-size: 1.45rem; line-height: 1.15; color: {BRAND}}}
.dark .mh-stat b {{color: {BRAND_LIGHT}}}
.mh-stat span {{font-size: .82rem; line-height: 1.25; color: var(--body-text-color-subdued)}}
button.label-wrap span {{font-family: {PIXEL}; font-size: 1.1rem}}
#mh-about, #mh-about p, #mh-about li {{font-size: 14px !important; line-height: 1.5 !important}}
#mh-about p {{margin: 0 0 6px !important}}
label span, .block-info, .block-title {{font-size: 13px}}
@media (max-width: 720px) {{
  .mh-stats {{grid-template-columns: repeat(2, minmax(0, 1fr))}}
  #mh-top h1 {{font-size: 2.2rem}}
}}
"""
# light or dark from the device, and it switches live with it (Hugging Face would otherwise pass its own site theme)
FOLLOW_DEVICE_THEME = """
() => {
  const dark = window.matchMedia("(prefers-color-scheme: dark)");
  const apply = () => document.body.classList.toggle("dark", dark.matches);
  apply();
  dark.addEventListener("change", apply);
}
"""
STATS = [("180M", "parameters, one diffusion transformer"), ("31 frames", "of memory, about 1.5 s"),
         ("99.6%", "Lumi drawn right one frame ahead"), ("99.0%", "pixels right eight frames ahead")]
ABOUT = """
Meloryn is an original 2D platformer (heroine Lumi, eight worlds) and a world model that learned to *be* the game:
given its last 31 frames and the buttons being pressed, it draws the next frame. No game engine runs while it dreams.

**Dream** starts from a real moment of a level, gives the same inputs to the game and to the model, and shows both side
by side: the real game on the left, the dream on the right. **Drawing steps** is how many times the model refines each
frame: 2 keeps the world full, 1 is faster but the road empties out. In the full player on a graphics card it runs at
about 10 frames per second; here the frames are drawn in one go after you press the button.
"""


def status(text):
    return f"<p class='mh-status'>{text}</p>"


def on_dream(seed, preset, n_frames, steps):
    pic, text = dream(seed, preset, n_frames, int(steps))
    return pic, status(text)


def on_real(seed):
    return real_game(seed, 4), status("The real game: 4 seconds of the scripted player that made the training data.")


with gr.Blocks(title="Meloryn", fill_width=True) as demo:
    gr.HTML(f"<div id='mh-top'>{f'<img src={chr(39)}{LOGO}{chr(39)} alt={chr(39)}{chr(39)}>' if LOGO else ''}<div><h1>Meloryn</h1>"
            "<p>An original 2D platformer, dreamed frame by frame by a world model from your inputs.</p></div></div>")
    screen = gr.Image(type="filepath", show_label=False, elem_id="mh-screen", interactive=False)
    now = gr.HTML(status("Loading a clip of the real game…"))
    with gr.Row(equal_height=True):                    # every setting on one line; it wraps on narrow screens
        seed = gr.Number(1, label="Level", precision=0, minimum=0, min_width=90, scale=1)
        preset = gr.Dropdown(list(PRESETS), value="Run and jump", label="Inputs", min_width=150, scale=2)
        n_frames = gr.Slider(1, 32, 8, step=1, label="Frames to dream", min_width=180, scale=3)
        steps = gr.Dropdown([1, 2, 3, 4], value=2, label="Drawing steps", min_width=110, scale=1)
    with gr.Row():
        go = gr.Button("Dream", elem_id="mh-go", variant="primary", scale=3, min_width=160)
        real = gr.Button("Real game", elem_id="mh-real", variant="secondary", scale=1, min_width=140)
    gr.HTML("<div class='mh-stats'>" + "".join(f"<div class='mh-stat'><b>{v}</b><span>{t}</span></div>" for v, t in STATS)
            + "</div>")
    with gr.Accordion("How it works", open=False):
        gr.Markdown(ABOUT, elem_id="mh-about")
    go.click(on_dream, [seed, preset, n_frames, steps], [screen, now])
    real.click(on_real, seed, [screen, now])
    demo.load(on_real, seed, [screen, now])

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, head=HEAD, js=FOLLOW_DEVICE_THEME, favicon_path=_logo if os.path.exists(_logo) else None)
