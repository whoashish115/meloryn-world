"""Hugging Face Space: the real game next to the world model's dream of the same inputs.

Built into a Space folder by `python -m wm.hub space` (it becomes app.py there, next to game/ and wm/).
Try it on this PC first, with a model folder built by `python -m wm.hub model`:
    $env:MODEL_DIR = "release/model"; python play/hf_space.py
"""
import base64
import copy
import json
import os
import random
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE if os.path.isdir(os.path.join(HERE, "game")) else os.path.dirname(HERE))

try:                                            # ZeroGPU: imported before torch; a GPU is attached only inside @gpu calls
    import spaces
except ImportError:
    spaces = None

import gradio as gr
import numpy as np
import torch
from PIL import Image

from game import Game, ScriptedPlayer, encode_action, to_rgb



def gpu(duration):
    """On ZeroGPU: borrow a GPU for at most `duration` seconds per call (a number, or a function of the call's
    arguments). Elsewhere: run as is."""
    return spaces.GPU(duration=duration) if spaces is not None else (lambda fn: fn)

_repo_file = os.path.join(HERE, "model_repo.txt")
MODEL_REPO = os.environ.get("MODEL_REPO") or (open(_repo_file).read().strip() if os.path.exists(_repo_file) else "")
LOCAL = os.environ.get("MODEL_DIR")             # a local release folder, for testing

PRESETS = {
    "Run right": lambda t, r: encode_action(1, False, False),
    "Run and jump": lambda t, r: encode_action(1, t % 16 < 8, False),
    "Run and slash": lambda t, r: encode_action(1, False, t % 12 == 0),
    "Walk left": lambda t, r: encode_action(-1, False, False),
    "Random": lambda t, r: int(r.integers(12)),
}


def load_models():
    """(tokenizer, world model) once at start-up, on the GPU when there is one; None if no weights can be reached.

    On ZeroGPU moving to "cuda" here is the documented pattern: the weights are placed on the GPU each time one is
    attached to a @gpu call."""
    from wm.hub import load_release
    try:
        if LOCAL:
            folder = LOCAL
        elif MODEL_REPO:
            from huggingface_hub import snapshot_download
            folder = snapshot_download(MODEL_REPO)          # a private repo needs the Space secret HF_TOKEN
        else:
            return None
        vae, model = load_release(folder)
        if spaces is not None or torch.cuda.is_available():
            vae, model = vae.to("cuda"), model.to("cuda")
        return vae, model
    except Exception as e:
        print(f"no weights available: {type(e).__name__}: {e}")
        return None


MODELS = load_models()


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


def dream_seconds(seed, preset, n_frames, steps):
    """GPU time to ask ZeroGPU for: a dream takes about 1.2 s a frame on an RTX 3050 and far less on the Space's GPU.
    Asking for little matters, since a visitor's daily ZeroGPU quota is only a few minutes and a call that asks
    for more than is left is refused outright."""
    return 10 + int(n_frames)


@gpu(duration=dream_seconds)
def dream(seed, preset, n_frames, steps):
    if MODELS is None:
        return None, "The model weights could not be loaded, so there is nothing to dream with. Random world still shows clips."
    from wm.diffusion import rollout
    vae, model = MODELS
    device = next(model.parameters()).device.type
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


# ---- the page: a game screen on top, one line of controls under it, in saturated indigo -----------------------
BRAND = "#4f46e5"          # indigo-600
BRAND_LIGHT = "#818cf8"    # indigo-400: the same, readable on dark pages
GRADIENT = "linear-gradient(100deg, #6366f1 0%, #4f46e5 50%, #4338ca 100%)"           # indigo 500 to 700
GRADIENT_HOVER = "linear-gradient(100deg, #4f46e5 0%, #4338ca 50%, #3730a3 100%)"
_logo = os.path.join(HERE, "head.png")
if not os.path.exists(_logo):                                   # in the repository the art sits next to the page
    _logo = os.path.join(HERE, "dream", "media", "art", "head.png")
LOGO = "data:image/png;base64," + base64.b64encode(open(_logo, "rb").read()).decode() if os.path.exists(_logo) else ""

THEME = gr.themes.Soft(                                          # Soft's own rounded corners
    primary_hue="indigo", secondary_hue="indigo", neutral_hue="zinc", text_size=gr.themes.sizes.text_md,
    spacing_size=gr.themes.sizes.spacing_sm,
    font=[gr.themes.GoogleFont("Nunito"), "Segoe UI", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    button_primary_background_fill=GRADIENT, button_primary_background_fill_hover=GRADIENT_HOVER,
    button_primary_background_fill_dark=GRADIENT, button_primary_background_fill_hover_dark=GRADIENT_HOVER,
    button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
    slider_color=BRAND, slider_color_dark=BRAND_LIGHT, checkbox_background_color_selected=BRAND, color_accent=BRAND,
    block_title_background_fill=BRAND, block_title_background_fill_dark="#6366f1",
    block_title_text_color="#ffffff", block_title_text_color_dark="#ffffff", block_title_text_weight="700",
    block_label_background_fill=BRAND, block_label_background_fill_dark="#6366f1",
    block_label_text_color="#ffffff", block_label_text_color_dark="#ffffff",
    button_secondary_background_fill="#e0e7ff", button_secondary_background_fill_dark="#312e81",
    button_secondary_background_fill_hover="#c7d2fe", button_secondary_background_fill_hover_dark="#3730a3",
    button_secondary_text_color=BRAND, button_secondary_text_color_dark="#ffffff",
    body_text_color_subdued="#52525b", body_text_color_subdued_dark="#a1a1aa",          # less faded grey text
    # almost neutral, with a hint of indigo; no borders anywhere: panels and fields stand out by their fill alone
    body_background_fill="#f5f5f9", body_background_fill_dark="#111114",
    background_fill_primary="#ffffff", background_fill_primary_dark="#1a1a1f",
    background_fill_secondary="#f0f0f5", background_fill_secondary_dark="#202026",
    block_background_fill="#ffffff", block_background_fill_dark="#1a1a1f",
    block_border_width="0px", block_border_width_dark="0px", block_shadow="none", block_shadow_dark="none",
    panel_border_width="0px", panel_border_width_dark="0px",
    input_background_fill="#f0f0f5", input_background_fill_dark="#24242b",
    input_border_width="0px", input_border_width_dark="0px",
    button_secondary_border_color="transparent", button_secondary_border_color_dark="transparent",
    button_primary_border_color="transparent", button_primary_border_color_dark="transparent",
)
HEAD = '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Pixelify+Sans:wght@400..700&display=swap">'
PIXEL = '"Pixelify Sans", monospace'
# the pixel font draws small, so everything set in it is a size larger than the text around it
CSS = f"""
.gradio-container {{width: 100% !important; max-width: 1000px !important; margin: 0 auto !important; padding: 0 16px !important}}
/* only the page's own wrappers lose their padding, never the inside of a field */
.gradio-container > main, .gradio-container > main > .wrap, .gradio-container > main > .wrap > .contain {{max-width: none !important; padding-left: 0 !important; padding-right: 0 !important}}
/* the controls: two tidy lines, no cards. A plain label above each 40 px field; the buttons sit level with the fields */
/* two cards: the four settings on the left, the two buttons on the right */
.mh-card {{background: #fafaff !important; border-radius: 6px !important; padding: 14px !important; gap: 14px !important}}
.dark .mh-card {{background: #1c1c22 !important}}
.mh-line {{display: grid !important; grid-template-columns: 1fr 1fr; align-items: end !important; gap: 14px !important; background: transparent !important}}
.mh-line > .form {{display: contents !important}}            /* both fields of a pair are cells of one grid */
.mh-line > * {{min-width: 0 !important; width: auto !important}}
/* the two buttons one under the other, at the top of their card */
#mh-actions {{display: flex !important; flex-direction: column !important; justify-content: flex-start !important; gap: 10px !important}}
#mh-actions > * {{flex: none !important}}
.mh-line .form, .mh-line .block {{background: transparent !important; border: none !important; box-shadow: none !important; padding: 0 !important}}
.mh-line .block, .mh-line .block > div {{gap: 0 !important}}                 /* label to field: the label's own 6 px, in every control */
.mh-line [data-testid=block-info] {{background: none !important; color: {BRAND} !important; padding: 0 !important; margin: 0 0 6px !important; font-size: 13px !important; font-weight: 700 !important}}
.dark .mh-line [data-testid=block-info] {{color: {BRAND_LIGHT} !important}}
.mh-line input[type=number], .mh-line .wrap:has(input[role=combobox]) {{height: 40px !important; min-height: 40px !important; padding: 0 12px !important; box-sizing: border-box;
  background: #ececf3 !important; border: none !important; border-radius: 6px !important}}
.dark .mh-line input[type=number] {{background: #24242b !important}}
.dark .mh-line .wrap:has(input[role=combobox]) {{background: #24242b !important}}       /* one selector per dark rule: Gradio mis-scopes lists */
.mh-line .wrap:has(input[role=combobox]) .wrap-inner, .mh-line .wrap:has(input[role=combobox]) .secondary-wrap, .mh-line input[role=combobox] {{padding: 0 !important; margin: 0 !important; background: transparent !important}}
.mh-line input {{font-size: 14px !important; color: var(--body-text-color) !important}}
.mh-line input[role=combobox] {{min-width: 0 !important; text-overflow: ellipsis; overflow: hidden; padding-right: 26px !important}}   /* clear of the arrow */
.mh-line .wrap:has(input[role=combobox]) .secondary-wrap {{min-width: 0 !important; gap: 6px}}
#mh-frames input[type=number], #mh-frames .tab-like-container {{display: none !important}}     /* only the slider, no number box */
#mh-frames .head {{margin-bottom: 0 !important}}
#mh-frames .slider_input_container {{min-height: 40px; align-items: center}}
#mh-go, #mh-real {{height: 40px !important; min-height: 40px !important; width: 100% !important}}
.html-container {{padding: 0 !important}}
#mh-top {{text-align: center; margin: 22px 0 18px}}
#mh-top .mh-row {{display: flex; align-items: center; justify-content: center; gap: 12px}}
#mh-top img {{flex: none; width: 48px; height: 45px; image-rendering: pixelated}}
#mh-top h1 {{font-family: {PIXEL}; font-size: 2.6rem; font-weight: 700; line-height: 1; margin: 0; color: {BRAND}}}
.dark #mh-top h1 {{color: {BRAND_LIGHT}}}
#mh-top p {{margin: 10px 0 0; font-size: .95rem; line-height: 1.4; color: var(--body-text-color-subdued)}}
#mh-screen {{border: none !important; border-radius: 0 !important; overflow: hidden; background: #e7e7ee}}
/* the processing overlay reaches 1 px past the screen (clipped by it): at display scales like 125% its edge falls between
   pixels, and a half-covered row of the picture underneath showed as a light line along the top */
#mh-screen > .wrap {{inset: -1px !important; width: auto !important; height: auto !important; border-radius: 0 !important}}
/* one corner radius for everything: the same 6 px as the buttons */
.gradio-container .block:not(#mh-screen), .gradio-container button {{border-radius: 6px !important}}
.dark #mh-screen {{background: #18181b}}
/* one height for both: as tall as the real|dream pair, so a frame is always shown at the same size */
#mh-screen {{aspect-ratio: 516 / 144; height: auto !important}}
#mh-screen > div, #mh-screen .image-container, #mh-screen .image-frame, #mh-screen button {{height: 100% !important}}
#mh-screen img {{object-fit: contain !important; width: 100% !important; height: 100% !important}}
#mh-screen img {{image-rendering: pixelated}}
#mh-go, #mh-real {{font-family: {PIXEL}; font-size: 1.1rem; font-weight: 600; padding-top: 0; padding-bottom: 0}}
#mh-go {{border: none}}
.mh-status {{margin: 0; font-size: .9rem; line-height: 1.35; color: var(--body-text-color-subdued)}}
button.label-wrap span {{font-family: {PIXEL}; font-size: 1.1rem}}
#mh-about, #mh-about p, #mh-about li {{font-size: 14px !important; line-height: 1.5 !important}}
#mh-about p {{margin: 0 0 6px !important}}
label span, .block-info, .block-title {{font-size: 13px}}
button.reset-button, .reset-button {{display: none !important}}                  /* the slider's reset arrow */
@media (max-width: 720px) {{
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
ABOUT = """
Meloryn is an action-conditioned world model: a 180M-parameter diffusion transformer that learned to generate an
original 2D platformer frame by frame. Given the last 31 frames (about 1.5 s) and the button being pressed, it
predicts the next frame. No game engine runs while it dreams.

Each 256x144 frame is first compressed by a small tokenizer (1.7M parameters) into an 8x36x64 latent. Its decoder
picks one of the game's 252 palette colours for every pixel, so the output is always clean pixel art. The dynamics
model is a 12-layer transformer of width 768: it attends within each frame and causally across frames, with 576 tokens
per frame and the action fed into every layer.

It was trained with flow matching, every frame at its own noise level, on 95 million frames of gameplay made on the
fly by a scripted player: first with 16x16-pixel tokens and 15 frames of memory, then grown to 8x8-pixel tokens and 31
frames. For 30% of the steps it continued from its own generated frames, so errors pile up less in long play.
Training took about 38 H100-equivalent hours on online cloud GPUs, about $110.

On held-out clips it gets 99.0% of pixels right eight frames ahead and draws Lumi correctly 99.6% of the time one
frame ahead. Each frame is drawn in 2 denoising steps from a cached context, about 10 frames per second on an RTX 3050.
"""


def status(text):
    return f"<p class='mh-status'>{text}</p>"


def on_dream(seed, preset, n_frames, steps):
    pic, text = dream(seed, preset, n_frames, int(steps))
    return pic, status(text)


def on_real(seed):
    return real_game(seed, 4), status("The real game: 4 seconds of the scripted player that made the training data.")


# the best real-vs-dream clips of every world, made ahead of time on a GPU (play/example_clips.py)
CLIP_DIR = os.path.join(HERE, "example_clips")
try:
    CLIPS = json.load(open(os.path.join(CLIP_DIR, "clips.json"), encoding="utf-8"))
except (OSError, ValueError):
    CLIPS = []


def on_random(seed=1):
    if not CLIPS:
        return on_real(seed)
    c = random.choice(CLIPS)
    return (os.path.join(CLIP_DIR, c["file"]),
            status(f"{c['world']}: the real game on the left, the network's dream of the same buttons on the right."))


with gr.Blocks(title="Meloryn", fill_width=True) as demo:
    logo = f"<img src='{LOGO}' alt=''>" if LOGO else ""
    gr.HTML(f"<div id='mh-top'><div class='mh-row'>{logo}<h1>Meloryn</h1></div>"
            "<p>An original 2D platformer, dreamed frame by frame by a world model from your inputs.</p></div>")
    screen = gr.Image(type="filepath", show_label=False, elem_id="mh-screen", interactive=False, buttons=[])   # no icons over the score
    now = gr.HTML(status("Loading a clip…"))
    with gr.Row(equal_height=True):                    # left card: the four settings; right card: the two buttons
        with gr.Column(scale=3, min_width=320, elem_classes="mh-card"):
            with gr.Row(elem_classes="mh-line"):
                seed = gr.Number(1, label="World seed", precision=0, minimum=0, min_width=120)
                preset = gr.Dropdown(list(PRESETS), value="Run and jump", label="Inputs", min_width=140)
            with gr.Row(elem_classes="mh-line"):
                n_frames = gr.Slider(1, 32, 32, step=1, label="Frames to dream (32)", min_width=120, elem_id="mh-frames")
                steps = gr.Dropdown([1, 2, 3, 4], value=2, label="Drawing steps", min_width=140)
        with gr.Column(scale=1, min_width=170, elem_classes="mh-card", elem_id="mh-actions"):
            go = gr.Button("Dream", elem_id="mh-go", variant="primary")
            real = gr.Button("Random world", elem_id="mh-real", variant="secondary")
    with gr.Accordion("How it works", open=False):
        gr.Markdown(ABOUT, elem_id="mh-about")
    # the slider shows no number box, so its value is written in its label
    n_frames.input(lambda v: gr.update(label=f"Frames to dream ({int(v)})"), n_frames, n_frames,
                   show_progress="hidden", queue=False)
    go.click(on_dream, [seed, preset, n_frames, steps], [screen, now], show_progress_on=[screen])    # one timer only
    real.click(on_random, seed, [screen, now], show_progress_on=[screen])
    demo.load(on_random, seed, [screen, now], show_progress_on=[screen])

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, head=HEAD, js=FOLLOW_DEVICE_THEME, favicon_path=_logo if os.path.exists(_logo) else None)
