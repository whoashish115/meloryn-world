"""Play the full world model on any CUDA GPU (a desktop card, a rented L4/A100/H100) from any browser.

    pip install aiohttp
    python play/serve_wm.py --model runs/play/ema_fp16.pt --vae runs/play/vae.pt     # then open the printed link
    python play/serve_wm.py --repo USER/Meloryn-S-180M                   # or weights published on Hugging Face
    WM_PLAY_KEY=something python play/serve_wm.py ... --host 0.0.0.0    # reachable from other machines

The model runs on the server; the browser only shows frames and sends keys. One player per GPU.
A key is always required (made up at start if you do not set WM_PLAY_KEY), so strangers cannot use your GPU.
"""
import argparse
import asyncio
import atexit
import hmac
import os
import secrets
import shutil
import sys
import tempfile
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # the project folder: game/ and wm/

import numpy as np
import torch
from aiohttp import WSMsgType, web

from game import Game, ScriptedPlayer, PALETTE, FPS
from wm.fast import FastStream
from wm.hub import load_play
from wm.evaluate import lumi_colors
from wm.train import amp_setup, dev_default

HERE = os.path.dirname(os.path.abspath(__file__))
IDLE_S = 180                        # stop dreaming (and free the GPU) after this long without a key press


class Player:
    def __init__(self, steps=2, device=None, ctx_t=0.04, **weights):
        dev = device or dev_default()
        amp_setup(dev)
        vae, model = load_play(dev, **weights)
        self.params, self.T = sum(p.numel() for p in model.parameters()), model.cfg.T
        self.s = FastStream(model, vae, steps=steps, ctx_t=ctx_t)

    def reset(self, seed):
        """A few real frames of a fresh level: the model needs a little history to begin."""
        g, bot, prev, fr, ac = Game(seed), ScriptedPlayer(np.random.default_rng(seed)), 0, [], []
        for _ in range(12):
            g.step(0)
        for _ in range(self.T - 1):
            fr.append(g.render())
            ac.append(prev)
            prev = bot.act(g)
            g.step(prev)
        self.s.reset(self.s.encode(np.stack(fr)), torch.tensor(ac, device=self.s.dev)[None])

    def frame(self, action):
        return zlib.compress(self.s.frame(action).tobytes(), 1)


def page():
    with open(os.path.join(HERE, "dream", "index.html"), encoding="utf-8") as f:
        html = f.read()
    for f in ("player.js", "style.css"):
        assert f'"{f}"' in html
        html = html.replace(f'"{f}"', f'"static/{f}"')
    return html


def make_app(player, key, local=False):
    static = tempfile.mkdtemp(prefix="meloryn_play_")
    atexit.register(shutil.rmtree, static, True)                  # the copy of the page goes when the server stops
    shutil.copytree(os.path.join(HERE, "dream", "media"), static, dirs_exist_ok=True)      # title art and fonts
    for f in ("player.js", "style.css"):
        shutil.copy(os.path.join(HERE, "dream", f), static)
    html, busy, current = page(), asyncio.Lock(), {"sock": None}
    lumi = [int(c) for c in lumi_colors()[0]]                    # colours only Lumi has: the page sees when she is gone

    async def index(_):
        return web.Response(text=html, content_type="text/html")

    async def ws(request):
        sock = web.WebSocketResponse(heartbeat=20, max_msg_size=4096)
        await sock.prepare(request)

        async def refuse(msg):
            await sock.send_json({"error": msg})
            await sock.close()
            return sock

        try:
            hello = await sock.receive_json(timeout=10)
            given = str(hello.get("key", ""))
        except (TypeError, ValueError, AttributeError, asyncio.TimeoutError):
            given = ""
        if not local and not hmac.compare_digest(given.encode(), key.encode()):      # only this computer can reach a local server
            return await refuse("Wrong or missing key. Open the full link the server printed.")
        if current["sock"] is not None and not current["sock"].closed:      # one player per GPU: the newest page takes over
            try:
                await current["sock"].send_json({"error": "Opened in another tab or window."})
            except (ConnectionError, RuntimeError):
                pass
            await current["sock"].close()
        async with busy:
            current["sock"] = sock
            await sock.send_json({"palette": PALETTE.tolist(), "params": player.params, "steps": player.s.steps, "lumi": lumi})
            st = {"a": 0, "on": False, "reset": True, "seen": time.time()}

            async def listen():
                async for m in sock:
                    if m.type != WSMsgType.TEXT:
                        break
                    try:
                        d = m.json()
                        a = d.get("a", 0)
                    except (ValueError, AttributeError):
                        continue
                    if type(a) is not int or not 0 <= a < 12:
                        continue
                    st["seen"] = time.time()
                    st.update(a=a, on=bool(d.get("on")), reset=st["reset"] or bool(d.get("reset")))

            task = asyncio.create_task(listen())
            try:
                while not task.done() and not sock.closed:
                    if st["a"]:
                        st["seen"] = time.time()
                    if time.time() - st["seen"] > IDLE_S:
                        await sock.send_json({"error": "Paused after 3 minutes without input. Reload to dream again."})
                        break
                    if not st["on"]:
                        await asyncio.sleep(0.05)
                        continue
                    t = time.time()
                    if st["reset"]:
                        st["reset"] = False
                        await asyncio.to_thread(player.reset, secrets.randbelow(100000))
                    await sock.send_bytes(await asyncio.to_thread(player.frame, st["a"]))
                    await asyncio.sleep(max(0.0, 1 / FPS - (time.time() - t)))
            except (ConnectionError, RuntimeError):
                pass                                     # the player left
            finally:
                task.cancel()
                await sock.close()
        return sock

    app = web.Application()
    app.add_routes([web.get("/", index), web.get("/ws", ws), web.static("/static", static)])
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--vae")
    ap.add_argument("--repo", help="Hugging Face model repo, instead of --model and --vae")
    ap.add_argument("--steps", type=int, default=2, help="drawing steps per frame; 1 is faster but the world turns into an empty road")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8200)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ctx", type=float, default=0.04, help="how uncertain the model treats its own past frames (0.04 tested best)")
    ap.add_argument("--key", help="play key (default: WM_PLAY_KEY, or a new random one)")
    a = ap.parse_args()
    given = a.key or os.environ.get("WM_PLAY_KEY")
    key = given or secrets.token_urlsafe(9)
    app = make_app(Player(a.steps, a.device, a.ctx, model=a.model, vae=a.vae, repo=a.repo), key, local=a.host in ("127.0.0.1", "localhost"))
    host = "localhost" if a.host in ("127.0.0.1", "0.0.0.0") else a.host
    print(f"Open  http://{host}:{a.port}/#key={key if a.key or not given else '<your WM_PLAY_KEY>'}", flush=True)
    web.run_app(app, host=a.host, port=a.port, print=None)


if __name__ == "__main__":
    main()
