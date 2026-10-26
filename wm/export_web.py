"""Export a trained world model so it runs inside a web browser (ONNX, played by dream/player.js).

dream.onnx is one graph that makes one frame, the same maths as wm.diffusion.sample_next:
  past latents + actions + noise + your action  ->  cached context  ->  N denoising steps  ->  palette index per pixel
One graph means one trip to the graphics card per frame and one copy of the weights.
The page contains no game engine: only a few real starting moments, stored as latents (starts.bin).
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn

from game import Game, ScriptedPlayer, PALETTE


class Dream(nn.Module):
    def __init__(self, model, vae, steps, ctx_t):
        super().__init__()
        self.m, self.v, self.steps, self.ctx_t = model, vae, steps, ctx_t

    def forward(self, z, a, noise, x, act):
        """z (1,Tc,C,H,W) past latents, a (1,Tc) their actions, noise like z, x (1,1,C,H,W) noise, act (1,1)."""
        m, ct = self.m, self.ctx_t
        kvs = m.context_kv((1 - ct) * z + ct * noise, torch.full((1, z.shape[1]), ct, dtype=z.dtype), a)
        for i in range(self.steps):
            t = torch.full((1, 1), 1 - i / self.steps, dtype=z.dtype)
            x = x - m.step(x, t, act, kvs) / self.steps
        new = x[:, 0]
        logits = self.v.decode(new * self.v.z_std[None, :, None, None] + self.v.z_mean[None, :, None, None])
        return logits.argmax(1).to(torch.int32), new


@torch.no_grad()
def starts(vae, cfg, n=6):
    """Latents and actions of n real starting moments (the model needs a little history to begin)."""
    zs, acts = [], []
    for s in range(n):
        g, bot, prev = Game(100 + s), ScriptedPlayer(np.random.default_rng(s)), 0
        for _ in range(12):
            g.step(0)
        fr, ac = [], []
        for _ in range(cfg.T - 1):
            fr.append(g.render())
            ac.append(prev)
            prev = bot.act(g)
            g.step(prev)
        zs.append(vae.encode_norm(torch.from_numpy(np.stack(fr))[None])[0].float().numpy())
        acts.append(ac)
    return np.stack(zs).astype(np.float32), acts


@torch.no_grad()
def export(model, vae, out, steps=4, ctx_t=0.04, trained=False, info=None):
    os.makedirs(out, exist_ok=True)
    model, vae, cfg = model.float().cpu().eval(), vae.float().cpu().eval(), model.cfg
    g = torch.Generator().manual_seed(0)
    shape = (1, cfg.T - 1, cfg.zc, cfg.lat_h, cfg.lat_w)
    data = (torch.randn(shape, generator=g), torch.randint(0, cfg.n_actions, (1, cfg.T - 1), generator=g),
            torch.randn(shape, generator=g), torch.randn((1, 1) + shape[2:], generator=g), torch.ones(1, 1, dtype=torch.long))
    mod = Dream(model, vae, steps, ctx_t).eval()
    names = ["z", "a", "noise", "x", "act"]
    torch.onnx.export(mod, data, f"{out}/dream.onnx", input_names=names, output_names=["idx", "new"], opset_version=18,
                      dynamo=True, external_data=False, verbose=False)
    z, acts = starts(vae, cfg)
    z.tofile(f"{out}/starts.bin")
    meta = dict(T=cfg.T, zc=cfg.zc, h=cfg.lat_h, w=cfg.lat_w, steps=steps, n_starts=len(acts), start_actions=acts,
                palette=PALETTE.tolist(), trained=bool(trained), info=info or {},
                params=int(sum(p.numel() for p in model.parameters())))
    with open(f"{out}/meta.json", "w") as f:
        json.dump(meta, f)
    import onnxruntime as ort                            # the browser graph must equal PyTorch
    got = ort.InferenceSession(f"{out}/dream.onnx", providers=["CPUExecutionProvider"]).run(
        None, {k: v.numpy() for k, v in zip(names, data)})
    idx, new = mod(*data)
    return dict(latent_err=float(np.abs(got[1] - new.numpy()).max()), pixel_mismatch=float((got[0] != idx.numpy()).mean()))
