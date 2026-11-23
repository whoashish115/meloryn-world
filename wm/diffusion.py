"""Flow-matching training objective (with diffusion-forcing style per-frame noise) and samplers.

Convention: x_t = (1 - t) * x0 + t * eps, t=0 clean, t=1 pure noise; the model predicts v = eps - x0.
"""
import torch
import torch.nn.functional as F

CTX_T_MAX = 0.1     # "clean" context frames are trained with t in [0, CTX_T_MAX]


def free_levels(B, T, device):
    """Noise levels of frames to denoise."""
    t = torch.sigmoid(torch.randn(B, T, device=device))                       # logit-normal: mostly the middle of the path
    u = torch.rand(B, T, device=device)
    t = torch.where(u < 0.25, torch.rand(B, T, device=device), t)             # the ends too,
    return torch.where(u < 0.08, torch.ones_like(t), t)                       # and exactly pure noise, where sampling starts


def sample_noise_levels(B, T, device):
    """Per-sample random prefix of near-clean context frames, the rest independently noised.

    This covers the play-time situation exactly (clean history, noisy new frame) while the
    independent noise on later frames (diffusion forcing) teaches robustness to imperfect history.
    Returns t (B,T) and a loss mask (B,T) that is 1 on the frames we learn to denoise.
    """
    t = free_levels(B, T, device)
    k = torch.randint(1, T, (B,), device=device)
    recent = torch.randint(max(1, T - 4), T, (B,), device=device)
    k = torch.where(torch.rand(B, device=device) < 0.4, recent, k)            # like play: long clean history, 1-4 new frames
    k = torch.where(torch.rand(B, device=device) < 0.12, torch.zeros_like(k), k)   # some pure DF samples
    prefix = torch.arange(T, device=device)[None] < k[:, None]
    t = torch.where(prefix, torch.rand(B, T, device=device) * CTX_T_MAX, t)
    return t, (~prefix).float()


@torch.no_grad()
def dream_history(model, z0, actions, r, steps=2):
    """Replace r frames of the history by the model's own dream of them (real actions, real frames before them).

    Returns (history, first): frames before `first` are history, the frames from `first` on are real targets. Trained this
    way the model learns to continue correctly from its own slightly wrong frames, so errors do not pile up while playing.
    """
    T = z0.shape[1]
    k = int(torch.randint(T // 2, T - r, (1,)))
    s = StreamSampler(model, steps=steps)
    s.reset(z0[:, :k], actions[:, :k])
    z = z0.clone()
    for i in range(r):
        z[:, k + i] = s.next(actions[:, k + i]).to(z.dtype)
    return z, k + r


def flow_loss(model, z0, actions, null_action, p_drop_action=0.1, weight=None, dreamed=None):
    B, T = z0.shape[:2]
    t, mask = sample_noise_levels(B, T, z0.device)
    if dreamed is not None:                      # (history, first) from dream_history
        z0_in, first = dreamed
        new = torch.arange(T, device=z0.device)[None].expand(B, T) >= first
        t = torch.where(new, free_levels(B, T, z0.device), torch.rand(B, T, device=z0.device) * CTX_T_MAX)
        mask = new.float()
    else:
        z0_in = z0
    eps = torch.randn_like(z0)
    tt = t[:, :, None, None, None]
    zt = (1 - tt) * z0_in + tt * eps
    drop = torch.rand(B, T, device=z0.device) < p_drop_action
    a = torch.where(drop, torch.full_like(actions, null_action), actions)
    v = model(zt, t, a)
    per_cell = F.mse_loss(v.float(), (eps - z0).float(), reduction="none").mean(dim=2)        # (B,T,h,w)
    if weight is None:
        per_frame = per_cell.mean(dim=(2, 3))
    else:                                        # every frame still counts equally; cells inside it do not
        per_frame = (per_cell * weight).sum(dim=(2, 3)) / weight.sum(dim=(2, 3))
    return ((per_frame * mask).sum(1) / mask.sum(1).clamp(min=1)).mean()      # every clip counts equally, however few new frames it has


def time_grid(steps, shift, device):
    ts = torch.linspace(1.0, 0.0, steps + 1, device=device)
    return shift * ts / (1 + (shift - 1) * ts)


@torch.no_grad()
def sample_next(model, ctx, ctx_a, a_new, steps=8, ctx_t=0.04, cfg=1.0, shift=1.0, generator=None):
    """Generate the next latent frame.

    ctx   (B, Tc, C, H, W) clean normalised latents (Tc <= T-1, may be 0)
    ctx_a (B, Tc) actions that produced each context frame
    a_new (B,) action taken at the last context frame (produces the new frame)
    """
    B, Tc = ctx_a.shape
    dev = ctx.device
    dt = next(model.parameters()).dtype
    shape = (B, 1, *ctx.shape[2:]) if Tc else (B, 1, model.cfg.zc, model.cfg.lat_h, model.cfg.lat_w)
    kvs = None
    if Tc:
        noisy = ctx
        if ctx_t > 0:
            noisy = (1 - ctx_t) * ctx + ctx_t * torch.randn(ctx.shape, device=dev, generator=generator)
        kvs = model.context_kv(noisy.to(dt), torch.full((B, Tc), ctx_t, device=dev, dtype=dt), ctx_a)
    x = torch.randn(shape, device=dev, generator=generator)
    a = a_new[:, None]
    null = torch.full_like(a, model.null_action)
    ts = time_grid(steps, shift, dev)
    for i in range(steps):
        tcur = torch.full((B, 1), float(ts[i]), device=dev, dtype=dt)
        v = model.step(x.to(dt), tcur, a, kvs).float()
        if cfg != 1.0:
            vu = model.step(x.to(dt), tcur, null, kvs).float()
            v = vu + cfg * (v - vu)
        x = x + float(ts[i + 1] - ts[i]) * v
    return x[:, 0]


@torch.no_grad()
def rollout(model, vae, frames, actions, n_ctx, steps=8, ctx_t=0.04, cfg=1.0):
    """Autoregressively dream frames n_ctx.. using the real actions. Returns uint8 frames (B, T, H, W)."""
    T_win = model.cfg.T
    z = vae.encode_norm(frames[:, :n_ctx])
    za, out = [z[:, i] for i in range(n_ctx)], []
    for j in range(n_ctx, frames.shape[1]):
        ctx = torch.stack(za[-(T_win - 1):], 1)
        ca = actions[:, max(0, j - (T_win - 1)):j]
        znew = sample_next(model, ctx, ca, actions[:, j], steps=steps, ctx_t=ctx_t, cfg=cfg)
        za.append(znew)
        out.append(znew)
    gen = vae.decode_norm(torch.stack(out, 1))
    return torch.cat([frames[:, :n_ctx], gen], 1)


class StreamSampler:
    """Interactive sampling with a rolling cache: each past frame is encoded once, when it is made.

    The first frame equals sample_next exactly. Later frames differ slightly from it: cached features of old frames
    were computed with their own older history instead of being recomputed inside a fresh window. Check `hero_acc` and
    the GIFs on the trained model before relying on it (play/play_wm.py --exact uses the recomputing sampler).
    """

    def __init__(self, model, steps=4, ctx_t=0.04):
        self.m, self.steps, self.ctx_t = model, steps, ctx_t
        self.dt = next(model.parameters()).dtype

    def _t(self, B, T, v, dev):
        return torch.full((B, T), v, device=dev, dtype=self.dt)

    def _noisy(self, z, noise=None):
        noise = torch.randn_like(z) if noise is None else noise
        return ((1 - self.ctx_t) * z + self.ctx_t * noise).to(self.dt)

    @torch.no_grad()
    def reset(self, ctx, ctx_a, noise=None):
        B, Tc = ctx_a.shape
        self.keep, self.pos = self.m.cfg.T - 1, Tc
        self.kv = self.m.context_kv(self._noisy(ctx, noise), self._t(B, Tc, self.ctx_t, ctx.device), ctx_a)

    @torch.no_grad()
    def next(self, a_new, noise=None):
        B, dev, cfg = a_new.shape[0], a_new.device, self.m.cfg
        x = torch.randn(B, 1, cfg.zc, cfg.lat_h, cfg.lat_w, device=dev) if noise is None else noise
        a = a_new[:, None]
        for i in range(self.steps):
            v = self.m.step(x.to(self.dt), self._t(B, 1, 1 - i / self.steps, dev), a, self.kv, self.pos).float()
            x = x - v / self.steps
        _, new = self.m.step(self._noisy(x), self._t(B, 1, self.ctx_t, dev), a, self.kv, self.pos, return_kv=True)
        self.kv = [(torch.cat([k, nk], 2)[:, :, -self.keep:], torch.cat([v, nv], 2)[:, :, -self.keep:])
                   for (k, v), (nk, nv) in zip(self.kv, new)]
        self.pos += 1
        return x[:, 0]
