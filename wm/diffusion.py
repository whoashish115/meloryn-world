"""Flow-matching training objective (with diffusion-forcing style per-frame noise) and samplers.

Convention: x_t = (1 - t) * x0 + t * eps, t=0 clean, t=1 pure noise; the model predicts v = eps - x0.
"""
import torch
import torch.nn.functional as F

CTX_T_MAX = 0.1     # "clean" context frames are trained with t in [0, CTX_T_MAX]


def sample_noise_levels(B, T, device):
    """Per-sample random prefix of near-clean context frames, the rest independently noised.

    This covers the play-time situation exactly (clean history, noisy new frame) while the
    independent noise on later frames (diffusion forcing) teaches robustness to imperfect history.
    Returns t (B,T) and a loss mask (B,T) that is 1 on the frames we learn to denoise.
    """
    t = torch.sigmoid(torch.randn(B, T, device=device))                       # logit-normal
    k = torch.randint(1, T, (B,), device=device)
    k = torch.where(torch.rand(B, device=device) < 0.15, torch.zeros_like(k), k)   # some pure DF samples
    prefix = torch.arange(T, device=device)[None] < k[:, None]
    t = torch.where(prefix, torch.rand(B, T, device=device) * CTX_T_MAX, t)
    return t, (~prefix).float()


def flow_loss(model, z0, actions, null_action, p_drop_action=0.1):
    B, T = z0.shape[:2]
    t, mask = sample_noise_levels(B, T, z0.device)
    eps = torch.randn_like(z0)
    tt = t[:, :, None, None, None]
    zt = (1 - tt) * z0 + tt * eps
    drop = torch.rand(B, T, device=z0.device) < p_drop_action
    a = torch.where(drop, torch.full_like(actions, null_action), actions)
    v = model(zt, t, a)
    per_frame = F.mse_loss(v.float(), (eps - z0).float(), reduction="none").mean(dim=(2, 3, 4))
    return (per_frame * mask).sum() / mask.sum().clamp(min=1)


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
