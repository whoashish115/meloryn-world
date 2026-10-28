"""Action-conditioned spatiotemporal diffusion transformer (the world model's dynamics).

Input: a window of T latent frames (B, T, C, 32, 32), a per-frame noise level t in [0, 1]
and a per-frame action (the action that produced that frame). Each block does
  spatial attention (within a frame) -> causal temporal attention (across frames, RoPE) -> MLP,
all modulated per frame by adaLN from emb(t) + emb(action).

Because temporal attention is causal and spatial attention is per-frame, past frames never
depend on future ones, so at play time the context is encoded once and cached (`context_kv`),
then only the new frame is run through the network at each denoising step (`step`).
"""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class DiTConfig:
    zc: int = 8
    lat_h: int = 36          # latent grid of a 144x256 frame (4x downsampled by the VAE)
    lat_w: int = 64
    patch: int = 4           # -> 9 x 16 = 144 tokens per frame, one per 16x16 game tile
    dim: int = 768
    depth: int = 12
    heads: int = 12
    mlp_ratio: float = 4.0
    T: int = 16              # frames per training window (context = T - 1)
    n_actions: int = 12      # index n_actions is the "null" action (for dropout / CFG)
    pos_ref: int = 0         # patch size whose grid the position codes use (0 = own); set when grown from coarser tokens
    qk: str = "rms"          # query/key norm: "ln" is one GPU operation instead of five (browser game)


DIT_CONFIGS = {
    "base": DiTConfig(),                                        # ~180M params, the main model; 20 fps on an RTX 3050
    "base32": DiTConfig(T=32),                                  # the same weights with twice the memory (1.6 s)
    "sharp": DiTConfig(patch=2, pos_ref=4, T=32),                                # same 180M with 4x more tokens: 4x the compute, 7 fps on an RTX 3050
    "large": DiTConfig(dim=1024, depth=16, heads=16),            # ~420M
    "pilot4": DiTConfig(dim=512, depth=8, heads=8),              # pilots: base vs sharp at a third of the size
    "pilot2": DiTConfig(dim=512, depth=8, heads=8, patch=2),
    "small": DiTConfig(dim=512, depth=8, heads=8, patch=2, T=12),  # ~55M
    "game": DiTConfig(patch=4, dim=512, depth=4, heads=8, T=8, qk="ln"),  # ~27M; few wide layers: browser GPUs pay per operation
    "tiny": DiTConfig(dim=64, depth=2, heads=4, patch=2, T=6),   # local smoke tests
}


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x):
        r = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return x * r.to(x.dtype) * self.w.to(x.dtype)


def rope_tables(n, d, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, d, 2).float() / d))
    ang = torch.outer(torch.arange(n).float(), inv)
    return ang.cos(), ang.sin()                                  # (n, d/2)


def apply_rope(x, cos, sin):
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, dim, heads, qk="rms"):
        super().__init__()
        self.h, self.hd = heads, dim // heads
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.qn, self.kn = (nn.LayerNorm(self.hd) if qk == "ln" else RMSNorm(self.hd) for _ in range(2))

    def forward(self, x, causal=False, rope=None, past_kv=None):
        B, L, D = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = self.qn(q), self.kn(k)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        kv = (k, v)
        if past_kv is not None:
            k, v = torch.cat([past_kv[0], k], 2), torch.cat([past_kv[1], v], 2)
        if causal and past_kv is None and L > 16:         # long memory: 12% faster per training step than the fused kernel (measured)
            later = torch.ones(L, L, dtype=torch.bool, device=x.device).triu(1)
            w = torch.matmul(q, k.transpose(-1, -2)) * self.hd ** -0.5
            o = torch.matmul(w.float().masked_fill(later, float("-inf")).softmax(-1).to(v.dtype), v)
        else:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=causal and past_kv is None and L > 1)
        return self.proj(o.transpose(1, 2).reshape(B, L, D)), kv


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class STBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio, qk="rms"):
        super().__init__()
        self.n1, self.n2, self.n3 = (nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6) for _ in range(3))
        self.sattn, self.tattn = Attention(dim, heads, qk), Attention(dim, heads, qk)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(approximate="tanh"), nn.Linear(hid, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim))

    def forward(self, x, c, rope, past_kv=None):
        B, T, N, D = x.shape
        s1, a1, g1, s2, a2, g2, s3, a3, g3 = self.ada(c).unsqueeze(2).chunk(9, dim=-1)   # (B,T,1,D)
        h, _ = self.sattn(modulate(self.n1(x), s1, a1).reshape(B * T, N, D))
        x = x + g1 * h.view(B, T, N, D)
        h = modulate(self.n2(x), s2, a2).permute(0, 2, 1, 3).reshape(B * N, T, D)
        h, kv = self.tattn(h, causal=True, rope=rope, past_kv=past_kv)
        x = x + g2 * h.view(B, N, T, D).permute(0, 2, 1, 3)
        x = x + g3 * self.mlp(modulate(self.n3(x), s3, a3))
        return x, kv


def sincos_2d(dim, nh, nw, ref_h=None, ref_w=None):
    """2D sin-cos position table. If the grid differs from the training grid (ref_h, ref_w),
    coordinates are rescaled so a higher-resolution fine-tune starts from interpolated positions."""
    ys = torch.arange(nh).float() * ((ref_h or nh) / nh)
    xs = torch.arange(nw).float() * ((ref_w or nw) / nw)
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    omega = 1.0 / 10000 ** (torch.arange(dim // 4).float() / (dim // 4))
    out = [f(p.flatten()[:, None] * omega[None]) for p in (x, y) for f in (torch.sin, torch.cos)]
    return torch.cat(out, dim=1)[None]                           # (1, nh*nw, dim)


class TimestepEmbed(nn.Module):
    def __init__(self, dim, freq=256):
        super().__init__()
        self.freq = freq
        self.mlp = nn.Sequential(nn.Linear(freq, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        half = self.freq // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / half)
        a = (t.float() * 1000)[:, None] * f[None]
        return self.mlp(torch.cat([a.cos(), a.sin()], dim=-1).to(self.mlp[0].weight.dtype))


class WorldModel(nn.Module):
    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.cfg = cfg
        D, p = cfg.dim, cfg.patch
        self.nh, self.nw = cfg.lat_h // p, cfg.lat_w // p
        self.patch = nn.Conv2d(cfg.zc, D, p, p)
        self._pos_cache = {}
        cos, sin = rope_tables(256, D // cfg.heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.t_emb = TimestepEmbed(D)
        self.a_emb = nn.Embedding(cfg.n_actions + 1, D)
        self.blocks = nn.ModuleList(STBlock(D, cfg.heads, cfg.mlp_ratio, cfg.qk) for _ in range(cfg.depth))
        self.final_norm = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(D, 2 * D))
        self.final = nn.Linear(D, p * p * cfg.zc)
        self.grad_ckpt = False
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        w = self.patch.weight
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.zeros_(self.patch.bias)
        nn.init.normal_(self.a_emb.weight, std=0.02)
        for m in self.t_emb.mlp:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
        for b in self.blocks:
            nn.init.zeros_(b.ada[-1].weight)
            nn.init.zeros_(b.ada[-1].bias)
        for m in (self.final_ada[-1], self.final):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    @property
    def null_action(self):
        return self.cfg.n_actions

    def _pos(self, nh, nw, device):
        key = (nh, nw, str(device))
        if key not in self._pos_cache:
            q = self.cfg.pos_ref or self.cfg.patch
            self._pos_cache[key] = sincos_2d(self.cfg.dim, nh, nw, self.cfg.lat_h // q, self.cfg.lat_w // q).to(device)
        return self._pos_cache[key]

    def _embed(self, x, t, a):
        B, T, C, H, W = x.shape
        h = self.patch(x.reshape(B * T, C, H, W))                # (B*T, D, nh, nw)
        nh, nw = h.shape[-2:]
        h = h.flatten(2).transpose(1, 2) + self._pos(nh, nw, h.device).to(self.patch.weight.dtype)
        c = self.t_emb(t.reshape(-1)).view(B, T, -1) + self.a_emb(a)
        return h.view(B, T, nh * nw, -1), c, (nh, nw)

    def _out(self, h, c, grid):
        B, T, N, D = h.shape
        shift, scale = self.final_ada(c).unsqueeze(2).chunk(2, dim=-1)
        o = self.final(modulate(self.final_norm(h), shift, scale))      # (B,T,N,p*p*C)
        (nh, nw), p, C = grid, self.cfg.patch, self.cfg.zc
        o = o.view(B, T, nh, nw, p, p, C).permute(0, 1, 6, 2, 4, 3, 5)
        return o.reshape(B, T, C, nh * p, nw * p)

    def _rope(self, start, length):
        if start + length > self.rope_cos.shape[0]:          # long streams: grow the table
            cos, sin = rope_tables(2 * (start + length), self.cfg.dim // self.cfg.heads)
            self.rope_cos, self.rope_sin = cos.to(self.rope_cos.device), sin.to(self.rope_sin.device)
        return self.rope_cos[start:start + length], self.rope_sin[start:start + length]

    def forward(self, x, t, a):
        """x (B,T,C,H,W) noisy latents, t (B,T) noise levels, a (B,T) actions -> velocity (B,T,C,H,W)."""
        h, c, grid = self._embed(x, t, a)
        rope = self._rope(0, x.shape[1])
        for blk in self.blocks:
            if self.grad_ckpt and self.training:
                h, _ = checkpoint(blk, h, c, rope, use_reentrant=False)
            else:
                h, _ = blk(h, c, rope)
        return self._out(h, c, grid)

    @torch.no_grad()
    def context_kv(self, x, t, a):
        """Run the context frames once; returns per-block temporal (k, v) to reuse while denoising."""
        h, c, _ = self._embed(x, t, a)
        rope = self._rope(0, x.shape[1])
        kvs = []
        for blk in self.blocks:
            h, kv = blk(h, c, rope)
            kvs.append(kv)
        return kvs

    @torch.no_grad()
    def step(self, x, t, a, kvs, pos=None, return_kv=False):
        """Predict velocity for ONE new frame x (B,1,C,H,W) that follows the cached context."""
        h, c, grid = self._embed(x, t, a)
        if pos is None:
            pos = kvs[0][0].shape[2] if kvs else 0
        new = []
        rope = self._rope(pos, 1)
        for blk, kv in zip(self.blocks, kvs if kvs else [None] * len(self.blocks)):
            h, nkv = blk(h, c, rope, past_kv=kv)
            new.append(nkv)
        v = self._out(h, c, grid)
        return (v, new) if return_kv else v


def dit_to_ckpt_cfg(cfg: DiTConfig) -> dict:
    return asdict(cfg)


def dit_from_cfg(d: dict) -> WorldModel:
    return WorldModel(DiTConfig(**d))


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
