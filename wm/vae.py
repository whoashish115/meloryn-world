"""Frame tokenizer: 256x144 palette frame  <->  8x36x64 continuous latent (4x downsample).

The decoder outputs logits over the game palette per pixel (cross-entropy), so decoded
frames are always crisp pixel art instead of blurry RGB.
"""
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from game import PALETTE, N_COLORS


@dataclass
class VAEConfig:
    ch: tuple = (64, 128, 256)
    n_res: int = 2
    zc: int = 8
    n_colors: int = N_COLORS
    dec_ch: tuple = None     # decoder widths if different: it runs every played frame, the encoder does not


VAE_CONFIGS = {
    "base": VAEConfig(ch=(32, 64, 128), n_res=1),  # encodes every training frame and decodes every played one: keep it light
    "game": VAEConfig(ch=(16, 32, 64), n_res=1),  # light decoder for the browser game
    "tiny": VAEConfig(ch=(32, 32, 64), n_res=1),   # for local smoke tests
}


def _gn(c):
    return nn.GroupNorm(min(32, c), c, eps=1e-6)


class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.n1, self.c1 = _gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = _gn(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return self.skip(x) + h


class Encoder(nn.Module):
    def __init__(self, cfg: VAEConfig):
        super().__init__()
        self.conv_in = nn.Conv2d(3, cfg.ch[0], 3, padding=1)
        layers, cin = [], cfg.ch[0]
        for i, c in enumerate(cfg.ch):
            for _ in range(cfg.n_res):
                layers.append(ResBlock(cin, c))
                cin = c
            if i < len(cfg.ch) - 1:
                layers.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
        layers += [ResBlock(cin, cin)]
        self.body = nn.Sequential(*layers)
        self.norm, self.conv_out = _gn(cin), nn.Conv2d(cin, 2 * cfg.zc, 3, padding=1)

    def forward(self, x):
        return self.conv_out(F.silu(self.norm(self.body(self.conv_in(x)))))


class Decoder(nn.Module):
    def __init__(self, cfg: VAEConfig):
        super().__init__()
        ch = list(reversed(cfg.dec_ch or cfg.ch))
        self.conv_in = nn.Conv2d(cfg.zc, ch[0], 3, padding=1)
        layers, cin = [ResBlock(ch[0], ch[0])], ch[0]
        for i, c in enumerate(ch):
            for _ in range(cfg.n_res):
                layers.append(ResBlock(cin, c))
                cin = c
            if i < len(ch) - 1:
                layers += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c, c, 3, padding=1)]
        self.body = nn.Sequential(*layers)
        self.norm, self.conv_out = _gn(cin), nn.Conv2d(cin, cfg.n_colors, 3, padding=1)

    def forward(self, z):
        return self.conv_out(F.silu(self.norm(self.body(self.conv_in(z)))))


class FrameVAE(nn.Module):
    def __init__(self, cfg: VAEConfig):
        super().__init__()
        self.cfg = cfg
        self.enc, self.dec = Encoder(cfg), Decoder(cfg)
        pal = torch.tensor(PALETTE, dtype=torch.float32) / 127.5 - 1.0
        self.register_buffer("palette", pal)                     # (n_colors, 3) in [-1, 1]
        self.register_buffer("z_mean", torch.zeros(cfg.zc))
        self.register_buffer("z_std", torch.ones(cfg.zc))

    def to_rgb(self, idx):
        """uint8 indices (..., H, W) -> float RGB (..., 3, H, W) in [-1, 1]."""
        return self.palette[idx.long()].movedim(-1, -3)

    def encode(self, idx):
        mu, logvar = self.enc(self.to_rgb(idx)).chunk(2, dim=1)
        return mu, logvar.clamp(-30, 10)

    def decode(self, z):
        return self.dec(z)

    def forward(self, idx):
        mu, logvar = self.encode(idx)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        logits = self.decode(z)
        kl = 0.5 * (mu.float() ** 2 + logvar.float().exp() - 1.0 - logvar.float()).mean()
        return logits, kl

    # --- normalised latent interface used by the world model ---------------
    def encode_norm(self, idx):
        """(..., H, W) uint8 -> (..., zc, h, w) normalised latents (≈ zero mean, unit std)."""
        lead = idx.shape[:-2]
        mu, _ = self.encode(idx.reshape(-1, *idx.shape[-2:]))
        z = (mu.float() - self.z_mean[:, None, None]) / self.z_std[:, None, None]
        return z.reshape(*lead, *z.shape[1:])

    def decode_norm(self, z):
        """(..., zc, h, w) normalised latents -> (..., H, W) uint8 palette indices."""
        lead = z.shape[:-3]
        z = z.reshape(-1, *z.shape[-3:]).float() * self.z_std[:, None, None] + self.z_mean[:, None, None]
        logits = self.decode(z.to(next(self.dec.parameters()).dtype))
        return logits.argmax(1).to(torch.uint8).reshape(*lead, *logits.shape[-2:])


def vae_to_ckpt(vae: FrameVAE) -> dict:
    return {"config": asdict(vae.cfg), "state": vae.state_dict()}


def vae_from_ckpt(ck: dict) -> FrameVAE:
    cfg = dict(ck["config"])
    cfg["ch"] = tuple(cfg["ch"])
    cfg["dec_ch"] = tuple(cfg["dec_ch"]) if cfg.get("dec_ch") else None
    saved = ck["state"]["palette"].float()
    current = torch.tensor(PALETTE, dtype=torch.float32) / 127.5 - 1.0
    if saved.shape != current.shape or not torch.allclose(saved, current, atol=1e-4):
        raise RuntimeError(
            "The game's colors changed since this tokenizer (VAE) was trained "
            f"({saved.shape[0]} -> {current.shape[0]} palette colors). Retrain it with "
            "`python -m wm.train vae ...` (or revert the art change). Any world model trained on the "
            "old tokenizer must be retrained too.")
    vae = FrameVAE(VAEConfig(**cfg))
    vae.load_state_dict(ck["state"])
    return vae.eval().requires_grad_(False)
