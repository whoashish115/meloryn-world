"""Real-time play: the same maths as StreamSampler + decoding, without Python's cost per GPU operation.

A frame of the 180M model is thousands of small GPU operations, and on a desktop the CPU spends longer launching them
than the GPU spends computing. So the whole frame (denoising steps, cache update, decoding) is recorded once as one
CUDA graph and replayed. Three more savings: half-precision layers (the running sum and norms stay in 32 bits, as in
training), the action/noise modulation computed once for every (step, action) pair, and a ring buffer for past
keys/values (temporal attention does not care about the order of its keys; their positions are already inside them).
"""
import torch
import torch.nn.functional as F

from wm.dit import apply_rope


class FastStream:
    def __init__(self, model, vae, steps=1, ctx_t=0.04, dtype=None, graph=None):
        """Takes over `model` and `vae` (converts them to `dtype` in place)."""
        p = next(model.parameters())
        self.dev, cuda = p.device, p.device.type == "cuda"
        self.dt = dtype or ((torch.bfloat16 if torch.version.hip or torch.cuda.get_device_capability()[0] >= 8 else torch.float16) if cuda else torch.float32)
        self.m, self.v, self.steps, self.ctx_t, c = model, vae, steps, ctx_t, model.cfg
        self.cfg = c
        kw = dict(device=self.dev)
        with torch.no_grad():
            model.float()
            ts = torch.tensor([1 - i / steps for i in range(steps)] + [ctx_t], **kw)
            emb = model.t_emb(ts)[:, None] + model.a_emb(torch.arange(c.n_actions, **kw))[None]            # (S, A, D)
            self.mods = torch.stack([b.ada(emb) for b in model.blocks], 2).view(*emb.shape[:2], c.depth, 9, c.dim)
            self.fmods = model.final_ada(emb).view(*emb.shape[:2], 2, c.dim)
            self.pos_emb = model._pos(model.nh, model.nw, self.dev)[0]
        model.to(self.dt)
        vae.to(self.dt)
        vae.dec.to(memory_format=torch.channels_last)
        self.mean, self.std = vae.z_mean.float(), vae.z_std.float()
        self.N, self.hd = model.nh * model.nw, c.dim // c.heads
        lat = (1, c.zc, c.lat_h, c.lat_w)
        self.K = [torch.zeros(self.N, c.heads, c.T, self.hd, dtype=self.dt, **kw) for _ in model.blocks]
        self.V = [torch.zeros_like(k) for k in self.K]
        self.slot, self.act = torch.zeros(1, dtype=torch.long, **kw), torch.zeros(1, dtype=torch.long, **kw)
        self.cos, self.sin = (torch.zeros(1, self.hd // 2, dtype=self.dt, **kw) for _ in range(2))
        self.n0, self.n1 = torch.zeros(lat, **kw), torch.zeros(lat, **kw)
        self.z = torch.zeros(lat, **kw)
        self.idx = torch.zeros(1, 4 * c.lat_h, 4 * c.lat_w, dtype=torch.uint8, **kw)
        self.inv = 1.0 / (10000.0 ** (torch.arange(0, self.hd, 2, dtype=torch.float64) / self.hd))
        self.pos, self.graph = 0, None
        if cuda and graph is not False:
            with torch.no_grad():
                for _ in range(3):
                    self._frame()
                torch.cuda.synchronize()
                try:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        self._frame()
                    self.graph = g
                except RuntimeError as e:             # same result without it, just slower
                    print(f"no graph capture on this GPU ({str(e)[:120]}); running operation by operation", flush=True)

    def _block(self, b, x, m, K, V):
        c, N, dt = self.cfg, self.N, self.dt
        s1, a1, g1, s2, a2, g2, s3, a3, g3 = m.unbind(0)
        q, k, v = b.sattn.qkv((b.n1(x) * (1 + a1) + s1).to(dt)).view(1, N, 3, c.heads, self.hd).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(b.sattn.qn(q), b.sattn.kn(k), v)
        x = x + g1 * b.sattn.proj(o.transpose(1, 2).reshape(N, c.dim))
        q, k, v = b.tattn.qkv((b.n2(x) * (1 + a2) + s2).to(dt)).view(N, 1, 3, c.heads, self.hd).permute(2, 0, 3, 1, 4)
        K.index_copy_(2, self.slot, apply_rope(b.tattn.kn(k), self.cos, self.sin))
        V.index_copy_(2, self.slot, v.contiguous())
        # 576 tiny attentions (1 query, T keys): a plain batched product is 4x faster here than the fused kernels
        w = torch.matmul(apply_rope(b.tattn.qn(q), self.cos, self.sin), K.transpose(-1, -2)) * self.hd ** -0.5
        o = torch.matmul(w.float().softmax(-1).to(dt), V)
        x = x + g2 * b.tattn.proj(o.reshape(N, c.dim))
        return x + g3 * b.mlp((b.n3(x) * (1 + a3) + s3).to(dt))

    def _net(self, x, s, out=True):
        """x (1,C,H,W) noisy frame at noise level number s -> velocity; leaves this frame's keys/values in the ring."""
        m, c, p = self.m, self.cfg, self.cfg.patch
        h = m.patch(x.to(self.dt)).flatten(2)[0].transpose(0, 1).float() + self.pos_emb
        mods = self.mods[s].index_select(0, self.act)[0]
        for i, b in enumerate(m.blocks):
            h = self._block(b, h, mods[i], self.K[i], self.V[i])
        if not out:
            return None
        shift, scale = self.fmods[s].index_select(0, self.act)[0].unbind(0)
        o = m.final((m.final_norm(h) * (1 + scale) + shift).to(self.dt)).float()
        o = o.view(m.nh, m.nw, p, p, c.zc).permute(4, 0, 2, 1, 3)
        return o.reshape(1, c.zc, c.lat_h, c.lat_w)

    def _frame(self):
        x = self.n0
        for i in range(self.steps):
            x = x - self._net(x, i) / self.steps
        self._net((1 - self.ctx_t) * x + self.ctx_t * self.n1, self.steps, out=False)
        self.slot.copy_((self.slot + 1) % self.cfg.T)
        self.z.copy_(x)
        y = (x * self.std[None, :, None, None] + self.mean[None, :, None, None]).to(self.dt, memory_format=torch.channels_last)
        self.idx.copy_(self.v.decode(y).argmax(1).to(torch.uint8))

    @torch.no_grad()
    def reset(self, ctx, ctx_a, noise=None):
        """ctx (1, T-1, C, H, W) normalised latents of real frames, ctx_a (1, T-1) their actions."""
        noise = torch.randn_like(ctx) if noise is None else noise
        Tc = ctx_a.shape[1]
        assert Tc == self.cfg.T - 1
        x = ((1 - self.ctx_t) * ctx + self.ctx_t * noise).to(self.dt)
        kv = self.m.context_kv(x, torch.full((1, Tc), self.ctx_t, device=self.dev, dtype=self.dt), ctx_a)
        for K, V, (k, v) in zip(self.K, self.V, kv):
            K[:, :, :Tc].copy_(k)
            V[:, :, :Tc].copy_(v)
        self.slot.fill_(Tc)
        self.pos = Tc

    @torch.no_grad()
    def frame(self, action, n0=None, n1=None):
        """Dream one frame for `action`; returns (144, 256) uint8 palette indices."""
        ang = self.pos * self.inv
        self.cos.copy_(ang.cos()[None])
        self.sin.copy_(ang.sin()[None])
        self.act.fill_(int(action))
        for buf, given in ((self.n0, n0), (self.n1, n1)):
            buf.normal_() if given is None else buf.copy_(given)
        self.graph.replay() if self.graph is not None else self._frame()
        self.pos += 1
        return self.idx[0].cpu().numpy()

    @torch.no_grad()
    def encode(self, frames):
        """(T, 144, 256) uint8 frames (numpy) -> (1, T, C, H, W) normalised latents."""
        x = torch.from_numpy(frames).to(self.dev)
        mu = self.v.enc(self.v.to_rgb(x).to(self.dt)).chunk(2, dim=1)[0].float()
        return ((mu - self.mean[None, :, None, None]) / self.std[None, :, None, None])[None]
