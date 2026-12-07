"""A small text-to-image diffusion model on Fashion-MNIST, from scratch.

DDPM (Ho et al. 2020) with a class-conditioned U-Net and classifier-free
guidance (Ho & Salimans 2022). The 'text' is one word mapped to a label.

    python diffusion.py train            # ~12 min on an M2
    python diffusion.py sample sneaker bag dress --w 3
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from common import CLASSES, HERE, device, load, word_to_class

T = 400
NULL = 10  # the "no prompt" label used for classifier-free guidance
betas = torch.linspace(1e-4, 0.02, T)
alphas = 1.0 - betas
alpha_bar = torch.cumprod(alphas, 0)


# --- Model --------------------------------------------------------------------

def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10_000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], 1)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, emb: int) -> None:
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.e = nn.Linear(emb, cout)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x))) + self.e(e)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """28 -> 14 -> 7 and back, with skip connections. Time and prompt enter every block."""

    def __init__(self, ch: int = 32, emb: int = 128) -> None:
        super().__init__()
        self.emb_dim = emb
        self.t_mlp = nn.Sequential(nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.label = nn.Embedding(11, emb)
        self.inp = nn.Conv2d(1, ch, 3, padding=1)
        self.d1 = ResBlock(ch, ch, emb)
        self.d2 = ResBlock(ch, ch * 2, emb)
        self.d3 = ResBlock(ch * 2, ch * 2, emb)
        self.mid = ResBlock(ch * 2, ch * 2, emb)
        self.u3 = ResBlock(ch * 4, ch * 2, emb)
        self.u2 = ResBlock(ch * 4, ch, emb)
        self.u1 = ResBlock(ch * 2, ch, emb)
        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, 1, 3, padding=1))

    def forward(self, x, t, y):
        e = self.t_mlp(timestep_embedding(t, self.emb_dim)) + self.label(y)
        h1 = self.d1(self.inp(x), e)                     # 28x28
        h2 = self.d2(F.avg_pool2d(h1, 2), e)             # 14x14
        h3 = self.d3(F.avg_pool2d(h2, 2), e)             # 7x7
        m = self.mid(h3, e)
        u = self.u3(torch.cat([m, h3], 1), e)
        u = self.u2(torch.cat([F.interpolate(u, scale_factor=2), h2], 1), e)
        u = self.u1(torch.cat([F.interpolate(u, scale_factor=2), h1], 1), e)
        return self.out(u)


# --- Training: predict the noise that was added -------------------------------

def train(epochs: int = 10, p_uncond: float = 0.1) -> None:
    torch.manual_seed(0)
    dev = device()
    x, y = load("train")
    model = UNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), 2e-4)
    ab = alpha_bar.to(dev)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters on {dev}")
    for ep in range(epochs):
        perm, total, start = torch.randperm(len(x)), 0.0, time.time()
        for i in range(0, len(x), 128):
            idx = perm[i:i + 128]
            x0, c = x[idx].to(dev), y[idx].to(dev)
            c = torch.where(torch.rand(len(c), device=dev) < p_uncond, NULL, c)  # drop the prompt
            t = torch.randint(0, T, (len(x0),), device=dev)
            eps = torch.randn_like(x0)
            a = ab[t][:, None, None, None]
            xt = a.sqrt() * x0 + (1 - a).sqrt() * eps    # x_t = sqrt(ab) x0 + sqrt(1-ab) eps
            loss = F.mse_loss(model(xt, t, c), eps)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(idx)
        print(f"epoch {ep + 1}/{epochs}  loss {total / len(x):.4f}  {time.time() - start:.0f}s", flush=True)
        torch.save(model.state_dict(), HERE / "diffusion.pt")


# --- Sampling: start from static, remove noise step by step -------------------

def load_model(dev) -> UNet:
    m = UNet().to(dev)
    m.load_state_dict(torch.load(HERE / "diffusion.pt", map_location=dev))
    return m.eval()


@torch.no_grad()
def sample(model, labels: torch.Tensor, w: float = 3.0, seed: int = 0, keep_every: int = 0):
    """Returns final images in [-1, 1]; with keep_every, also the intermediate frames."""
    dev = labels.device
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(len(labels), 1, 28, 28, generator=g).to(dev)
    null = torch.full_like(labels, NULL)
    frames = []
    for i in reversed(range(T)):
        t = torch.full((len(x),), i, device=dev, dtype=torch.long)
        eps_c, eps_u = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([labels, null])).chunk(2)
        eps = (1 + w) * eps_c - w * eps_u                # classifier-free guidance
        a, ab = alphas[i].item(), alpha_bar[i].item()
        x = (x - (1 - a) / math.sqrt(1 - ab) * eps) / math.sqrt(a)
        if i > 0:
            x = x + betas[i].sqrt().item() * torch.randn(x.shape, generator=g).to(dev)
        if keep_every and (i % keep_every == 0 or i == T - 1):
            frames.append(x.clamp(-1, 1).cpu())
    return x.clamp(-1, 1).cpu(), frames


def to_grid(imgs: torch.Tensor, nrow: int, pad: int = 2) -> Image.Image:
    imgs = ((imgs + 1) * 127.5).round().clamp(0, 255).byte().squeeze(1).numpy()
    n, h, w = imgs.shape
    rows = math.ceil(n / nrow)
    grid = np.full((rows * (h + pad) + pad, nrow * (w + pad) + pad), 255, np.uint8)
    for k, im in enumerate(imgs):
        r, c = divmod(k, nrow)
        grid[pad + r * (h + pad): pad + r * (h + pad) + h, pad + c * (w + pad): pad + c * (w + pad) + w] = im
    return Image.fromarray(grid)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train"); tr.add_argument("--epochs", type=int, default=10)
    sp = sub.add_parser("sample"); sp.add_argument("words", nargs="+")
    sp.add_argument("--w", type=float, default=3.0); sp.add_argument("--n", type=int, default=8)
    sp.add_argument("--out", default="samples.png")
    args = ap.parse_args()
    if args.cmd == "train":
        train(args.epochs)
        return
    dev = device()
    model = load_model(dev)
    labels = torch.tensor([word_to_class(w) for w in args.words for _ in range(args.n)], device=dev)
    imgs, _ = sample(model, labels, args.w)
    to_grid(imgs, args.n).resize((args.n * 30 * 3, len(args.words) * 30 * 3), Image.NEAREST).save(HERE / args.out)
    print(f"saved {HERE / args.out}  (rows: {', '.join(args.words)}; guidance w={args.w})")


if __name__ == "__main__":
    main()
