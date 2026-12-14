"""Small slice-wise 2D U-Nets for CPU ensembles (needs torch)."""

from __future__ import annotations

import numpy as np


def _torch():
    import torch

    return torch


def build_unet(base: int = 16, depth: int = 3):
    """A plain 2D U-Net (1 input channel, 1 logit output)."""
    torch = _torch()
    nn = torch.nn

    def block(i, o):
        return nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1),
            nn.BatchNorm2d(o),
            nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1),
            nn.BatchNorm2d(o),
            nn.ReLU(inplace=True),
        )

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            chans = [base * 2**i for i in range(depth + 1)]
            self.down = nn.ModuleList()
            prev = 1
            for c in chans[:-1]:
                self.down.append(block(prev, c))
                prev = c
            self.mid = block(chans[-2], chans[-1])
            self.up = nn.ModuleList()
            self.dec = nn.ModuleList()
            for c in reversed(chans[:-1]):
                self.up.append(nn.ConvTranspose2d(c * 2, c, 2, stride=2))
                self.dec.append(block(c * 2, c))
            self.out = nn.Conv2d(chans[0], 1, 1)
            self.pool = nn.MaxPool2d(2)

        def forward(self, x):
            skips = []
            for d in self.down:
                x = d(x)
                skips.append(x)
                x = self.pool(x)
            x = self.mid(x)
            for up, dec, s in zip(self.up, self.dec, reversed(skips), strict=True):
                x = up(x)
                x = dec(torch.cat([x, s], 1))
            return self.out(x)

    return UNet()


def _pad_to(x: np.ndarray, mult: int) -> tuple[np.ndarray, tuple[int, int]]:
    h, w = x.shape[-2:]
    ph, pw = (-h) % mult, (-w) % mult
    pad = [(0, 0)] * (x.ndim - 2) + [(0, ph), (0, pw)]
    return np.pad(x, pad), (h, w)


def train_member(
    images: list[np.ndarray],
    masks: list[np.ndarray],
    seed: int,
    base: int = 16,
    depth: int = 3,
    epochs: int = 6,
    batch: int = 16,
    lr: float = 2e-3,
    empty_fraction: float = 0.2,
):
    """Train one ensemble member on axial slices (z = last axis). Only ``seed`` differs between
    members of one architecture: weight initialisation, slice sampling order and augmentation."""
    torch = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for img, m in zip(images, masks, strict=True):
        for z in range(img.shape[2]):
            has = m[:, :, z].any()
            if has or rng.random() < empty_fraction:
                xs.append(img[:, :, z])
                ys.append(m[:, :, z])
    hmax = max(a.shape[0] for a in xs)
    wmax = max(a.shape[1] for a in xs)

    def pad(a):  # zero = air after scaling; pads smaller crops to a common size
        return np.pad(a, ((0, hmax - a.shape[0]), (0, wmax - a.shape[1])))

    x = np.stack([pad(a) for a in xs])[:, None].astype(np.float32)
    y = np.stack([pad(a) for a in ys])[:, None].astype(np.float32)
    mult = 2**depth
    x, _ = _pad_to(x, mult)
    y, _ = _pad_to(y, mult)
    net = build_unet(base, depth)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bce = torch.nn.BCEWithLogitsLoss()
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    net.train()
    for _ in range(epochs):
        order = torch.from_numpy(rng.permutation(len(xt)))
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            xb, yb = xt[idx], yt[idx]
            if rng.random() < 0.5:
                xb, yb = xb.flip(-1), yb.flip(-1)
            logit = net(xb)
            p = torch.sigmoid(logit)
            inter = (p * yb).sum()
            dl = 1 - (2 * inter + 1) / (p.sum() + yb.sum() + 1)
            loss = bce(logit, yb) + dl
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    net.eval()
    return net


def predict_volume(net, image: np.ndarray, depth: int = 3, batch: int = 32) -> np.ndarray:
    """Slice-wise foreground probabilities for a (X, Y, Z) volume."""
    torch = _torch()
    x = np.moveaxis(image, 2, 0)[:, None].astype(np.float32)
    x, (h, w) = _pad_to(x, 2**depth)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(torch.sigmoid(net(torch.from_numpy(x[i : i + batch]))).numpy())
    p = np.concatenate(out)[:, 0, :h, :w]
    return np.moveaxis(p, 0, 2).astype(np.float32)
