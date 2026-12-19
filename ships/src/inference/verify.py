"""Second-stage "is this really a ship?" check (added 13 Dec 2026, after a container-terminal upload in which a pier
and a container quay were counted as ships).

Why: the detector looks at a 1024 px tile and boxes anything long, thin and ship-coloured. Piers, quays with stacked
containers and lines of trucks fit that description. A second, small CNN looks at each counted box once more, with
some surroundings around it (water beside a hull, quay beside a pier), and gives P(ship). Boxes below a cut-off
are not counted (drawn grey on the website, like mini boats).

Training data (src/eval/train_verifier.py): DOTA official-train tiles only --
  ships   : labelled DOTA ships + detector boxes that match a ship (IoU >= 0.5);
  not ship: labelled harbors (quays, piers), large vehicles, storage tanks, bridges, small vehicles, detector boxes
            on train tiles that match no ship (IoU < 0.1), and random background patches.
The cut-off is chosen on the DOTA val scenes (max F1, as for the detector threshold); test is evaluated once.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

CROP_H, CROP_W = 40, 112      # long side of the box runs horizontally
CTX = 1.25                    # crop covers 1.25x the box length; width = length * CROP_H / CROP_W (or more)
WEIGHTS = Path(__file__).resolve().parents[2] / "weights" / "verifier" / "verifier.pt"


def rect_of(poly: np.ndarray) -> tuple[np.ndarray, float, float, np.ndarray]:
    """centre, long side, short side, unit vector along the long side of a 4-point box."""
    p = np.asarray(poly, np.float64).reshape(4, 2)
    e0, e1 = p[1] - p[0], p[2] - p[1]
    l0, l1 = np.linalg.norm(e0), np.linalg.norm(e1)
    u = e0 / max(l0, 1e-6) if l0 >= l1 else e1 / max(l1, 1e-6)
    return p.mean(0), max(l0, l1), min(l0, l1), u


def crop(img: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Rotated crop around a box, long side horizontal, with context; CROP_H x CROP_W x 3 uint8 (BGR)."""
    c, L, W, u = rect_of(poly)
    L = max(L, 8.0)
    cl = L * CTX
    cw = max(cl * CROP_H / CROP_W, W * 1.6)
    v = np.array([-u[1], u[0]])
    src = np.float32([c - u * cl / 2 - v * cw / 2, c + u * cl / 2 - v * cw / 2, c + u * cl / 2 + v * cw / 2])
    dst = np.float32([[0, 0], [CROP_W, 0], [CROP_W, CROP_H]])
    M = cv2.getAffineTransform(src, dst)
    return cv2.warpAffine(img, M, (CROP_W, CROP_H), flags=cv2.INTER_AREA if L > CROP_W else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


class VerifierNet(nn.Module):
    """Small CNN. GroupNorm, not BatchNorm: with BatchNorm the first version scored ships 88% right in training
    mode but 35% in eval mode (running statistics did not match), GroupNorm behaves the same in both."""

    def __init__(self):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.GroupNorm(8, o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.GroupNorm(8, o), nn.ReLU(inplace=True))
        self.f = nn.Sequential(blk(3, 32), nn.MaxPool2d(2), blk(32, 64), nn.MaxPool2d(2), blk(64, 128),
                               nn.MaxPool2d(2), blk(128, 192), nn.AdaptiveAvgPool2d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(192, 1))

    def forward(self, x):
        return self.head(self.f(x)).squeeze(1)


def to_tensor(crops: np.ndarray) -> torch.Tensor:
    """N x H x W x 3 uint8 BGR -> N x 3 x H x W float, per-crop standardised (removes scene brightness)."""
    x = torch.from_numpy(crops[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255.0
    m = x.mean((1, 2, 3), keepdim=True)
    s = x.std((1, 2, 3), keepdim=True).clamp_min(0.02)
    return (x - m) / s


_net: VerifierNet | None = None


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load(path: Path = WEIGHTS) -> VerifierNet:
    global _net
    if _net is None:
        net = VerifierNet()
        net.load_state_dict(torch.load(path, map_location="cpu"))
        _net = net.eval().to(device())
    return _net


def available() -> bool:
    return WEIGHTS.exists()


@torch.no_grad()
def ship_prob(img: np.ndarray, polys, net: VerifierNet | None = None, batch: int = 256) -> np.ndarray:
    """P(ship) for each box (4 x 2 polygons in image pixels). Mean over the crop and its 180-degree flip."""
    polys = list(polys)
    if not polys:
        return np.zeros(0)
    net = net or load()
    dev = next(net.parameters()).device
    crops = np.stack([crop(img, p) for p in polys])
    out = []
    for i in range(0, len(crops), batch):
        x = to_tensor(crops[i:i + batch]).to(dev)
        p = (torch.sigmoid(net(x)) + torch.sigmoid(net(torch.flip(x, (2, 3))))) / 2
        out.append(p.cpu().numpy())
    return np.concatenate(out)
