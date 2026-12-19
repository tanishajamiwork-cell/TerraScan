"""Mirror Ring Convolution (MRC) and Global Information-Aware Module (GIAM).

Faithful re-implementation of Zhao et al., "A Fast Target Detection Model for Remote Sensing Images Leveraging
Roofline Analysis on Edge Computing Devices", IEEE JSTARS 17, 2024 (Sec. III-B, Fig. 4-5, Eq. 3-5).

MRC-H (MRC-W is the same along the width axis):
    x  = LN(PE(LN(x)))                       Eq. 4, with PE(x) = x + PC (Eq. 3), PC a learned C x H x 1 code
    x' = concat([x, flip_H(x)], dim=H)       "copied, mirrored and spliced" -> C x 2H x W ("cylinder")
    y  = DepthwiseConv_{H x 1}(x')[:, :, :H] per-channel global strip kernel of length H, no padding
This is the paper's text taken literally ("copied, mirrored, and spliced to create a cylindrical surface", C x 2H x W,
kernel C x H x 1, "performed N times"). Measured receptive field (tests/test_pipeline.py): output row i sees rows
i..H-1 directly plus their mirror images, i.e. max(H - i, i) distinct rows -- the whole column only for i = 0,
half of it in the middle, 75% on average for H = 16. The paper's claim that MRC extracts "the global information of
one row" therefore holds only partly for the mirrored splice; a plain ring splice concat([x, x]) (as in ParC-Net)
would give every output the full column. We keep the literal version because the P1/P3 models were trained with it;
the ring variant is noted as future work. Built only from convolutions (no self-attention), so it deploys well on
edge accelerators.

GIAM (Fig. 5):
    g = concat([MRC_W(x), MRC_H(x)]) -> FFN -> SAM (Eq. 5: conv(concat(max_c, mean_c)), sigmoid) -> + x -> CAM (ECA)

The paper does not say how the global kernel behaves when the feature map size changes at inference time. Here the
learned kernel and positional code are resized (linear interpolation) to the current H / W, as in ParC-Net; with our
fixed-size tiled inference the sizes match training exactly and no interpolation happens.

These modules are not part of Ultralytics; `register()` injects them so model YAMLs can reference `GIAM`.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class LayerNorm2d(nn.Module):
    """LayerNorm over the channel dimension of an NCHW tensor (per spatial position)."""

    def __init__(self, c: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return x * self.weight[:, None, None] + self.bias[:, None, None]


class MRC(nn.Module):
    """Mirror Ring Convolution along one axis.

    Args:
        c: channels.
        n: nominal feature-map length along the convolution axis at training resolution (kernel length).
        axis: "h" for MRC-H (global along height), "w" for MRC-W (global along width).
    """

    def __init__(self, c: int, n: int, axis: str = "h"):
        super().__init__()
        assert axis in ("h", "w")
        self.axis, self.n = axis, n
        self.ln1, self.ln2 = LayerNorm2d(c), LayerNorm2d(c)
        # Positional code PC (Eq. 3): C x N x 1 for MRC-H, C x 1 x N for MRC-W, broadcast along the other axis.
        shape = (1, c, n, 1) if axis == "h" else (1, c, 1, n)
        self.pc = nn.Parameter(torch.zeros(shape))
        nn.init.trunc_normal_(self.pc, std=0.02)
        # Per-channel (group) global strip kernel: C x N x 1 (MRC-H) or C x 1 x N (MRC-W).
        self.weight = nn.Parameter(torch.empty(c, 1, *shape[2:]))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(c))

    def _resize(self, t: torch.Tensor, length: int) -> torch.Tensor:
        if self.axis == "h":
            return t if t.shape[-2] == length else F.interpolate(t, size=(length, 1), mode="bilinear", align_corners=False)
        return t if t.shape[-1] == length else F.interpolate(t, size=(1, length), mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[-2] if self.axis == "h" else x.shape[-1]
        dim = 2 if self.axis == "h" else 3
        x = self.ln2(self.ln1(x) + self._resize(self.pc, length))  # Eq. 4
        x = torch.cat([x, torch.flip(x, dims=[dim])], dim=dim)  # mirror + splice -> 2N along axis
        w = self._resize(self.weight, length)
        y = F.conv2d(x, w, self.bias, groups=x.shape[1])  # output length 2N - N + 1 = N + 1
        return y[:, :, :length] if self.axis == "h" else y[:, :, :, :length]


class GIAM(nn.Module):
    """Global Information-Aware Module (Fig. 5). Channel-preserving: c_out == c_in.

    Args:
        c: input/output channels.
        n: feature-map side length at training resolution (e.g. 32 for stride-32 features of a 1024 input).
        e: FFN expansion ratio.
    """

    def __init__(self, c: int, n: int, e: float = 2.0):
        super().__init__()
        self.mrc_w, self.mrc_h = MRC(c, n, "w"), MRC(c, n, "h")
        h = int(c * e)
        self.ffn = nn.Sequential(nn.Conv2d(2 * c, h, 1, bias=False), nn.BatchNorm2d(h), nn.SiLU(),
                                 nn.Conv2d(h, c, 1, bias=False), nn.BatchNorm2d(c))
        self.sam = nn.Conv2d(2, 1, 7, padding=3, bias=False)  # Eq. 5 dimensionality reduction
        k = int(abs((math.log2(c) + 1) / 2)) | 1  # ECA kernel size
        self.cam = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.ffn(torch.cat([self.mrc_w(x), self.mrc_h(x)], 1))
        a = torch.sigmoid(self.sam(torch.cat([g.amax(1, keepdim=True), g.mean(1, keepdim=True)], 1)))
        y = x + g * a
        s = y.mean((2, 3)).unsqueeze(1)  # B x 1 x C
        s = torch.sigmoid(self.cam(s)).transpose(1, 2).unsqueeze(-1)  # B x C x 1 x 1
        return y * s


def register() -> None:
    """Make `GIAM` / `MRC` resolvable by name in Ultralytics model YAMLs."""
    from ultralytics.nn import tasks

    tasks.GIAM = GIAM
    tasks.MRC = MRC


if __name__ == "__main__":  # quick self-test
    x = torch.randn(2, 64, 32, 32)
    m = GIAM(64, 32)
    print("GIAM out", m(x).shape, "params", sum(p.numel() for p in m.parameters()))
    print("GIAM at 40x40 (interpolated kernel)", m(torch.randn(1, 64, 40, 40)).shape)
    # global receptive field check: gradient of one output pixel w.r.t. input along its column
    xi = torch.zeros(1, 4, 16, 16, requires_grad=True)
    MRC(4, 16, "h")(xi)[0, 0, 0, 5].backward()
    col_nonzero = (xi.grad[0, 0, :, 5] != 0).sum().item()
    print(f"MRC-H: output (0,5) depends on {col_nonzero}/16 pixels of column 5")
