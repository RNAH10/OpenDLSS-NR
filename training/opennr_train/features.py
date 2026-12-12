"""The 16 input lanes (docs/network.md "Inputs and outputs") and field padding.

Lane order: 0-2 Gaussian noise, 3 constant 1, 4-6 the centred display proxy, 7-9 the centred reprojected history
(a copy of 4-6 when there is none), 10 style / 128, 11 local tone, 12-14 structure / skin / auto-mask, 15 zero.

The runtime derives the noise from a hash of the padded pixel coordinate and a per-frame seed. Training uses
torch's generator; matching shaders/preprocess.comp's hash only matters for parity fixtures, see export.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class Conditioning:
    style: int = 0
    local_tone: float = 0.0
    structure: float = 1.0
    skin: float = -1.0  # -1: follow structure (the model's own default)
    auto_mask: float = 1.0

    def lanes(self) -> list[float]:
        skin = self.structure if self.skin < 0 else self.skin
        return [self.style / 128.0, self.local_tone, self.structure, skin, self.auto_mask]


def centre(code: torch.Tensor) -> torch.Tensor:
    """sRGB code value 0..1 -> the centred lane value, with the runtime's f16 rounding steps."""
    return ((code.half() - 0.5) * 0.125).half().float()


def build_features(proxy: torch.Tensor, history: torch.Tensor | None, cond: Conditioning,
                   generator: torch.Generator | None = None) -> torch.Tensor:
    """proxy, history: [B, 3, H, W] sRGB code values in 0..1. Returns [B, 16, H, W] float32."""
    B, _, H, W = proxy.shape
    dev = proxy.device
    # A generator, when given, must live on proxy's device.
    noise = torch.randn((B, 3, H, W), generator=generator, device=dev)
    one = torch.ones((B, 1, H, W), device=dev)
    p = centre(proxy)
    h = p if history is None else centre(history)
    c = torch.tensor(cond.lanes(), device=dev, dtype=torch.float32).view(1, 5, 1, 1).expand(B, 5, H, W)
    zero = torch.zeros((B, 1, H, W), device=dev)
    return torch.cat([noise, one, p, h, c, zero], dim=1)


def pad_to_field(x: torch.Tensor, multiple: int) -> tuple[torch.Tensor, tuple[int, int]]:
    """Mirror-pad [B, C, H, W] on the bottom/right to a multiple of `multiple`. Returns the padded tensor and (H, W).

    The runtime's exact field rule (docs/network.md "The padded field") only matters for parity with captures of
    the reference network; any consistent rule works for a model trained here.
    """
    _, _, H, W = x.shape
    ph = (-H) % multiple
    pw = (-W) % multiple
    if ph or pw:
        if ph >= H or pw >= W:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        else:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, (H, W)


def crop(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return x[..., : size[0], : size[1]]
