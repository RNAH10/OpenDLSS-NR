"""Parameter counts and relative cost per preset: python -m opennr_train.report"""

from __future__ import annotations

import torch
from torch.utils.flop_counter import FlopCounterMode

from . import config as configs
from .model import NeuralRenderer, count_parameters


def flops(model: NeuralRenderer, size: int = 512) -> int:
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(torch.zeros(1, model.cfg.in_channels, size, size))
    return fc.get_total_flops()


def main():
    ref = None
    for name in configs.PRESETS:
        cfg = configs.get(name)
        model = NeuralRenderer(cfg).eval()
        n = count_parameters(model)
        f = flops(model)
        ref = ref or (n, f)
        blocks = 2 + sum(cfg.encoder_depths) + sum(cfg.decoder_depths) + cfg.vit_depth
        print(f"{name:10s} {n / 1e6:7.1f}M params ({100 * n / ref[0]:3.0f}%)  {blocks:3d} blocks  "
              f"~{n / 2**20:6.1f} MiB at FP8  {f / 1e9:6.1f} GFLOP @512^2 ({100 * f / ref[1]:3.0f}%)")


if __name__ == "__main__":
    main()
