"""Model size configurations.

The block types follow docs/network.md (shifted 8x8 window attention with scaled cosine logits and a learned
per-head prior, width-dependent bottleneck FFNs, a global ViT at the bottom of a U-net). Depth and width are
free here, which is the point: the student models are smaller than the reference graph.

`reference()` reproduces the published 71-block shape only so the parameter count can be checked against the
141 MiB of E4M3 weights the runtime documents. No weights come with it; it is never trained here.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json


@dataclass
class ModelConfig:
    name: str
    # Channels per U-net level, level 0 (half resolution) first. The full-resolution field always uses widths[0].
    widths: list[int]
    # Window blocks per level on the way down and on the way up, same indexing as `widths`.
    encoder_depths: list[int]
    decoder_depths: list[int]
    # The global ViT at the bottom (one level below the last entry of `widths`).
    vit_dim: int = 1024
    vit_depth: int = 8
    head_dim: int = 32
    window: int = 8
    in_channels: int = 16
    out_channels: int = 4
    # Hidden width of one FFN path, by block width (see docs/network.md, "FFN by width").
    ffn_path_hidden: int = 128
    wide_branch: int = 64          # 512-style blocks: branch width
    wide_branch_hidden: int = 256  # 512-style blocks: branch hidden width
    wide_threshold: int = 512      # widths >= this use the branched FFN
    vit_mlp_ratio: int = 4
    extra: dict = field(default_factory=dict)

    def validate(self) -> None:
        assert len(self.widths) == len(self.encoder_depths) == len(self.decoder_depths), "per-level lists differ"
        for c in self.widths + [self.vit_dim]:
            assert c % self.head_dim == 0, f"width {c} is not a multiple of head_dim {self.head_dim}"
        for c in self.widths:
            if c >= self.wide_threshold:
                assert c % self.wide_branch == 0, f"width {c} is not a multiple of wide_branch"
        assert all(d >= 1 for d in self.encoder_depths + self.decoder_depths), "every level needs a block"
        assert self.vit_depth >= 0

    @property
    def levels(self) -> int:
        return len(self.widths)

    @property
    def downsample(self) -> int:
        """Total spatial reduction from the field to the ViT level."""
        return 2 ** (self.levels + 1)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @staticmethod
    def from_json(text: str) -> "ModelConfig":
        cfg = ModelConfig(**json.loads(text))
        cfg.validate()
        return cfg


def reference() -> ModelConfig:
    """Shape of the 71-block reference graph (src/nr_graph.cpp stage ranges): for parameter counting only.

    block 0 (field, 32) | L0 1-4 (32) | L1 5-8 (64) | L2 9-14 (128) | L3 15-22 (256) | L4 23-30 (512)
    ViT 31-38 (1024)    | L4 39-47 | L3 48-55 | L2 56-61 | L1 62-65 | L0 66-69 | block 70 (field, 32)
    """
    return ModelConfig(
        name="reference-71",
        widths=[32, 64, 128, 256, 512],
        encoder_depths=[4, 4, 6, 8, 8],
        decoder_depths=[4, 4, 6, 8, 9],
        vit_dim=1024,
        vit_depth=8,
    )


# Student presets keep the reference widths (32/64/128/256/512, ViT 1024) and cut depth only. Every block width
# then maps onto a kernel family the runtime already has (fused c32, expert 64/128/256, split 512, ViT 1024), so
# running a student needs data-driven stage ranges in nr_graph.cpp, not new kernels. Cost is spread evenly over
# the levels (each level is 6-10% of the reference's FLOPs), so depth comes off every level.
# Measured with torch.utils.flop_counter at 512x512, relative to reference():


def xs() -> ModelConfig:
    """39.6M params (27%), 38% of the reference's FLOPs: proof of concept."""
    return ModelConfig(
        name="xs",
        widths=[32, 64, 128, 256, 512],
        encoder_depths=[1, 1, 2, 2, 2],
        decoder_depths=[1, 1, 2, 2, 3],
        vit_dim=1024,
        vit_depth=2,
    )


def small() -> ModelConfig:
    """75.6M params (51%), 58% of the reference's FLOPs."""
    return ModelConfig(
        name="s",
        widths=[32, 64, 128, 256, 512],
        encoder_depths=[2, 2, 3, 4, 4],
        decoder_depths=[2, 2, 3, 4, 5],
        vit_dim=1024,
        vit_depth=4,
    )


def medium() -> ModelConfig:
    """111.5M params (75%), 78% of the reference's FLOPs: the conservative quality option."""
    return ModelConfig(
        name="m",
        widths=[32, 64, 128, 256, 512],
        encoder_depths=[3, 3, 4, 6, 6],
        decoder_depths=[3, 3, 4, 6, 7],
        vit_dim=1024,
        vit_depth=6,
    )


PRESETS = {"reference": reference, "xs": xs, "s": small, "m": medium}


def get(name: str) -> ModelConfig:
    cfg = PRESETS[name]()
    cfg.validate()
    return cfg
