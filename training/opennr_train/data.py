"""Training data: the capture format and a clip loader.

Layout written by the capture mode (Phase 2) and by synthetic.py:

    <root>/dataset.json        {"version": 1, "teacher": "<nvngx_dlssnr.dll version>", "sequences": ["<id>", ...]}
    <root>/<id>/sequence.json  {"game", "engine", "api", "width", "height", "frames", "holdout",
                                "conditioning": {style, local_tone, structure, skin, auto_mask}}
    <root>/<id>/frame_NNNNN.npz
        proxy   [H, W, 3] float16  the display proxy the teacher was given, sRGB code values 0..1
        target  [H, W, 3] float16  the teacher's composed display output, same space
        motion  [H, W, 2] float16  pixel offset from this frame to where the pixel was in the previous one (x, y)
        depth   [H, W]    float16  linear or device depth, only used for disocclusion masks
        seed    []        int64    the frame's noise seed (diagnostic)

Only black-box inputs and outputs of the official runtime are recorded. No weights, ever.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .features import Conditioning


@dataclass
class Sequence:
    path: Path
    frames: int
    width: int
    height: int
    holdout: bool
    conditioning: Conditioning
    meta: dict


def load_index(root: Path) -> list[Sequence]:
    root = Path(root)
    index = json.loads((root / "dataset.json").read_text())
    out = []
    for sid in index["sequences"]:
        meta = json.loads((root / sid / "sequence.json").read_text())
        out.append(Sequence(root / sid, int(meta["frames"]), int(meta["width"]), int(meta["height"]),
                            bool(meta.get("holdout", False)), Conditioning(**meta.get("conditioning", {})), meta))
    return out


def load_frame(seq: Sequence, i: int) -> dict[str, np.ndarray]:
    with np.load(seq.path / f"frame_{i:05d}.npz") as z:
        return {k: z[k] for k in z.files}


def warp(image: torch.Tensor, motion: torch.Tensor) -> torch.Tensor:
    """Backward-warp the previous frame onto this one. image [B, C, H, W], motion [B, 2, H, W] in pixels."""
    B, _, H, W = image.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=image.device, dtype=image.dtype),
                            torch.arange(W, device=image.device, dtype=image.dtype), indexing="ij")
    x = xs.unsqueeze(0) + motion[:, 0]
    y = ys.unsqueeze(0) + motion[:, 1]
    grid = torch.stack([2 * (x + 0.5) / W - 1, 2 * (y + 0.5) / H - 1], dim=-1)
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=False)


def valid_mask(motion: torch.Tensor) -> torch.Tensor:
    """1 where the reprojected position is inside the previous frame. [B, 1, H, W]."""
    B, _, H, W = motion.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=motion.device), torch.arange(W, device=motion.device),
                            indexing="ij")
    x = xs + motion[:, 0]
    y = ys + motion[:, 1]
    return ((x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)).unsqueeze(1).float()


class ClipDataset(Dataset):
    """Random clips of `clip_len` consecutive frames, randomly cropped to `crop` x `crop`."""

    def __init__(self, root: Path, crop: int, clip_len: int, holdout: bool = False, samples_per_epoch: int = 10000,
                 seed: int = 0):
        self.sequences = [s for s in load_index(root) if s.holdout == holdout and s.frames >= clip_len]
        if not self.sequences:
            raise ValueError(f"no {'holdout' if holdout else 'training'} sequences with >= {clip_len} frames in {root}")
        self.crop = crop
        self.clip_len = clip_len
        self.samples = samples_per_epoch
        self.rng = random.Random(seed)

    def __len__(self):
        return self.samples

    def __getitem__(self, _):
        seq = self.rng.choice(self.sequences)
        start = self.rng.randrange(0, seq.frames - self.clip_len + 1)
        c = min(self.crop, seq.height, seq.width)
        y0 = self.rng.randrange(0, seq.height - c + 1)
        x0 = self.rng.randrange(0, seq.width - c + 1)
        frames = [load_frame(seq, start + t) for t in range(self.clip_len)]

        def stack(key, chans):
            arr = np.stack([f[key][y0:y0 + c, x0:x0 + c].reshape(c, c, chans) for f in frames])
            return torch.from_numpy(arr.astype(np.float32)).permute(0, 3, 1, 2)

        return {
            "proxy": stack("proxy", 3),
            "target": stack("target", 3),
            "motion": stack("motion", 2),
            "depth": stack("depth", 1),
            "conditioning": torch.tensor(seq.conditioning.lanes(), dtype=torch.float32),
        }
