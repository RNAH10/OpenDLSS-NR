"""A small synthetic dataset in the capture format, for tests and for checking the pipeline end to end.

The "teacher" is a fixed, deterministic image operator (local contrast + a tone curve + a warm shift), so a model
can learn it. It says nothing about real DLSS 5 output quality; it only exercises loading, warping, the temporal
loss and checkpointing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _texture(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    img = np.zeros((h, w, 3), np.float32)
    for octave in range(5):
        s = 2 ** octave
        small = rng.random((h // (64 // s) + 2, w // (64 // s) + 2, 3)).astype(np.float32)
        up = np.kron(small, np.ones((64 // s, 64 // s, 1), np.float32))[:h, :w]
        img += up / (octave + 1)
    img -= img.min()
    return img / img.max()


def _teacher(proxy: np.ndarray) -> np.ndarray:
    blur = proxy.copy()
    for _ in range(3):
        blur = (np.roll(blur, 1, 0) + np.roll(blur, -1, 0) + np.roll(blur, 1, 1) + np.roll(blur, -1, 1) + blur) / 5
    out = np.clip(proxy + 0.6 * (proxy - blur), 0, 1)
    out = out ** 0.9
    out = out * np.array([1.04, 1.0, 0.95], np.float32)
    return np.clip(out, 0, 1)


def make(root: Path, sequences: int = 3, frames: int = 6, size: int = 128, seed: int = 0) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ids = []
    for s in range(sequences):
        sid = f"synthetic_{s:03d}"
        ids.append(sid)
        d = root / sid
        d.mkdir(exist_ok=True)
        big = _texture(rng, size * 2, size * 2)
        vx, vy = rng.integers(-3, 4, size=2)
        for f in range(frames):
            ox, oy = size // 2 + vx * f, size // 2 + vy * f
            proxy = big[oy:oy + size, ox:ox + size]
            # The window pans by v per frame, so what is at screen (x, y) now was at (x + vx, y + vy) before.
            motion = np.broadcast_to(np.array([vx, vy], np.float32), (size, size, 2))
            np.savez(d / f"frame_{f:05d}.npz",
                     proxy=proxy.astype(np.float16),
                     target=_teacher(proxy).astype(np.float16),
                     motion=motion.astype(np.float16),
                     depth=np.ones((size, size), np.float16),
                     seed=np.int64(f))
        (d / "sequence.json").write_text(json.dumps({
            "game": "synthetic", "engine": "none", "api": "none", "width": size, "height": size,
            "frames": frames, "holdout": s == sequences - 1, "conditioning": {}}))
    (root / "dataset.json").write_text(json.dumps({"version": 1, "teacher": "synthetic", "sequences": ids}))
    return root


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--sequences", type=int, default=3)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--size", type=int, default=128)
    a = ap.parse_args()
    print(make(a.root, a.sequences, a.frames, a.size))
