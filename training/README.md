# Student-model training

PyTorch code to distil smaller neural-rendering models that keep the reference network's block types and
widths, so they can run on this repository's kernels once the graph takes its stage ranges from the manifest.

- `opennr_train/config.py`: model sizes. `reference` is the 71-block shape (for counting only; 147.8M params =
  141.0 MiB at FP8, matching the documented weight size). Students cut depth, not width:

  | preset | params | FLOPs vs reference |
  | --- | --- | --- |
  | xs | 39.6M | 38% |
  | s | 75.6M | 58% |
  | m | 111.5M | 78% |

- `model.py`: the network (scaled cosine window attention with a learned prior, four window phases, width-dependent
  FFNs, global ViT, the head and its blend). Float training reference; FP8 rounding is a later step.
- `features.py`: the 16 input lanes and field padding. `data.py`: the capture format and clip loader.
- `losses.py`: L1 + edge + temporal distillation losses; PSNR, flicker and optional FLIP/LPIPS metrics.
- `train.py`: training loop with temporal feedback. `synthetic.py`: a toy dataset for tests.

No weights are included or produced from NVIDIA's files. Training data is the official runtime's inputs and
outputs, captured as described in `data.py`.

```
pip install torch numpy pytest
python -m opennr_train.report
python -m pytest tests
python -m opennr_train.synthetic /tmp/toy && python -m opennr_train.train --data /tmp/toy --preset xs --out runs/toy --crop 128 --steps 200
```

On an 8 GB GPU: `--crop 256 --batch 1 --clip-len 2 --bf16 --checkpointing`.
