import json
from pathlib import Path

import pytest
import torch

from opennr_train import config as configs
from opennr_train.data import ClipDataset, warp
from opennr_train.features import Conditioning, build_features, pad_to_field
from opennr_train.model import NeuralRenderer, PhaseCounter, WindowAttention, count_parameters
from opennr_train import synthetic, train


def test_reference_matches_documented_weight_size():
    # docs/weights.md / README: 141 MiB of E4M3 weights, one byte per parameter.
    n = count_parameters(NeuralRenderer(configs.reference()))
    assert abs(n / 2**20 - 141.0) < 0.5
    assert 2 + sum(configs.reference().encoder_depths) + sum(configs.reference().decoder_depths) + 8 == 71


@pytest.mark.parametrize("name", ["xs", "s", "m"])
def test_students_are_smaller_and_keep_kernel_widths(name):
    ref = configs.reference()
    cfg = configs.get(name)
    assert cfg.widths == ref.widths and cfg.vit_dim == ref.vit_dim
    assert count_parameters(NeuralRenderer(cfg)) < count_parameters(NeuralRenderer(ref))


def test_forward_shape_and_identity_start():
    cfg = configs.get("xs")
    model = NeuralRenderer(cfg).eval()
    proxy = torch.rand(1, 3, 100, 70)
    feats, size = pad_to_field(build_features(proxy, None, Conditioning()), cfg.downsample)
    assert feats.shape[1] == 16 and feats.shape[2] % 64 == 0 and feats.shape[3] % 64 == 0
    with torch.no_grad():
        head = model(feats)[..., : size[0], : size[1]]
        out = model.compose(head, proxy, proxy.flip(-1))
    assert head.shape == (1, 4, 100, 70)
    # Zero-initialised head: the untrained model returns the proxy, with almost no history blend.
    assert torch.allclose(out, proxy, atol=0.02)


def test_phase_counter_decoder_continues_encoder():
    c = PhaseCounter()
    enc = [c.take("L2") for _ in range(6)]
    dec = [c.take("L2") for _ in range(6)]
    assert enc == [0, 1, 2, 3, 0, 1] and dec[0] == 2  # docs/network.md "Window phases"


def test_out_of_field_tokens_still_enter_softmax():
    attn = WindowAttention(32, 32, 8)
    with torch.no_grad():
        attn.prior.fill_(0.0)
    x = torch.randn(1, 8, 8, 32)
    a0 = attn(x, 0)   # one full window
    a1 = attn(x, 1)   # shifted: windows overlap zero tokens, which dilute the softmax rather than being masked
    assert a0.shape == a1.shape == x.shape
    assert not torch.allclose(a0, a1)


def test_warp_integer_shift():
    img = torch.arange(64.0).view(1, 1, 8, 8)
    motion = torch.zeros(1, 2, 8, 8)
    motion[:, 0] = 1.0  # this pixel was one to the right in the previous frame
    out = warp(img, motion)
    assert torch.allclose(out[..., :, :7], img[..., :, 1:])


def test_synthetic_dataset_and_short_training_run(tmp_path: Path):
    root = synthetic.make(tmp_path / "data", sequences=3, frames=4, size=64)
    ds = ClipDataset(root, crop=64, clip_len=3, samples_per_epoch=4)
    item = ds[0]
    assert item["proxy"].shape == (3, 3, 64, 64) and item["motion"].shape == (3, 2, 64, 64)

    out = tmp_path / "run"
    cfg = configs.ModelConfig(name="tiny", widths=[32, 64], encoder_depths=[1, 1], decoder_depths=[1, 1],
                              vit_dim=64, vit_depth=1)
    (tmp_path / "tiny.json").write_text(cfg.to_json())
    torch.manual_seed(0)
    model = train.main(["--data", str(root), "--config", str(tmp_path / "tiny.json"), "--out", str(out),
                        "--steps", "30", "--batch", "2", "--crop", "64", "--clip-len", "2", "--lr", "2e-3",
                        "--warmup", "3", "--workers", "0", "--log-every", "10", "--device", "cpu"])
    state = torch.load(out / "last.pt")
    assert state["step"] == 30
    assert json.loads((out / "config.json").read_text())["name"] == "tiny"

    # The run moved the model towards the teacher on its training data.
    batch = {k: v.unsqueeze(0) for k, v in ds[1].items()}
    fresh = NeuralRenderer(cfg)
    loss_fn = train.Distill()
    with torch.no_grad():
        trained_loss, _ = train.run_clip(model.eval(), batch, loss_fn, teacher_forcing=1.0)
        fresh_loss, _ = train.run_clip(fresh.eval(), batch, loss_fn, teacher_forcing=1.0)
    assert float(trained_loss) < float(fresh_loss)


def test_checkpointing_gives_same_gradients():
    cfg = configs.ModelConfig(name="tiny", widths=[32, 64], encoder_depths=[1, 1], decoder_depths=[1, 1],
                              vit_dim=64, vit_depth=1)
    torch.manual_seed(0)
    model = NeuralRenderer(cfg).train()
    with torch.no_grad():
        model.head.weight.normal_(0, 0.02)
    feats = torch.randn(1, 16, 64, 64)
    grads = []
    for ckpt in (False, True):
        model.zero_grad()
        model.checkpointing = ckpt
        model(feats).square().mean().backward()
        grads.append(model.field_in.ffn.w1.weight.grad.clone())
    assert torch.allclose(grads[0], grads[1], atol=1e-6)
