import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from aftermath.backbone import rotate
from aftermath import neuron
from aftermath.neuron import device_for_rank, masked_attention, rotate_real
from aftermath.vae import Upsample


class NeuronMathTest(unittest.TestCase):
    @unittest.skipUnless(Path("/dev/neuron0").exists(), "requires a Neuron device")
    def test_frames_stack_like_cat(self):
        from aftermath.vae import cat_frames

        device = device_for_rank()
        a = torch.randn(1, 4, 2, 5, 6, dtype=torch.bfloat16)
        b = torch.randn(1, 4, 3, 5, 6)
        with torch.inference_mode():
            stacked = cat_frames([a.to(device), b.to(device)]).cpu()
        torch.testing.assert_close(stacked, torch.cat((a, b), dim=2), rtol=0, atol=0)

    @unittest.skipUnless(Path("/dev/neuron0").exists(), "requires a Neuron device")
    def test_bounded_attention_kernel(self):
        device = device_for_rank()
        torch.manual_seed(7)
        length, h, d = 1100, 2, 128
        q, k, v = [
            torch.randn(1, length, h * d, dtype=torch.bfloat16) for _ in range(3)
        ]
        valid = torch.rand(length) > 0.3
        reference = masked_attention(q.float(), k.float(), v.float(), h, valid)
        packed = neuron.pack_keys(valid.to(device))
        attend = torch.compile(
            neuron.packed_attention, backend="neuron", fullgraph=True, dynamic=False
        )
        with torch.inference_mode():
            result = attend(*(x.to(device) for x in (q, k, v)), h, packed).float().cpu()
        torch.testing.assert_close(result, reference, atol=3e-2, rtol=3e-2)

    def test_valid_keys_and_gradients(self):
        torch.manual_seed(7)
        b, length, h, d = 1, 13, 4, 8
        q, k, v = [torch.randn(b, length, h * d, requires_grad=True) for _ in range(3)]
        valid = torch.arange(length) % 3 != 0
        result = masked_attention(q, k, v, h, valid)
        qh, kh, vh = [a.reshape(b, length, h, d).transpose(1, 2) for a in (q, k, v)]
        reference = (
            F.scaled_dot_product_attention(
                qh, kh, vh, attn_mask=valid[None, None, None, :]
            )
            .transpose(1, 2)
            .flatten(2)
            * valid[None, :, None]
        )
        torch.testing.assert_close(result, reference, atol=2e-6, rtol=2e-5)
        for a, b in zip(
            torch.autograd.grad(result.sum(), (q, k, v)),
            torch.autograd.grad(reference.sum(), (q, k, v)),
        ):
            torch.testing.assert_close(a, b, atol=5e-6, rtol=5e-5)

    def test_packed_keys_match_masked_attention(self):
        torch.manual_seed(7)
        b, length, h, d = 1, 700, 3, 16
        q, k, v = [torch.randn(b, length, h * d) for _ in range(3)]
        valid = torch.rand(length) > 0.3

        def prefix_attention(q, k, v, count):
            n = int(count.item())
            weights = (q @ k[:, :n].transpose(1, 2)).softmax(-1)
            return weights @ v[:, :n]

        packed = (
            valid,
            torch.argsort((~valid).to(torch.int8), stable=True),
            valid.sum(dtype=torch.float32).reshape(1),
        )
        with patch.object(neuron, "_bounded_attention", prefix_attention):
            result = neuron.packed_attention(q, k, v, h, packed)
        torch.testing.assert_close(
            result, masked_attention(q, k, v, h, valid), atol=2e-6, rtol=2e-5
        )

    def test_channel_rms_norm_gradients(self):
        from aftermath.vae import _ChannelRMSNorm

        torch.manual_seed(7)
        for shape in ((2, 5, 3, 4, 6), (2, 5, 4, 6)):
            x = torch.randn(*shape, dtype=torch.float64, requires_grad=True)
            scale = torch.rand(5, *[1] * (len(shape) - 2), dtype=torch.float64)
            scale.requires_grad_()
            torch.testing.assert_close(
                _ChannelRMSNorm.apply(x, scale), F.normalize(x, dim=1) * scale
            )
            self.assertTrue(torch.autograd.gradcheck(_ChannelRMSNorm.apply, (x, scale)))

    def test_rotary_embedding(self):
        x = torch.randn(1, 17, 32)
        phase = torch.polar(torch.ones(17, 1, 4), torch.randn(17, 1, 4)).to(
            torch.complex128
        )
        torch.testing.assert_close(
            rotate_real(x, torch.view_as_real(phase).float(), 4), rotate(x, phase, 4)
        )

    @unittest.skipUnless(Path("/dev/neuron0").exists(), "requires a Neuron device")
    def test_decoder_upsample_backward(self):
        device = device_for_rank()
        layer = Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact").train()
        reference = torch.arange(30, dtype=torch.bfloat16).reshape(1, 2, 3, 5)
        reference.requires_grad_()
        value = reference.detach().to(device).requires_grad_()
        expected, actual = layer(reference), layer(value)
        gradient = (torch.arange(expected.numel()).reshape(expected.shape) % 11 - 5).to(
            torch.bfloat16
        )
        expected.backward(gradient)
        actual.backward(gradient.to(device))
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(value.grad.cpu(), reference.grad, rtol=0, atol=0)
