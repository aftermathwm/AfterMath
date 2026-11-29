import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from aftermath.backbone import rotate
from aftermath.neuron import device_for_rank, masked_attention, rotate_real
from aftermath.vae import Upsample


class NeuronMathTest(unittest.TestCase):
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
