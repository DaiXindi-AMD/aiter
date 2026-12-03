# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Byte-exact contract of the one-read dual-orientation MXFP4 weight pack."""

import pytest
import torch

from aiter.ops.triton.quant.dual_mxfp4_weight_pack import quantize_mxfp4_weight_dual
from aiter.ops.triton.quant.quant import dynamic_mxfp4_quant
from aiter.ops.triton.utils._triton.arch_info import get_arch

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.skipif(
        torch.cuda.is_available() and get_arch() != "gfx950", reason="gfx950 only"
    ),
]


def _assert_packs_equal(actual, expected):
    for (a_payload, a_scales), (e_payload, e_scales) in zip(actual, expected):
        assert a_payload.is_contiguous() and a_scales.is_contiguous()
        assert torch.equal(a_payload, e_payload)
        assert torch.equal(a_scales, e_scales)


def _single_orientation(weight):
    rows = weight.reshape(-1, weight.shape[-1])
    payload, scales = dynamic_mxfp4_quant(rows)
    return (
        payload.reshape(*weight.shape[:-1], weight.shape[-1] // 2),
        scales.reshape(*weight.shape[:-1], weight.shape[-1] // 32),
    )


def _reference(weight):
    return (
        _single_orientation(weight),
        _single_orientation(weight.transpose(1, 2).contiguous()),
    )


@pytest.mark.parametrize(
    "e,h,i",
    [(32, 2048, 768), (2, 128, 64)],
)
def test_pre_routed_dual_pack_matches_four_pack_loop(e, h, i):
    torch.manual_seed(20261122)
    w1 = torch.randn((e, h, 2 * i), dtype=torch.bfloat16, device="cuda") * 0.02
    w2 = torch.randn((e, i, h), dtype=torch.bfloat16, device="cuda") * 0.02
    _assert_packs_equal(quantize_mxfp4_weight_dual(w1), _reference(w1))
    _assert_packs_equal(quantize_mxfp4_weight_dual(w2), _reference(w2))


def test_dual_pack_edge_values_match_single_orientation_quant():
    torch.manual_seed(7)
    weight = torch.randn((3, 128, 256), dtype=torch.float32, device="cuda")
    weight[0] = 0.0
    weight[1, :, :64] = -0.0
    weight[1, :32, 64:] *= 1e30
    weight[1, 32:64, 64:] *= 1e-30
    weight[2, 0, 0] = float("inf")
    weight[2, 1, 5] = float("-inf")
    weight[2, 40, 200] = float("nan")
    # +inf next to NaN, next to -inf, and on an odd (high-nibble) column.
    weight[2, 70, 33] = float("inf")
    weight[2, 70, 34] = float("nan")
    weight[2, 90, 96] = float("inf")
    weight[2, 90, 97] = float("-inf")
    weight[2, 100, 129] = float("inf")
    weight = weight.to(torch.bfloat16)
    row, col = quantize_mxfp4_weight_dual(weight)
    _assert_packs_equal(
        (row, col),
        (
            _single_orientation(weight),
            _single_orientation(weight.transpose(1, 2).contiguous()),
        ),
    )


def test_dual_pack_leaves_input_unchanged():
    weight = torch.randn((2, 128, 128), dtype=torch.bfloat16, device="cuda")
    before = weight.clone()
    quantize_mxfp4_weight_dual(weight)
    assert torch.equal(weight, before)


@pytest.mark.parametrize(
    "make",
    [
        lambda: torch.randn((2, 128, 128), dtype=torch.float16, device="cuda"),
        lambda: torch.randn(
            (2, 128, 128), dtype=torch.bfloat16, device="cuda"
        ).transpose(1, 2),
        lambda: torch.randn((128, 128), dtype=torch.bfloat16, device="cuda"),
        lambda: torch.randn((2, 48, 128), dtype=torch.bfloat16, device="cuda"),
        lambda: torch.randn((2, 128, 160), dtype=torch.bfloat16, device="cuda"),
    ],
)
def test_dual_pack_rejects_unsupported_inputs(make):
    with pytest.raises(ValueError):
        quantize_mxfp4_weight_dual(make())
