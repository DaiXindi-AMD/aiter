# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Grouped dual producer matches independent row/column MXFP4 quantization."""

import gc
import weakref

import pytest
import torch

import aiter.ops.triton.quant.grouped_mxfp4_dual as dual_module
from aiter.ops.triton.quant.grouped_mxfp4_colwise import (
    quantize_grouped_mxfp4_colwise,
)
from aiter.ops.triton.quant.grouped_mxfp4_dual import (
    quantize_grouped_mxfp4_concurrent,
    quantize_grouped_mxfp4_dual,
    quantize_grouped_mxfp4_dual_mapped,
    quantize_grouped_mxfp4_dual_v2,
)
from aiter.ops.triton.quant.quant import dynamic_mxfp4_quant
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.mxfp4_wgrad import build_mxfp4_wgrad_metadata

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.skipif(
        torch.cuda.is_available() and get_arch() != "gfx950", reason="gfx950 only"
    ),
]


def generate_grouped_mxfp4_dual_inputs(counts, features):
    """Pre-gather source, route map, and the gathered rows.

    The benchmark builds its rotating pool from this so that its shapes and the
    4:1 gather ratio stay in step with the tests. The byte-exact test keeps its
    own independent rows: a gathered tensor repeats rows, which would let a row
    mix-up still compare equal.
    """
    rows = sum(counts)
    source_rows = max((rows + 3) // 4, 1)
    generator = torch.Generator(device="cuda").manual_seed(rows * 31 + features)
    source = torch.randn(
        (source_rows, features),
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    source_map = (torch.arange(rows, device=source.device) % source_rows).to(
        torch.int32
    )
    return source, source_map, source.index_select(0, source_map.long())


@pytest.mark.parametrize("counts", [(0, 1, 31, 33, 129), (128, 256), (0, 0)])
@pytest.mark.parametrize("features", [128, 768, 1536, 2048])
@pytest.mark.parametrize("zeros", [False, True])
def test_grouped_mxfp4_dual_byte_exact(counts, features, zeros):
    torch.manual_seed(85)
    x = torch.randn((sum(counts), features), dtype=torch.bfloat16, device="cuda")
    if zeros:
        x.zero_()
    metadata = build_mxfp4_wgrad_metadata(counts, x.device, 256)

    row, col = quantize_grouped_mxfp4_dual(x, metadata)
    col_ref = quantize_grouped_mxfp4_colwise(x, metadata)

    if x.shape[0]:
        row_ref = dynamic_mxfp4_quant(x)
        assert torch.equal(row[0], row_ref[0])
        assert torch.equal(row[1], row_ref[1])
    else:
        assert row[0].shape == (0, features // 2)
        assert row[1].shape == (0, features // 32)
    assert torch.equal(col[0], col_ref[0])
    assert torch.equal(col[1], col_ref[1])
    assert row[0].is_contiguous() and row[1].is_contiguous()
    assert col[0].is_contiguous() and col[1].is_contiguous()

    concurrent_row, concurrent_col, ready = quantize_grouped_mxfp4_concurrent(
        x, metadata
    )
    torch.cuda.current_stream().wait_event(ready)
    torch.cuda.synchronize()
    assert concurrent_row[0].is_contiguous()
    assert concurrent_row[1].is_contiguous()
    assert torch.equal(concurrent_row[0], row[0])
    assert torch.equal(concurrent_row[1], row[1])
    assert torch.equal(concurrent_col[0], col[0])
    assert torch.equal(concurrent_col[1], col[1])


def test_grouped_mxfp4_concurrent_records_delayed_consumer_stream():
    if not hasattr(torch.cuda, "_sleep"):
        pytest.skip("torch.cuda._sleep is required for the allocator regression")

    torch.manual_seed(85)
    torch.cuda.empty_cache()
    x = torch.randn((33, 640), dtype=torch.bfloat16, device="cuda")
    metadata = build_mxfp4_wgrad_metadata((33,), x.device, 256)
    _row, col, ready = quantize_grouped_mxfp4_concurrent(x, metadata)
    current = torch.cuda.current_stream(x.device)
    current.wait_event(ready)
    expected_payload = col.payload.clone()
    expected_scales = col.scales.clone()
    current.synchronize()

    blocker = torch.cuda.Stream(device=x.device)
    with torch.cuda.stream(blocker):
        torch.cuda._sleep(20_000_000)
        release = torch.cuda.Event()
        release.record(blocker)
    current.wait_event(release)
    actual_payload = torch.empty_like(col.payload)
    actual_scales = torch.empty_like(col.scales)
    actual_payload.copy_(col.payload)
    actual_scales.copy_(col.scales)
    col.record_stream(current)

    specs = (
        (col.payload.shape, col.payload.dtype),
        (col.scales.shape, col.scales.dtype),
    )
    del col
    gc.collect()
    side = dual_module._side_stream(x.device)
    with torch.cuda.stream(side):
        recycled = [
            torch.empty(shape, dtype=dtype, device=x.device) for shape, dtype in specs
        ]
        for tensor in recycled:
            tensor.fill_(0xA5)

    current.synchronize()
    assert torch.equal(actual_payload, expected_payload)
    assert torch.equal(actual_scales, expected_scales)


@pytest.mark.parametrize("features", [768, 1536, 2048])
@pytest.mark.parametrize("zeros", [False, True])
# 128 and 256 are the triton and gluon consumer K tiles.
@pytest.mark.parametrize("pad_multiple", [128, 256])
def test_grouped_mxfp4_dual_v2_byte_exact(features, zeros, pad_multiple, monkeypatch):
    if get_arch() != "gfx950":
        pytest.skip("gfx950 required")
    counts = (0, 31, 33, 129, 513)
    torch.manual_seed(91)
    x = torch.randn((sum(counts), features), dtype=torch.bfloat16, device="cuda")
    if zeros:
        x.zero_()
    metadata = build_mxfp4_wgrad_metadata(counts, x.device, pad_multiple)

    expected = quantize_grouped_mxfp4_dual(x, metadata)
    actual = quantize_grouped_mxfp4_dual_v2(x, metadata)
    for result, reference in zip(
        (*actual[0], *actual[1]), (*expected[0], *expected[1])
    ):
        assert torch.equal(result, reference)

    monkeypatch.setenv("AITER_GROUPED_MXFP4_DUAL_V2", "1")
    selected = quantize_grouped_mxfp4_dual(x, metadata)
    for result, reference in zip(
        (*selected[0], *selected[1]), (*expected[0], *expected[1])
    ):
        assert torch.equal(result, reference)


def test_grouped_mxfp4_dual_v2_rejects_unconfigured_shape():
    if get_arch() != "gfx950":
        pytest.skip("gfx950 required")
    x = torch.randn((32, 128), dtype=torch.bfloat16, device="cuda")
    metadata = build_mxfp4_wgrad_metadata((32,), x.device, 256)
    with pytest.raises(ValueError, match="feature size"):
        quantize_grouped_mxfp4_dual_v2(x, metadata)


def test_grouped_mxfp4_dual_v2_rejects_unsupported_padding():
    if get_arch() != "gfx950":
        pytest.skip("gfx950 required")
    x = torch.randn((1, 768), dtype=torch.bfloat16, device="cuda")
    metadata = build_mxfp4_wgrad_metadata((1,), x.device, 384)
    with pytest.raises(ValueError, match="padding"):
        quantize_grouped_mxfp4_dual_v2(x, metadata)


def _sorted_source_map(source_rows, routes, experts):
    generator = torch.Generator(device="cpu").manual_seed(113)
    source_rows_cpu = torch.randint(
        source_rows, (routes,), generator=generator, device="cpu"
    )
    expert_cpu = (
        torch.randint(experts - 1, (routes,), generator=generator, device="cpu") + 1
    )
    order = torch.argsort(expert_cpu, stable=True)
    counts = tuple(torch.bincount(expert_cpu, minlength=experts).tolist())
    source_map = source_rows_cpu.index_select(0, order).to(
        device="cuda", dtype=torch.int32
    )
    return source_map, counts


@pytest.mark.parametrize("features", [768, 1536, 2048])
@pytest.mark.parametrize("zeros", [False, True])
# 128 and 256 are the triton and gluon consumer K tiles.
@pytest.mark.parametrize("pad_multiple", [128, 256])
def test_grouped_mxfp4_dual_mapped_matches_explicit_sort(
    features, zeros, pad_multiple, monkeypatch
):
    if get_arch() != "gfx950":
        pytest.skip("gfx950 required")
    monkeypatch.setenv("AITER_GROUPED_MXFP4_MAPPED", "1")
    monkeypatch.setenv("AITER_GROUPED_MXFP4_DUAL_V2", "0")
    source_map, counts = _sorted_source_map(97, 193, 5)
    torch.manual_seed(117)
    source = torch.randn((97, features), dtype=torch.bfloat16, device="cuda")
    if zeros:
        source.zero_()
    metadata = build_mxfp4_wgrad_metadata(counts, source.device, pad_multiple)
    explicit = source.index_select(0, source_map.long())

    expected = quantize_grouped_mxfp4_dual_v2(explicit, metadata)
    actual = quantize_grouped_mxfp4_dual_mapped(source, source_map, metadata)

    for result, reference in zip(
        (*actual[0], *actual[1]), (*expected[0], *expected[1])
    ):
        assert torch.equal(result, reference)
    assert actual[0].source is source and actual[0].source_map is source_map
    assert actual[1].source is source and actual[1].source_map is source_map


def test_grouped_mxfp4_dual_mapped_rejects_unsupported_padding(monkeypatch):
    if get_arch() != "gfx950":
        pytest.skip("gfx950 required")
    monkeypatch.setenv("AITER_GROUPED_MXFP4_MAPPED", "1")
    source = torch.randn((1, 768), dtype=torch.bfloat16, device="cuda")
    source_map = torch.zeros(1, dtype=torch.int32, device="cuda")
    metadata = build_mxfp4_wgrad_metadata((1,), source.device, 384)
    with pytest.raises(ValueError, match="unsupported padding"):
        quantize_grouped_mxfp4_dual_mapped(source, source_map, metadata)


@pytest.mark.parametrize("bad_index", [-1, 4])
def test_grouped_mxfp4_dual_mapped_rejects_out_of_range_routes(bad_index, monkeypatch):
    monkeypatch.setenv("AITER_GROUPED_MXFP4_MAPPED", "1")
    source = torch.randn((4, 128), dtype=torch.bfloat16, device="cuda")
    source_map = torch.tensor([0, 1, bad_index], dtype=torch.int32, device="cuda")
    metadata = build_mxfp4_wgrad_metadata((3,), source.device, 256)
    with pytest.raises(ValueError, match="source_map values"):
        quantize_grouped_mxfp4_dual_mapped(source, source_map, metadata)


def test_grouped_mxfp4_dual_mapped_empty_and_lifetime(monkeypatch):
    if get_arch() != "gfx950":
        pytest.skip("gfx950 required")
    monkeypatch.setenv("AITER_GROUPED_MXFP4_MAPPED", "1")
    source = torch.randn((7, 768), dtype=torch.bfloat16, device="cuda")
    source_map = torch.empty(0, dtype=torch.int32, device="cuda")
    metadata = build_mxfp4_wgrad_metadata((0, 0, 0), source.device, 256)
    source_ref, map_ref = weakref.ref(source), weakref.ref(source_map)

    row, col = quantize_grouped_mxfp4_dual_mapped(source, source_map, metadata)
    assert row.payload.shape == (0, 384) and row.scales.shape == (0, 24)
    assert col.payload.shape == (768, 0) and col.scales.shape == (768, 0)
    del source, source_map
    gc.collect()
    assert source_ref() is not None and map_ref() is not None


def test_grouped_mxfp4_dual_mapped_is_default_off(monkeypatch):
    if get_arch() != "gfx950":
        pytest.skip("gfx950 required")
    monkeypatch.delenv("AITER_GROUPED_MXFP4_MAPPED", raising=False)
    source = torch.randn((1, 768), dtype=torch.bfloat16, device="cuda")
    source_map = torch.zeros(1, dtype=torch.int32, device="cuda")
    metadata = build_mxfp4_wgrad_metadata((1,), source.device, 256)
    with pytest.raises(RuntimeError, match="disabled"):
        quantize_grouped_mxfp4_dual_mapped(source, source_map, metadata)
