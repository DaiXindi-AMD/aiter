# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Row-wise FP32 score scaling fused into one memory pass.

``out = (x.to(fp32) * score[row]).to(x.dtype)`` is the routed-expert weighting. In
PyTorch it expands into an upcast, a broadcast multiply and a downcast, i.e. four
times the traffic of the fused form and three extra launches. The arithmetic is
per-element, so fusing it is bit-exact with the unfused chain.
"""

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

__all__ = ["_row_dot_kernel", "_row_scale_kernel"]

_row_scale_repr = make_kernel_repr("_row_scale_kernel", ["BLOCK_N"])
_row_dot_repr = make_kernel_repr("_row_dot_kernel", ["BLOCK_N"])


@triton.jit(repr=_row_scale_repr)
def _row_scale_kernel(
    x_ptr,
    score_ptr,
    out_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = col < N
    value = tl.load(x_ptr + row.to(tl.int64) * N + col, mask=mask, other=0.0).to(
        tl.float32
    )
    score = tl.load(score_ptr + row)
    # fp32 multiply then a single round to the destination dtype: identical to
    # (x.float() * score[:, None]).to(x.dtype), minus the float32 temporaries.
    tl.store(
        out_ptr + row.to(tl.int64) * N + col,
        (value * score).to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit(repr=_row_dot_repr)
def _row_dot_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for start in range(0, N, BLOCK_N):
        col = start + tl.arange(0, BLOCK_N)
        mask = col < N
        a = tl.load(a_ptr + row * N + col, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + row * N + col, mask=mask, other=0.0).to(tl.float32)
        acc += a * b
    tl.store(out_ptr + row, tl.sum(acc, axis=0))
