# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Public row-wise score operations used by SonicMoE autograd."""

import torch
import triton

from aiter.ops.triton._triton_kernels.moe.sonicmoe.row_scale import (
    _row_dot_kernel,
    _row_scale_kernel,
)

__all__ = ["row_dot_fp32", "row_scale_fp32"]


def row_dot_fp32(a, b, block_n=2048):
    """Return ``(a.float() * b.float()).sum(-1)`` without FP32 temporaries."""
    if a.ndim != 2 or a.shape != b.shape:
        raise ValueError("expected a[R,N] and b[R,N]")
    if a.dtype not in (torch.bfloat16, torch.float16) or b.dtype != a.dtype:
        raise ValueError("inputs must share a BF16 or FP16 dtype")
    if b.device != a.device or not a.is_contiguous() or not b.is_contiguous():
        raise ValueError("inputs must be contiguous on one device")
    rows, n = a.shape
    out = torch.empty((rows,), dtype=torch.float32, device=a.device)
    if rows == 0:
        return out
    if n == 0:
        return out.zero_()
    _row_dot_kernel[(rows,)](a, b, out, n, BLOCK_N=block_n)
    return out


def row_scale_fp32(x, score, out=None, block_n=2048):
    """Return ``(x.float() * score[:, None]).to(x.dtype)`` in one memory pass."""
    if x.ndim != 2 or score.ndim != 1 or score.shape[0] != x.shape[0]:
        raise ValueError("expected x[R,N] and score[R]")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("x must be BF16 or FP16")
    if score.dtype != torch.float32 or score.device != x.device:
        raise ValueError("score must be FP32 on x.device")
    if not x.is_contiguous() or not score.is_contiguous():
        raise ValueError("inputs must be contiguous")
    rows, n = x.shape
    if out is None:
        out = torch.empty((rows, n), dtype=x.dtype, device=x.device)
    elif (
        out.shape != x.shape
        or out.dtype != x.dtype
        or out.device != x.device
        or not out.is_contiguous()
    ):
        raise ValueError("out must be contiguous with x's shape, dtype and device")
    if rows == 0:
        return out
    grid = (rows, triton.cdiv(n, block_n))
    _row_scale_kernel[grid](x, score, out, n, BLOCK_N=block_n)
    return out
