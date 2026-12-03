# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MXFP4-capable Sonic grouped GEMM launch kernel."""

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_fwd_repr = make_kernel_repr(
    "_grouped_gemm_kernel",
    [
        "N",
        "K",
        "E",
        "BLOCK_M",
        "BLOCK_N",
        "BLOCK_K",
        "GROUP_SIZE_M",
        "HAS_BIAS",
        "HAS_GATHER_IDX",
        "HAS_SCATTER_IDX",
        "W4_WEIGHT",
        "A4_ACTIVATION",
        "A8_ACTIVATION",
        "CACHE_MODIFIER",
        "num_warps",
        "num_stages",
    ],
)


@triton.jit(repr=_fwd_repr)
def _grouped_gemm_kernel(
    A_ptr,
    B_ptr,
    C_ptr,
    cu_seqlens_ptr,
    bias_ptr,
    A_idx_ptr,
    scatter_idx_ptr,
    stride_ak,
    stride_am,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bias_e,
    stride_bias_n,
    N: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_GATHER_IDX: tl.constexpr,
    HAS_SCATTER_IDX: tl.constexpr,
    B_scales_ptr=None,
    W4_WEIGHT: tl.constexpr = False,
    CACHE_MODIFIER: tl.constexpr = "",
    A_scales_ptr=None,
    A4_ACTIVATION: tl.constexpr = False,
    A8_ACTIVATION: tl.constexpr = False,
    expert_block_base_ptr=None,
    BLOCK_MAP_ITERS: tl.constexpr = 0,
):
    # Exactly one activation format: BF16 (A16W4), E2M1 (A4W4) or E4M3 (A8W4).
    tl.static_assert(not (A4_ACTIVATION and A8_ACTIVATION))
    tl.static_assert(not (A4_ACTIVATION or A8_ACTIVATION) or W4_WEIGHT)
    pid = tl.program_id(0)

    cumulative_blocks = 0
    expert_id = 0
    expert_start = 0
    expert_end = 0

    if BLOCK_MAP_ITERS > 0:
        # Precomputed [E+1] cumulative cdiv(m_e,BLOCK_M)*cdiv(N,BLOCK_N) removes
        # the two O(E) expert-range scans every CTA otherwise performs. The
        # resulting mapping is identical, so numerics are unchanged.
        total_blocks = tl.load(expert_block_base_ptr + E).to(tl.int32)
        if pid >= total_blocks:
            return
        lo = tl.zeros((), dtype=tl.int32)
        hi = tl.full((), E, dtype=tl.int32)
        for _ in tl.static_range(BLOCK_MAP_ITERS):
            mid = (lo + hi) // 2
            mid_start = tl.load(expert_block_base_ptr + mid).to(tl.int32)
            take_upper = mid_start <= pid
            lo = tl.where(take_upper, mid, lo)
            hi = tl.where(take_upper, hi, mid)
        expert_id = lo
        expert_start = tl.load(cu_seqlens_ptr + expert_id).to(tl.int32)
        expert_end = tl.load(cu_seqlens_ptr + expert_id + 1).to(tl.int32)
        local_pid = pid - tl.load(expert_block_base_ptr + expert_id).to(tl.int32)
    else:
        for e in range(E):
            s = tl.load(cu_seqlens_ptr + e).to(tl.int32)
            f = tl.load(cu_seqlens_ptr + e + 1).to(tl.int32)
            m_e = f - s
            blocks_m_e = tl.cdiv(m_e, BLOCK_M)
            blocks_this_expert = blocks_m_e * tl.cdiv(N, BLOCK_N)
            if (
                pid >= cumulative_blocks
                and pid < cumulative_blocks + blocks_this_expert
            ):
                expert_id = e
                expert_start = s
                expert_end = f
            cumulative_blocks += blocks_this_expert

        # Launching an upper bound avoids copying cu_seqlens to the CPU just to
        # calculate the exact grid size.
        if pid >= cumulative_blocks:
            return

        local_pid = pid
        for e in range(E):
            if e < expert_id:
                s = tl.load(cu_seqlens_ptr + e).to(tl.int32)
                f = tl.load(cu_seqlens_ptr + e + 1).to(tl.int32)
                m_e = f - s
                local_pid -= tl.cdiv(m_e, BLOCK_M) * tl.cdiv(N, BLOCK_N)

    M_expert = expert_end - expert_start
    num_pid_m = tl.cdiv(M_expert, BLOCK_M)
    # Plain ceil-div, not tl.cdiv: a tl builtin assigned to a tl.constexpr name
    # has no semantic context to evaluate in. N and BLOCK_N are both constexpr,
    # so this still folds at compile time.
    num_pid_n: tl.constexpr = (N + BLOCK_N - 1) // BLOCK_N

    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = local_pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (local_pid % num_pid_in_group) % group_size_m
    pid_n = (local_pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M_expert
    global_m = expert_start + offs_m

    if HAS_GATHER_IDX:
        a_row_idx = tl.load(A_idx_ptr + global_m, mask=m_mask, other=0).to(tl.int64)
    else:
        a_row_idx = global_m.to(tl.int64)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    expert_id_i64 = expert_id.to(tl.int64)
    a_dtype = A_ptr.dtype.element_ty

    for k_start in range(0, K, BLOCK_K):
        k_offs = k_start + offs_k
        k_mask = k_offs < K
        if A8_ACTIVATION:
            # E4M3 activations: one byte per element along K, e8m0 scales per 32.
            a_byte_k = k_start + tl.arange(0, BLOCK_K)
            a_scale_k = k_start // 32 + tl.arange(0, BLOCK_K // 32)
            a = tl.load(
                A_ptr
                + a_row_idx[:, None] * stride_ak
                + a_byte_k[None, :].to(tl.int64) * stride_am,
                m_mask[:, None] & (a_byte_k[None, :] < K),
                other=0.0,
            )
            sa = tl.load(
                A_scales_ptr + a_row_idx[:, None] * (K // 32) + a_scale_k[None, :],
                m_mask[:, None] & (a_scale_k[None, :] < K // 32),
                127,
            )
        elif A4_ACTIVATION:
            a_byte_k = k_start // 2 + tl.arange(0, BLOCK_K // 2)
            a_scale_k = k_start // 32 + tl.arange(0, BLOCK_K // 32)
            a = tl.load(
                A_ptr
                + a_row_idx[:, None] * stride_ak
                + a_byte_k[None, :].to(tl.int64) * stride_am,
                m_mask[:, None] & (a_byte_k[None, :] < K // 2),
                0,
            )
            sa = tl.load(
                A_scales_ptr + a_row_idx[:, None] * (K // 32) + a_scale_k[None, :],
                m_mask[:, None] & (a_scale_k[None, :] < K // 32),
                127,
            )
        else:
            a = tl.load(
                A_ptr
                + a_row_idx[:, None] * stride_ak
                + k_offs[None, :].to(tl.int64) * stride_am,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(a_dtype)
        if W4_WEIGHT:
            # E2M1 pairs run along K; scales are logical [E,N,K/32].
            byte_k = k_start // 2 + tl.arange(0, BLOCK_K // 2)
            scale_k = k_start // 32 + tl.arange(0, BLOCK_K // 32)
            b = tl.load(
                B_ptr
                + expert_id_i64 * stride_be
                + byte_k[:, None].to(tl.int64) * stride_bk
                + offs_n[None, :].to(tl.int64) * stride_bn,
                (byte_k[:, None] < K // 2) & (offs_n[None, :] < N),
                0,
                cache_modifier=CACHE_MODIFIER,
            )
            sb = tl.load(
                B_scales_ptr
                + (expert_id_i64 * N + offs_n[:, None]) * (K // 32)
                + scale_k[None, :],
                (offs_n[:, None] < N) & (scale_k[None, :] < K // 32),
                127,
            )
            if A4_ACTIVATION:
                acc = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
            elif A8_ACTIVATION:
                # Mixed E4M3 x E2M1: native f8f6f4 MFMA caps at 2x the BF16 rate
                # (32 cycles vs 16 when both operands are F6/F4).
                acc = tl.dot_scaled(a, sa, "e4m3", b, sb, "e2m1", acc)
            else:
                acc = tl.dot_scaled(a, None, "bf16", b, sb, "e2m1", acc)
        else:
            b = tl.load(
                B_ptr
                + expert_id_i64 * stride_be
                + k_offs[:, None].to(tl.int64) * stride_bk
                + offs_n[None, :].to(tl.int64) * stride_bn,
                mask=k_mask[:, None] & (offs_n[None, :] < N),
                other=0.0,
            ).to(a_dtype)
            acc += tl.dot(a, b)

    if HAS_BIAS:
        bias_vals = tl.load(
            bias_ptr
            + expert_id_i64 * stride_bias_e
            + offs_n.to(tl.int64) * stride_bias_n,
            mask=offs_n < N,
            other=0.0,
        )
        acc += bias_vals[None, :]

    c = acc.to(C_ptr.dtype.element_ty)

    if HAS_SCATTER_IDX:
        c_row_idx = tl.load(scatter_idx_ptr + global_m, mask=m_mask, other=0).to(
            tl.int64
        )
    else:
        c_row_idx = global_m.to(tl.int64)

    c_ptrs = (
        C_ptr
        + c_row_idx[:, None] * stride_cm
        + offs_n[None, :].to(tl.int64) * stride_cn
    )
    c_mask = m_mask[:, None] & (offs_n[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)
