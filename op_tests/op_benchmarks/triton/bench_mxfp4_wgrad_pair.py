#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Matched BF16 and native MXFP4 Wgrad over a two-microbatch accumulation.

This is the shape of one training step's weight-gradient work for one expert
layer: microbatch 0 overwrites the FP32 accumulator and microbatch 1 adds into
it, which is the Megatron main_grad contract the op is written for.

Device time only. Accuracy against the quantized and BF16 references lives in
op_tests/triton_tests/gemm/grouped/test_mxfp4_wgrad.py, not here. Routing
metadata is built once outside the timed region, because deriving it from host
counts needs a host-to-device copy that a CUDA graph capture forbids.
"""

import functools
import sys

import torch
import triton

from aiter.ops.triton.gemm.grouped.bf16_wgrad import grouped_bf16_wgrad
from aiter.ops.triton.gemm.grouped.mxfp4_wgrad import (
    grouped_mxfp4_wgrad,
    prepare_mxfp4_wgrad_metadata,
)
from aiter.ops.triton.gemm.grouped.sonic_mxfp4 import prepare_expert_offsets
from aiter.ops.triton.quant.grouped_mxfp4_colwise import quantize_grouped_mxfp4_colwise
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import (
    get_caller_name_no_ext,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.gemm.grouped.test_mxfp4_wgrad import (
    generate_mxfp4_wgrad_inputs,
)

# Qwen3-30B-A3B EP4 expert row counts at the two expert widths.
_QWEN3_EP4_COUNTS = (1536, 1280, 1152, 1024, 960, 896, 768, 640) * 4
_DEFAULT_SHAPES = [(_QWEN3_EP4_COUNTS, 2048, 1536), (_QWEN3_EP4_COUNTS, 768, 2048)]

_PROVIDERS = ("bf16", "mxfp4", "mxfp4_consumer")


def _second_microbatch_counts(counts):
    """A different routing for microbatch 1, with the same total rows."""
    return counts[len(counts) // 2 :] + counts[: len(counts) // 2]


def _window_inputs(counts, n, m):
    x0, dy0 = generate_mxfp4_wgrad_inputs(counts, n, m)
    x1, dy1 = generate_mxfp4_wgrad_inputs(_second_microbatch_counts(counts), n, m)
    return x0, dy0, x1, dy1


def _bench_fn(bencher, counts, n, m, metric, provider, backend):
    generator = functools.partial(_window_inputs, counts, n, m)
    rot_bufs = bencher.build_pool([generator], [["x0", "dy0", "x1", "dy1"]])
    device = rot_bufs[0]["x0"].device
    window = (counts, _second_microbatch_counts(counts))
    out = torch.zeros((len(counts), n, m), dtype=torch.float32, device=device)

    if provider == "bf16":
        offsets = [prepare_expert_offsets(c, device) for c in window]

        def call(x0, dy0, x1, dy1):
            for mb, (x, dy) in enumerate(((x0, dy0), (x1, dy1))):
                grouped_bf16_wgrad(
                    x,
                    dy,
                    window[mb],
                    out=out,
                    offsets=offsets[mb],
                    accumulate=bool(mb),
                    transpose_output=True,
                )
            return out

    else:
        metas = [
            prepare_mxfp4_wgrad_metadata(c, device, backend=backend) for c in window
        ]
        if provider == "mxfp4_consumer":
            # Packs are bound to their source tensors, so each pool entry needs
            # its own pair and the call looks them up by address.
            by_ptr = {
                buf["x0"].data_ptr(): [
                    (
                        quantize_grouped_mxfp4_colwise(buf[f"x{mb}"], metas[mb]),
                        quantize_grouped_mxfp4_colwise(buf[f"dy{mb}"], metas[mb]),
                    )
                    for mb in (0, 1)
                ]
                for buf in rot_bufs
            }
        else:
            by_ptr = None

        def call(x0, dy0, x1, dy1):
            packs = by_ptr[x0.data_ptr()] if by_ptr is not None else None
            for mb, (x, dy) in enumerate(((x0, dy0), (x1, dy1))):
                grouped_mxfp4_wgrad(
                    x,
                    dy,
                    window[mb],
                    out=out,
                    metadata=metas[mb],
                    quantized_operands=packs[mb] if packs is not None else None,
                    accumulate=bool(mb),
                    transpose_output=True,
                    backend=backend,
                )
            return out

    ms = bencher.bench(call)

    experts = len(counts)
    rows = sum(counts)
    # Two microbatches of the same total rows.
    flops = 2 * (2 * rows) * m * n
    x0 = rot_bufs[0]["x0"]
    read_bf16 = 2 * rows * (n + m) * x0.element_size()
    accumulator = 4 * experts * m * n
    if provider == "bf16":
        bytes_moved = read_bf16 + 2 * accumulator
    else:
        pack_bytes = sum((n + m) * meta.padded_rows * (0.5 + 1 / 32) for meta in metas)
        bytes_moved = pack_bytes + 2 * accumulator
        if provider == "mxfp4":
            bytes_moved += read_bf16 + pack_bytes

    if metric == "time":
        return ms
    if metric == "throughput":
        return flops / (ms * 1e-3) * 1e-12
    if metric == "bandwidth":
        return bytes_moved / (ms * 1e-3) * 1e-9
    raise ValueError(f"unknown metric {metric}")


def run_benchmark(args):
    if args.window_shape:
        rows_per_expert, n, m = args.window_shape
        shapes = [((rows_per_expert,) * 32, n, m)]
    else:
        shapes = _DEFAULT_SHAPES
    # The x axis has to stay numeric for the plot, so it carries the total row
    # count and the per-expert distribution is looked back up here.
    counts_by_rows = {sum(counts): counts for counts, _n, _m in shapes}
    backend = args.backend or "triton"
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    units = {
        "time": "Time_(ms)",
        "throughput": "TFLOPS",
        "bandwidth": "Bandwidth_(GB/s)",
    }
    benchmark = triton.testing.Benchmark(
        x_names=["rows", "n", "m"],
        x_vals=[[sum(counts), n, m] for counts, n, m in shapes],
        line_arg="provider",
        line_vals=list(_PROVIDERS),
        line_names=["BF16 Wgrad", "MXFP4 quant+GEMM", "MXFP4 GEMM only"],
        ylabel=units[args.metric],
        plot_name=get_caller_name_no_ext(),
        args={"metric": args.metric},
    )

    @triton.testing.perf_report([benchmark])
    def bench(rows, n, m, metric, provider, **kwargs):
        return _bench_fn(bencher, counts_by_rows[rows], n, m, metric, provider, backend)

    bench.run(save_path="." if args.o else None, print_data=True)


def parse_args(args: list[str] | None = None):
    parser = get_parser("Two-microbatch BF16 versus MXFP4 Wgrad")
    parser.add_argument(
        "-o", action="store_true", default=False, help="Write the plot to the CWD."
    )
    parser.add_argument(
        "--window-shape",
        type=int,
        nargs=3,
        metavar=("ROWS_PER_EXPERT", "N", "M"),
        help="One uniform 32-expert shape instead of the default sweep.",
    )
    return parser.parse_known_args(args)[0]


def main(args: list[str] | None = None):
    if not torch.cuda.is_available():
        print("CUDA is required")
        sys.exit()
    run_benchmark(parse_args(args))


if __name__ == "__main__":
    main()
