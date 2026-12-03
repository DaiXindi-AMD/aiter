#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Grouped BF16 Wgrad against a per-expert FP32 PyTorch composition.

Device time only. The grouped op also replaces one matmul launch per expert
with a single launch, so its host-side saving does not appear in these
graph-replay numbers.
"""

import functools
import itertools
import sys

import torch
import triton

from aiter.ops.triton.gemm.grouped.bf16_wgrad import grouped_bf16_wgrad
from aiter.ops.triton.gemm.grouped.sonic_mxfp4 import prepare_expert_offsets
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
from op_tests.triton_tests.gemm.grouped.test_bf16_wgrad import (
    generate_grouped_bf16_wgrad_inputs,
)

# Ragged counts spanning empty, tail-sized and production-sized experts, plus
# the Qwen3-30B-A3B EP4 distribution over 32 experts.
_RAGGED_COUNTS = (0, 1, 31, 33, 129, 256, 513, 1024)
_QWEN3_EP4_COUNTS = (1536, 1280, 1152, 1024, 960, 896, 768, 640) * 4
_DEFAULT_SHAPES = [
    (_QWEN3_EP4_COUNTS, 2048, 1536),
    (_QWEN3_EP4_COUNTS, 768, 2048),
    (_RAGGED_COUNTS, 2048, 1536),
]


def _bench_fn(bencher, counts, n, m, metric, provider):
    generator = functools.partial(generate_grouped_bf16_wgrad_inputs, counts, n, m)
    rot_bufs = bencher.build_pool([generator], [["x", "dy"]])
    experts = len(counts)
    device = rot_bufs[0]["x"].device
    # Built once, outside the timed region: the op derives these from host
    # counts with a host-to-device copy, which a CUDA graph capture forbids.
    # Passing them in is also what a training loop with stable routing does.
    offsets = prepare_expert_offsets(counts, device)
    out = torch.zeros((experts, m, n), dtype=torch.float32, device=device)

    if provider == "grouped":

        def call(x, dy):
            return grouped_bf16_wgrad(x, dy, counts, out=out, offsets=offsets)

    else:
        spans = [
            (index, start, end)
            for index, (start, end) in enumerate(
                itertools.pairwise(itertools.accumulate(counts, initial=0))
            )
            if end > start
        ]

        def call(x, dy):
            for index, start, end in spans:
                out[index] = dy[start:end].t().float() @ x[start:end].float()
            return out

    ms = bencher.bench(call)

    # One multiply-add per output element per contributing row.
    flops = 2 * sum(counts) * m * n
    x = rot_bufs[0]["x"]
    bytes_moved = (
        x.numel() + rot_bufs[0]["dy"].numel()
    ) * x.element_size() + 4 * experts * m * n

    if metric == "time":
        return ms
    if metric == "throughput":
        return flops / (ms * 1e-3) * 1e-12
    if metric == "bandwidth":
        return bytes_moved / (ms * 1e-3) * 1e-9
    raise ValueError(f"unknown metric {metric}")


def run_benchmark(args):
    if args.wgrad_shape:
        rows_per_expert, n, m = args.wgrad_shape
        shapes = [((rows_per_expert,) * 32, n, m)]
    else:
        shapes = _DEFAULT_SHAPES
    # The x axis has to stay numeric for the plot, so it carries the total row
    # count and the per-expert distribution is looked back up here.
    counts_by_rows = {sum(counts): counts for counts, _n, _m in shapes}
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
        line_vals=["per_expert", "grouped"],
        line_names=["per-expert FP32 matmul", "grouped BF16 Wgrad"],
        ylabel=units[args.metric],
        plot_name=get_caller_name_no_ext(),
        args={"metric": args.metric},
    )

    @triton.testing.perf_report([benchmark])
    def bench(rows, n, m, metric, provider, **kwargs):
        return _bench_fn(bencher, counts_by_rows[rows], n, m, metric, provider)

    bench.run(save_path="." if args.o else None, print_data=True)


def parse_args(args: list[str] | None = None):
    parser = get_parser("Grouped BF16 Wgrad")
    parser.add_argument(
        "-o", action="store_true", default=False, help="Write the plot to the CWD."
    )
    parser.add_argument(
        "--wgrad-shape",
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
