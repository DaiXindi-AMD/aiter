#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Sonic row score and dot fusions against the eager PyTorch compositions.

Device time only. Both fusions also replace three or four eager launches with
one, so their host-side saving does not appear in these graph-replay numbers.
"""

import functools
import sys

import torch
import triton

from aiter.ops.triton.moe.sonic_row_ops import row_dot_fp32, row_scale_fp32
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
    override_parser_action,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import (
    get_caller_name_no_ext,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.gemm.grouped.test_sonic_mxfp4 import (
    generate_row_dot_inputs,
    generate_row_scale_inputs,
)

# Qwen3-30B-A3B EP4 routed rows at the two expert widths, plus a small shape.
_DEFAULT_SHAPES = [(33024, 2048), (33024, 768), (1024, 2048)]


def _bench_scale(bencher, rows, n, metric, provider):
    generator = functools.partial(generate_row_scale_inputs, rows, n)
    rot_bufs = bencher.build_pool([generator], [["x", "score"]])

    if provider == "fused":

        def call(x, score):
            return row_scale_fp32(x, score)

    else:

        def call(x, score):
            return (x.float() * score[:, None]).to(x.dtype)

    ms = bencher.bench(call)

    x = rot_bufs[0]["x"]
    # Logical traffic: both providers compute the same function over the same
    # inputs, so charging both the same bytes makes the bandwidth column an
    # efficiency comparison. The eager chain is slower because it materializes
    # FP32 temporaries this does not count.
    traffic = 2 * x.numel() * x.element_size() + rows * 4
    return _as_metric(ms, traffic, metric)


def _bench_dot(bencher, rows, n, metric, provider):
    generator = functools.partial(generate_row_dot_inputs, rows, n)
    rot_bufs = bencher.build_pool([generator], [["a", "b"]])

    if provider == "fused":

        def call(a, b):
            return row_dot_fp32(a, b)

    else:

        def call(a, b):
            return (a.float() * b.float()).sum(dim=-1)

    ms = bencher.bench(call)

    a = rot_bufs[0]["a"]
    traffic = 2 * a.numel() * a.element_size() + rows * 4
    return _as_metric(ms, traffic, metric)


def _as_metric(ms, traffic, metric):
    if metric == "time":
        return ms
    if metric == "bandwidth":
        return traffic / (ms * 1e-3) * 1e-9
    raise ValueError(
        f"{metric} is not defined for a row-wise elementwise op; "
        "use --metric time or bandwidth"
    )


def run_benchmark(args):
    shapes = [tuple(args.row_shape)] if args.row_shape else _DEFAULT_SHAPES
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    unit = "Time_(ms)" if args.metric == "time" else "Bandwidth_(GB/s)"
    base = get_caller_name_no_ext()
    benchmarks = [
        triton.testing.Benchmark(
            x_names=["rows", "n"],
            x_vals=[list(shape) for shape in shapes],
            line_arg="provider",
            line_vals=["eager", "fused"],
            line_names=[f"eager {name}", f"fused {name}"],
            ylabel=unit,
            plot_name=f"{base}_{name}",
            args={"metric": args.metric, "op": name},
        )
        for name in ("scale", "dot")
    ]

    @triton.testing.perf_report(benchmarks)
    def bench(rows, n, metric, op, provider, **kwargs):
        runner = _bench_scale if op == "scale" else _bench_dot
        return runner(bencher, rows, n, metric, provider)

    bench.run(save_path="." if args.o else None, print_data=True)


def parse_args(args: list[str] | None = None):
    parser = get_parser("Sonic fused row score and dot")
    # Both ops are below 1 FLOP/byte, so the default is bandwidth.
    override_parser_action(parser, action="--metric", default="bandwidth")
    parser.add_argument(
        "-o", action="store_true", default=False, help="Write the plot to the CWD."
    )
    parser.add_argument(
        "--row-shape",
        type=int,
        nargs=2,
        metavar=("ROWS", "FEATURES"),
        help="One shape instead of the default sweep.",
    )
    return parser.parse_known_args(args)[0]


def main(args: list[str] | None = None):
    if not torch.cuda.is_available():
        print("CUDA is required")
        sys.exit()
    run_benchmark(parse_args(args))


if __name__ == "__main__":
    main()
