#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Independent row + column MXFP4 quant against the grouped dual producers.

Device time only. Byte-exactness between the arms is asserted in
op_tests/triton_tests/quant/test_grouped_mxfp4_dual.py, not here.
"""

import functools
import os
import sys

import torch
import triton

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
from op_tests.triton_tests.quant.test_grouped_mxfp4_dual import (
    generate_grouped_mxfp4_dual_inputs,
)

# The gluon consumer K tile that the Wgrad GEMM reads these packs with.
PAD_MULTIPLE = 256

# Qwen3-30B-A3B EP4 expert row counts, plus a small shape for launch overhead.
_QWEN3_EP4_COUNTS = (1536, 1280, 1152, 1024, 960, 896, 768, 640) * 4
_SMALL_COUNTS = (128, 256, 0, 33)
_DEFAULT_SHAPES = [
    (_QWEN3_EP4_COUNTS, 2048),
    (_QWEN3_EP4_COUNTS, 768),
    (_SMALL_COUNTS, 2048),
]


def _bench_fn(bencher, counts, features, metric, provider):
    generator = functools.partial(generate_grouped_mxfp4_dual_inputs, counts, features)
    rot_bufs = bencher.build_pool([generator], [["source", "source_map", "x"]])
    device = rot_bufs[0]["x"].device
    metadata = build_mxfp4_wgrad_metadata(counts, device, PAD_MULTIPLE)

    if provider == "separate":

        def call(source, source_map, x):
            return (
                dynamic_mxfp4_quant(x),
                quantize_grouped_mxfp4_colwise(x, metadata),
            )

    elif provider == "dual":

        def call(source, source_map, x):
            return quantize_grouped_mxfp4_dual(x, metadata)

    elif provider == "concurrent":

        def call(source, source_map, x):
            row, col, ready = quantize_grouped_mxfp4_concurrent(x, metadata)
            torch.cuda.current_stream().wait_event(ready)
            return row, col

    elif provider == "v2":

        def call(source, source_map, x):
            return quantize_grouped_mxfp4_dual_v2(x, metadata)

    elif provider == "explicit_gather_v2":

        def call(source, source_map, x):
            gathered = source.index_select(0, source_map.long())
            return quantize_grouped_mxfp4_dual_v2(gathered, metadata)

    elif provider == "mapped":

        def call(source, source_map, x):
            return quantize_grouped_mxfp4_dual_mapped(source, source_map, metadata)

    else:
        raise ValueError(f"unknown provider {provider}")

    ms = bencher.bench(call)

    x = rot_bufs[0]["x"]
    source = rot_bufs[0]["source"]
    elements = x.numel()
    # Every arm writes both packs: an MXFP4 payload nibble plus one E8M0 scale
    # per 32 elements, twice.
    written = elements * 2 * (0.5 + 1 / 32)
    if provider == "separate":
        # One read for the row pass and one for the column pass.
        traffic = 2 * elements * x.element_size() + written
    elif provider == "mapped":
        # Reads the unexpanded source and gathers in-kernel.
        traffic = source.numel() * source.element_size() + written
    elif provider == "explicit_gather_v2":
        # Materializes the BF16 gather, so that buffer is written then read.
        traffic = (
            source.numel() * source.element_size()
            + 2 * elements * x.element_size()
            + written
        )
    else:
        traffic = elements * x.element_size() + written

    if metric == "time":
        return ms
    if metric == "bandwidth":
        return traffic / (ms * 1e-3) * 1e-9
    raise ValueError(
        f"{metric} is not defined for a quantization op; "
        "use --metric time or bandwidth"
    )


def _providers():
    names = ["separate", "dual", "concurrent"]
    if get_arch() == "gfx950":
        names.extend(["v2", "explicit_gather_v2"])
        if os.environ.get("AITER_GROUPED_MXFP4_MAPPED") == "1":
            names.append("mapped")
    return names


def run_benchmark(args):
    if args.dual_shape:
        count, features = args.dual_shape
        shapes = [((count,) * 32, features)]
    else:
        shapes = _DEFAULT_SHAPES
    # The x axis has to stay numeric for the plot, so it carries the total row
    # count and the per-expert distribution is looked back up here.
    counts_by_rows = {sum(counts): counts for counts, _ in shapes}
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    providers = _providers()
    unit = "Time_(ms)" if args.metric == "time" else "Bandwidth_(GB/s)"
    benchmark = triton.testing.Benchmark(
        x_names=["rows", "features"],
        x_vals=[[sum(counts), features] for counts, features in shapes],
        line_arg="provider",
        line_vals=providers,
        line_names=providers,
        ylabel=unit,
        plot_name=get_caller_name_no_ext(),
        args={"metric": args.metric},
    )

    @triton.testing.perf_report([benchmark])
    def bench(rows, features, metric, provider, **kwargs):
        return _bench_fn(bencher, counts_by_rows[rows], features, metric, provider)

    bench.run(save_path="." if args.o else None, print_data=True)


def parse_args(args: list[str] | None = None):
    parser = get_parser("Grouped dual MXFP4 row+column quantization")
    # Quantization is memory-bound, so the default is bandwidth, not throughput.
    override_parser_action(parser, action="--metric", default="bandwidth")
    parser.add_argument(
        "-o", action="store_true", default=False, help="Write the plot to the CWD."
    )
    parser.add_argument(
        "--dual-shape",
        type=int,
        nargs=2,
        metavar=("ROWS_PER_EXPERT", "FEATURES"),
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
