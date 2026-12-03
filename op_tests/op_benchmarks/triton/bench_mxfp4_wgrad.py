#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Stage costs of the grouped MXFP4 Wgrad: quantization, GEMM, and both.

Device time only. Accuracy against the quantized and BF16 references lives in
op_tests/triton_tests/gemm/grouped/test_mxfp4_wgrad.py, not here.

The metadata is built once outside the timed region for every provider. It is
derived from host counts with a host-to-device copy, which a CUDA graph
capture forbids, and a training loop with stable routing reuses it anyway.
"""

import functools
import sys

import torch
import triton

from aiter.ops.triton.gemm.grouped.mxfp4_wgrad import (
    grouped_mxfp4_wgrad,
    prepare_mxfp4_wgrad_metadata,
)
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

# Qwen3-30B-A3B EP4 expert row counts at the two expert widths, plus a ragged
# small case that exercises empty and tail-sized experts.
_QWEN3_EP4_COUNTS = (1536, 1280, 1152, 1024, 960, 896, 768, 640) * 4
_RAGGED_COUNTS = (0, 1, 31, 33, 129, 513, 2048)
_DEFAULT_SHAPES = [
    (_QWEN3_EP4_COUNTS, 2048, 1536),
    (_QWEN3_EP4_COUNTS, 768, 2048),
    (_RAGGED_COUNTS, 2048, 1536),
]

_PROVIDERS = ("quant", "consumer", "quant_plus_gemm")


def _bench_fn(bencher, counts, n, m, metric, provider, backend):
    generator = functools.partial(generate_mxfp4_wgrad_inputs, counts, n, m)
    rot_bufs = bencher.build_pool([generator], [["x", "dy"]])
    device = rot_bufs[0]["x"].device
    metadata = prepare_mxfp4_wgrad_metadata(counts, device, backend=backend)
    out = torch.zeros((len(counts), n, m), dtype=torch.float32, device=device)

    if provider == "quant":

        def call(x, dy):
            return (
                quantize_grouped_mxfp4_colwise(x, metadata),
                quantize_grouped_mxfp4_colwise(dy, metadata),
            )

    elif provider == "consumer":
        # Pre-quantized operands, so this is the Wgrad GEMM on its own. The
        # packs are bound to these specific source tensors, so one pool entry's
        # packs cannot be reused for another; they are built per entry here.
        packs = [
            (
                quantize_grouped_mxfp4_colwise(buf["x"], metadata),
                quantize_grouped_mxfp4_colwise(buf["dy"], metadata),
            )
            for buf in rot_bufs
        ]
        by_ptr = {buf["x"].data_ptr(): pack for buf, pack in zip(rot_bufs, packs)}

        def call(x, dy):
            xp, dyp = by_ptr[x.data_ptr()]
            return grouped_mxfp4_wgrad(
                x,
                dy,
                counts,
                out=out,
                metadata=metadata,
                quantized_operands=(xp, dyp),
                transpose_output=True,
                backend=backend,
            )

    else:

        def call(x, dy):
            return grouped_mxfp4_wgrad(
                x,
                dy,
                counts,
                out=out,
                metadata=metadata,
                transpose_output=True,
                backend=backend,
            )

    ms = bencher.bench(call)

    x = rot_bufs[0]["x"]
    flops = 2 * sum(counts) * m * n
    # The GEMM reads the two MXFP4 packs over the padded token axis and writes
    # one FP32 accumulator per expert; quantization reads BF16 and writes packs.
    pack_bytes = (n + m) * metadata.padded_rows * (0.5 + 1 / 32)
    read_bf16 = (x.numel() + rot_bufs[0]["dy"].numel()) * x.element_size()
    if provider == "quant":
        bytes_moved = read_bf16 + pack_bytes
    elif provider == "consumer":
        bytes_moved = pack_bytes + 4 * len(counts) * m * n
    else:
        bytes_moved = read_bf16 + 2 * pack_bytes + 4 * len(counts) * m * n

    if metric == "time":
        return ms
    if metric == "throughput":
        if provider == "quant":
            raise ValueError(
                "the quantization stage has no GEMM FLOPs; "
                "use --metric time or bandwidth"
            )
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
    backend = args.backend or "triton"
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    units = {
        "time": "Time_(ms)",
        "throughput": "TFLOPS",
        "bandwidth": "Bandwidth_(GB/s)",
    }
    providers = (
        [p for p in _PROVIDERS if p != "quant"]
        if args.metric == "throughput"
        else list(_PROVIDERS)
    )
    benchmark = triton.testing.Benchmark(
        x_names=["rows", "n", "m"],
        x_vals=[[sum(counts), n, m] for counts, n, m in shapes],
        line_arg="provider",
        line_vals=providers,
        line_names=providers,
        ylabel=units[args.metric],
        plot_name=get_caller_name_no_ext(),
        args={"metric": args.metric},
    )

    @triton.testing.perf_report([benchmark])
    def bench(rows, n, m, metric, provider, **kwargs):
        return _bench_fn(bencher, counts_by_rows[rows], n, m, metric, provider, backend)

    bench.run(save_path="." if args.o else None, print_data=True)


def parse_args(args: list[str] | None = None):
    parser = get_parser("Grouped MXFP4 Wgrad")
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
