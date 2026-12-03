#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Per-layer forward+backward cost of each pre-routed expert recipe.

This is the number that predicts an end-to-end step delta: a layer's cost
times the layer count times the microbatches per step is the step-time change
of swapping the expert path, holding everything else fixed.

Weights and their packs are held fixed across the rotating pool, because a
training step reuses one set of expert weights for every token it routes; only
the activations, router scores and output grads rotate.

Routing counts are passed as a pinned host tensor and the device metadata path
is selected, because the default host-metadata path allocates pinned memory
per call, which a CUDA graph capture forbids. See ``_HOST_METADATA_ENV``.

The reference line is the production ``moe_pre_routed_inputs`` BF16 path, so
the delta is against what actually ships rather than against a hand-written
composition. It is handed device counts, which makes the op's own conversion
a no-op; host counts would add a blocking copy that a capture forbids.

One unit of work here is a whole expert layer, not a single kernel, so
``--graph-kernels-per-graph`` defaults to 4 rather than the stock 1000: at
1000 the capture runs out of resources and the process dies with SIGSEGV.
"""

import functools
import os
import sys

import torch
import triton

from aiter.ops.triton.moe.sonic_mxfp4 import (
    moe_pre_routed_a4w4,
    moe_pre_routed_a8w4,
    moe_pre_routed_a8w4f,
    moe_pre_routed_w4a16,
    pack_pre_routed_weights,
)
from aiter.ops.triton.moe.sonicmoe import (
    SonicMoEActivationType,
    moe_pre_routed_inputs,
)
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
from op_tests.triton_tests.moe.test_sonic_mxfp4_autograd import (
    generate_pre_routed_moe_inputs,
    generate_pre_routed_moe_weights,
    realistic_expert_counts,
)

# The host-metadata path builds its routing metadata with a per-call pinned
# allocation, which invalidates a CUDA graph capture. The device path reads a
# pinned counts tensor instead, which is capturable and numerically identical.
_HOST_METADATA_ENV = "AITER_SONIC_HOST_METADATA"

_RECIPES = {
    "w4a16": moe_pre_routed_w4a16,
    "a4w4": moe_pre_routed_a4w4,
    "a8w4": moe_pre_routed_a8w4,
    "a8w4f": moe_pre_routed_a8w4f,
}
_PROVIDERS = ("production_bf16", *_RECIPES)

# Qwen3-30B-A3B: 32 experts, hidden 2048, intermediate 768, and 4 sequences of
# 4096 tokens at top-8 over 4 EP ranks.
_EXPERTS = 32
_DEFAULT_SHAPES = [(16384, 2048, 768), (4096, 2048, 768)]


def _bench_fn(bencher, rows, h, i, metric, provider, phase):
    generator = functools.partial(generate_pre_routed_moe_inputs, rows, h, i, _EXPERTS)
    weights = functools.partial(generate_pre_routed_moe_weights, h, i, _EXPERTS)
    rot_bufs = bencher.build_pool(
        [generator], [["x", "scores", "dy"]], [weights], [["w1", "w2"]]
    )
    w1, w2 = rot_bufs[0]["w1"], rot_bufs[0]["w2"]
    counts = realistic_expert_counts(rows, _EXPERTS)
    pinned_counts = torch.tensor(counts, dtype=torch.int32, pin_memory=True)

    if provider == "production_bf16":
        stream = torch.cuda.current_stream().cuda_stream
        # Already on the device and already int32, so the op's own
        # `.to(device=..., dtype=...)` is a no-op. Host counts would make it a
        # blocking copy, which a capture forbids.
        device_counts = pinned_counts.to(device="cuda", dtype=torch.int32)

        def forward(x, scores):
            return moe_pre_routed_inputs(
                x,
                scores,
                device_counts,
                w1,
                None,
                w2,
                None,
                stream,
                SonicMoEActivationType.SWIGLU,
                False,
                True,
            )[0]

    else:
        operation = _RECIPES[provider]
        packed = pack_pre_routed_weights(w1, w2)

        def forward(x, scores):
            return operation(x, scores, pinned_counts, w1, w2, packed)

    if phase == "fwd":

        def call(x, scores, dy, w1, w2):
            with torch.no_grad():
                return forward(x, scores)

    else:

        def call(x, scores, dy, w1, w2):
            out = forward(x, scores)
            return torch.autograd.grad((out * dy).sum(), (x, w1, w2))

    ms = bencher.bench(call)

    # Two GEMMs per token: [h, 2i] then [i, h]. Backward adds a dgrad and a
    # wgrad pass over the same shapes, so it is three times the forward.
    flops = 2 * rows * (h * 2 * i + i * h) * (1 if phase == "fwd" else 3)
    if metric == "time":
        return ms
    if metric == "throughput":
        return flops / (ms * 1e-3) * 1e-12
    raise ValueError(
        f"{metric} is not defined for a whole expert layer; "
        "use --metric time or throughput"
    )


def run_benchmark(args):
    # Set before any op call: _host_metadata_enabled() reads this per call.
    os.environ[_HOST_METADATA_ENV] = "0"
    shapes = [tuple(args.layer_shape)] if args.layer_shape else _DEFAULT_SHAPES
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    unit = "Time_(ms)" if args.metric == "time" else "TFLOPS"
    benchmark = triton.testing.Benchmark(
        x_names=["rows", "h", "i"],
        x_vals=[list(shape) for shape in shapes],
        line_arg="provider",
        line_vals=list(_PROVIDERS),
        line_names=list(_PROVIDERS),
        ylabel=unit,
        plot_name=f"{get_caller_name_no_ext()}_{args.phase}",
        args={"metric": args.metric, "phase": args.phase},
    )

    @triton.testing.perf_report([benchmark])
    def bench(rows, h, i, metric, phase, provider, **kwargs):
        return _bench_fn(bencher, rows, h, i, metric, provider, phase)

    bench.run(save_path="." if args.o else None, print_data=True)


def parse_args(args: list[str] | None = None):
    parser = get_parser("Pre-routed Sonic MXFP4 expert recipes")
    # A recipe swap is judged on the step time it moves, so time is the default.
    override_parser_action(parser, action="--metric", default="time")
    # One unit of work here is a whole expert layer, not a single kernel, so
    # the per-graph defaults meant for one kernel capture far too much: at the
    # stock 1000 the capture runs out of resources and the process dies.
    override_parser_action(parser, action="--graph-kernels-per-graph", default=4)
    override_parser_action(parser, action="--graph-num-replays", default=5)
    override_parser_action(parser, action="--rot-bufs-min-pool-len", default=2)
    parser.add_argument(
        "-o", action="store_true", default=False, help="Write the plot to the CWD."
    )
    parser.add_argument(
        "--phase",
        choices=("fwd", "fwd_bwd"),
        default="fwd_bwd",
        help="Measure the forward alone or the forward and backward together.",
    )
    parser.add_argument(
        "--layer-shape",
        type=int,
        nargs=3,
        metavar=("ROWS", "HIDDEN", "INTERMEDIATE"),
        help="One layer shape instead of the default sweep.",
    )
    return parser.parse_known_args(args)[0]


def main(args: list[str] | None = None):
    if not torch.cuda.is_available():
        print("CUDA is required")
        sys.exit()
    run_benchmark(parse_args(args))


if __name__ == "__main__":
    main()
