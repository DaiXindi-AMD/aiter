#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Benchmark grouped column-wise MXFP4 quantization against per-expert quant."""

import argparse
import itertools
import json
import statistics

import torch

from aiter.ops.triton.gemm.grouped.mxfp4_wgrad import (
    prepare_mxfp4_wgrad_metadata,
)
from aiter.ops.triton.quant.grouped_mxfp4_colwise import (
    quantize_grouped_mxfp4_colwise,
)
from aiter.ops.triton.quant.quant import dynamic_mxfp4_quant


def measure(operation, repeats, iterations):
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            operation()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iterations)
    return statistics.median(samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--peak-tbps", type=float, default=8.0)
    args = parser.parse_args()
    counts = (1536, 1280, 1152, 1024, 960, 896, 768, 640) * 4
    x = torch.randn((sum(counts), args.features), dtype=torch.bfloat16, device="cuda")
    metadata = prepare_mxfp4_wgrad_metadata(
        counts, x.device, pad_multiple=256, backend="gluon"
    )
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)

    def baseline():
        return [
            dynamic_mxfp4_quant(x[start:end].t().contiguous())
            for start, end in itertools.pairwise(offsets)
            if end > start
        ]

    operation = lambda: quantize_grouped_mxfp4_colwise(x, metadata)
    for _ in range(3):
        baseline()
        operation()
    baseline_ms = measure(baseline, args.repeats, args.iterations)
    optimized_ms = measure(operation, args.repeats, args.iterations)
    logical_bytes = x.numel() * x.element_size()
    effective_tbps = logical_bytes / optimized_ms / 1e9
    print(
        json.dumps(
            {
                "shape": list(x.shape),
                "baseline": "per-expert transpose + dynamic_mxfp4_quant",
                "baseline_ms": baseline_ms,
                "optimized_ms": optimized_ms,
                "speedup": baseline_ms / optimized_ms,
                "logical_input_tbps": effective_tbps,
                "peak_bandwidth_utilization_percent": 100
                * effective_tbps
                / args.peak_tbps,
                "arithmetic_intensity": "quantization is memory-bound",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
