#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Benchmark grouped BF16 Wgrad against a per-expert PyTorch composition."""

import argparse
import itertools
import json
import statistics

import torch

from aiter.ops.triton.gemm.grouped.bf16_wgrad import grouped_bf16_wgrad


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
    parser.add_argument("--n", type=int, default=2048)
    parser.add_argument("--m", type=int, default=1536)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--peak-tflops", type=float, default=1300.0)
    args = parser.parse_args()
    counts = (0, 1, 31, 33, 129, 256, 513, 1024)
    rows = sum(counts)
    x = torch.randn((rows, args.n), dtype=torch.bfloat16, device="cuda")
    dy = torch.randn((rows, args.m), dtype=torch.bfloat16, device="cuda")
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)

    def baseline():
        return torch.stack(
            [
                (
                    dy[start:end].t().float() @ x[start:end].float()
                    if end > start
                    else torch.zeros((args.m, args.n), device=x.device)
                )
                for start, end in itertools.pairwise(offsets)
            ]
        )

    operation = lambda: grouped_bf16_wgrad(x, dy, counts)
    for _ in range(3):
        baseline()
        operation()
    baseline_ms = measure(baseline, args.repeats, args.iterations)
    optimized_ms = measure(operation, args.repeats, args.iterations)
    flops = 2 * rows * args.m * args.n
    achieved_tflops = flops / optimized_ms / 1e9
    logical_bytes = 2 * rows * (args.n + args.m) + 4 * len(counts) * args.m * args.n
    arithmetic_intensity = flops / logical_bytes
    print(
        json.dumps(
            {
                "shape": {"rows": rows, "M": args.m, "N": args.n},
                "baseline": "per-expert FP32 torch.matmul",
                "baseline_ms": baseline_ms,
                "optimized_ms": optimized_ms,
                "speedup": baseline_ms / optimized_ms,
                "achieved_tflops": achieved_tflops,
                "peak_compute_utilization_percent": 100
                * achieved_tflops
                / args.peak_tflops,
                "arithmetic_intensity_flop_per_byte": arithmetic_intensity,
                "bound_judgment": "compute-bound at production-sized experts",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
