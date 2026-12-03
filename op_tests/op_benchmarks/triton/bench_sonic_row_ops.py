#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Benchmark Sonic row score/dot fusions against eager PyTorch compositions."""

import argparse
import json
import statistics

import torch

from aiter.ops.triton.moe.sonic_row_ops import row_dot_fp32, row_scale_fp32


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
    parser.add_argument("--rows", type=int, default=33024)
    parser.add_argument("--features", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--peak-tbps", type=float, default=8.0)
    args = parser.parse_args()
    x = torch.randn((args.rows, args.features), dtype=torch.bfloat16, device="cuda")
    y = torch.randn_like(x)
    score = torch.randn((args.rows,), dtype=torch.float32, device="cuda")
    providers = {
        "scale_eager": lambda: (x.float() * score[:, None]).to(x.dtype),
        "scale_fused": lambda: row_scale_fp32(x, score),
        "dot_eager": lambda: (x.float() * y.float()).sum(-1),
        "dot_fused": lambda: row_dot_fp32(x, y),
    }
    for operation in providers.values():
        operation()
    timings = {
        name: measure(operation, args.repeats, args.iterations)
        for name, operation in providers.items()
    }
    scale_bytes = x.numel() * (x.element_size() * 2) + score.numel() * 4
    scale_tbps = scale_bytes / timings["scale_fused"] / 1e9
    dot_bytes = x.numel() * (2 * x.element_size()) + args.rows * 4
    dot_tbps = dot_bytes / timings["dot_fused"] / 1e9
    print(
        json.dumps(
            {
                "shape": list(x.shape),
                "timings_ms": timings,
                "scale_speedup": timings["scale_eager"] / timings["scale_fused"],
                "dot_speedup": timings["dot_eager"] / timings["dot_fused"],
                "scale_logical_tbps": scale_tbps,
                "dot_logical_tbps": dot_tbps,
                "scale_peak_bandwidth_percent": 100 * scale_tbps / args.peak_tbps,
                "dot_peak_bandwidth_percent": 100 * dot_tbps / args.peak_tbps,
                "arithmetic_intensity": "below 1 FLOP/byte; memory-bound",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
