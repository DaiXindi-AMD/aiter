# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""
The gfx950 AFP4WFP4 table keeps the retuned M_GEQ_2048 entries for the two
attention-projection shapes of a 2048-hidden MoE model.

Both shapes shipped with ``num_warps=8`` (and N=5120 additionally with
``BLOCK_SIZE_N=256``), which measured 2.5-3.9x slower than the entries asserted
here across M in 2048..16384 on gfx950, for bit-identical output. Reverting
either field turns the MXFP4 attention projections from a win into a loss
against BF16, so they are pinned.

Reads the shipped JSON directly: no torch, no GPU.

Run:
    python3 -m unittest op_tests.tuning_tests.test_afp4wfp4_attention_shapes -v
"""

import json
import pathlib
import unittest

CONFIG_DIR = (
    pathlib.Path(__file__).resolve().parents[2]
    / "aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp4wfp4"
)

# (N, K_logical) -> the fields that must survive a retune of the table.
PINNED = {
    (5120, 2048): {"BLOCK_SIZE_N": 128, "num_warps": 4},
    (4096, 2048): {"BLOCK_SIZE_N": 256, "num_warps": 4},
}


class TestAfp4wfp4AttentionShapes(unittest.TestCase):
    def _entry(self, n, k):
        path = CONFIG_DIR / f"GEMM-AFP4WFP4-N={n}-K={k}.json"
        self.assertTrue(path.is_file(), path)
        return json.loads(path.read_text())["M_GEQ_2048"]

    def test_attention_shapes_keep_the_retuned_entry(self):
        for (n, k), expected in PINNED.items():
            entry = self._entry(n, k)
            actual = {field: entry[field] for field in expected}
            self.assertEqual(actual, expected, f"N={n} K={k}")

    def test_attention_shapes_are_not_k_split(self):
        # mxfp4_linear's fast path is only taken when the config is single-split.
        for n, k in PINNED:
            self.assertEqual(self._entry(n, k).get("NUM_KSPLIT", 1), 1, f"N={n} K={k}")


if __name__ == "__main__":
    unittest.main()
