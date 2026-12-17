"""
test_bit_switching.py: Expanded Unit & Profiling Test Suite for Hardware Bit-Level Switching
and Activity Analysis across Multi-Precision Quantization (INT4, INT8, INT16, INT32).

Verifies:
1. 100% bit-exact correctness between standard multiplication and Radix-2^k Nikhilam across all precisions.
2. Calculation of active multiplier core cells and dynamic switching bits on/off for both methods.
3. Baseline average savings per weight value (centroid, unit deviations, small deviations, outliers).
"""

import sys
import os
import unittest

# Ensure project root is in sys.path (supports both root and tests/ execution)
script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.dirname(script_dir) if os.path.basename(script_dir) == "tests" else script_dir
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from vedicplus.matrix.bit_switching import (
    analyze_single_multiply,
    compute_weight_savings_baselines,
    run_precision_bit_analysis,
    popcount,
    bit_length
)


class TestBitSwitchingAnalysis(unittest.TestCase):
    """Test suite for bit-level switching and savings across quantization formats."""

    def test_popcount_and_bit_length(self):
        """Validates utility bit-counting helpers."""
        self.assertEqual(popcount(0), 0)
        self.assertEqual(popcount(1), 1)
        self.assertEqual(popcount(7), 3)   # 111_2 -> 3
        self.assertEqual(popcount(8), 1)   # 1000_2 -> 1
        self.assertEqual(popcount(15), 4)  # 1111_2 -> 4
        self.assertEqual(bit_length(0), 1)
        self.assertEqual(bit_length(8), 4)
        self.assertEqual(bit_length(32768), 16)

    def test_single_multiply_int4_cases(self):
        """Verifies bit-level on/off metrics on specific INT4 testcases."""
        # Case 1: Centroid weight 8 (dx = 0) -> Zero bypass
        tc1 = analyze_single_multiply(x=8, y=11, bit_width=4, k=3, precision_name="INT4")
        self.assertTrue(tc1.is_exact)
        self.assertEqual(tc1.exact_product, 88)
        self.assertEqual(tc1.nikhilam_product, 88)
        self.assertEqual(tc1.execution_path, "zero_bypass")
        self.assertEqual(tc1.nikhilam_core_cells_evaluated, 0)
        self.assertEqual(tc1.core_savings_pct, 100.0)
        self.assertGreaterEqual(tc1.switching_savings_pct, 40.0)

        # Case 2: Unit deviation weight 7 (dx = 1) -> Unit bypass
        tc2 = analyze_single_multiply(x=7, y=11, bit_width=4, k=3, precision_name="INT4")
        self.assertTrue(tc2.is_exact)
        self.assertEqual(tc2.exact_product, 77)
        self.assertEqual(tc2.nikhilam_product, 77)
        self.assertEqual(tc2.execution_path, "unit_bypass")
        self.assertEqual(tc2.nikhilam_core_cells_evaluated, 0)
        self.assertEqual(tc2.core_savings_pct, 100.0)
        self.assertGreater(tc2.switching_bits_saved, 0)

        # Case 3: Outlier weight 2 (dx = 6, dy = -5) -> Residual multiplier
        tc3 = analyze_single_multiply(x=2, y=13, bit_width=4, k=3, precision_name="INT4")
        self.assertTrue(tc3.is_exact)
        self.assertEqual(tc3.exact_product, 26)
        self.assertEqual(tc3.nikhilam_product, 26)
        self.assertEqual(tc3.execution_path, "residual_mult")
        self.assertGreater(tc3.nikhilam_core_cells_evaluated, 0)

    def test_int4_precision_distribution(self):
        """Profiles INT4 quantization: verifies 100% exactness, core savings > 80%, switching savings > 40%."""
        testcases, baselines, summary = run_precision_bit_analysis(
            bit_width=4, k=3, precision_name="INT4", num_samples=500
        )
        self.assertTrue(summary["all_exact"])
        self.assertEqual(summary["bit_width"], 4)
        self.assertEqual(summary["radix_k"], 3)
        self.assertEqual(summary["base_b0"], 8)
        self.assertGreater(summary["overall_core_savings_pct"], 80.0)
        self.assertGreater(summary["overall_switching_savings_pct"], 40.0)

        # Check that weight 8 (centroid) has 100% core savings
        base_8 = [b for b in baselines if b.weight == 8]
        self.assertTrue(len(base_8) > 0)
        self.assertEqual(base_8[0].avg_core_savings_pct, 100.0)
        self.assertGreater(base_8[0].avg_switching_savings_pct, 50.0)

    def test_int8_precision_distribution(self):
        """Profiles INT8 quantization (B_0 = 128, k = 7)."""
        testcases, baselines, summary = run_precision_bit_analysis(
            bit_width=8, k=7, precision_name="INT8", num_samples=500
        )
        self.assertTrue(summary["all_exact"])
        self.assertEqual(summary["bit_width"], 8)
        self.assertEqual(summary["radix_k"], 7)
        self.assertEqual(summary["base_b0"], 128)
        self.assertGreater(summary["overall_core_savings_pct"], 85.0)
        self.assertGreater(summary["overall_switching_savings_pct"], 35.0)

        # Check centroid weight 128
        base_128 = [b for b in baselines if b.weight == 128]
        self.assertTrue(len(base_128) > 0)
        self.assertEqual(base_128[0].avg_core_savings_pct, 100.0)

    def test_int16_precision_distribution(self):
        """Profiles INT16 quantization (B_0 = 32,768, k = 15)."""
        testcases, baselines, summary = run_precision_bit_analysis(
            bit_width=16, k=15, precision_name="INT16", num_samples=500
        )
        self.assertTrue(summary["all_exact"])
        self.assertEqual(summary["bit_width"], 16)
        self.assertEqual(summary["radix_k"], 15)
        self.assertEqual(summary["base_b0"], 32768)
        self.assertGreater(summary["overall_core_savings_pct"], 85.0)
        self.assertGreater(summary["overall_switching_savings_pct"], 30.0)

        # Check centroid weight 32768
        base_mid = [b for b in baselines if b.weight == 32768]
        self.assertTrue(len(base_mid) > 0)
        self.assertEqual(base_mid[0].avg_core_savings_pct, 100.0)

    def test_int32_precision_distribution(self):
        """Profiles INT32 quantization (B_0 = 2,147,483,648, k = 31)."""
        testcases, baselines, summary = run_precision_bit_analysis(
            bit_width=32, k=31, precision_name="INT32", num_samples=500
        )
        self.assertTrue(summary["all_exact"])
        self.assertEqual(summary["bit_width"], 32)
        self.assertEqual(summary["radix_k"], 31)
        self.assertEqual(summary["base_b0"], 2147483648)
        self.assertGreater(summary["overall_core_savings_pct"], 85.0)
        self.assertGreater(summary["overall_switching_savings_pct"], 25.0)

        # Check centroid weight
        base_mid = [b for b in baselines if b.weight == 2147483648]
        self.assertTrue(len(base_mid) > 0)
        self.assertEqual(base_mid[0].avg_core_savings_pct, 100.0)


if __name__ == "__main__":
    unittest.main()
