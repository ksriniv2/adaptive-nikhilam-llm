"""
test_vedic_matrix.py: Comprehensive test suite for Vedic Matrix Multiplication algorithms.
"""

import sys
import os
import unittest
import numpy as np

# Ensure project root is in sys.path (supports both root and tests/ execution)
script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.dirname(script_dir) if os.path.basename(script_dir) == "tests" else script_dir
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from vedicplus.matrix.urdhva_tiryagbhyam import (
    urdhva_tiryagbhyam_matmul,
    urdhva_outer_product_matmul,
    urdhva_tiled_matmul,
    urdhva_bit_multiplier,
    urdhva_bit_matrix_matmul,
    urdhva_vedicmaths_matmul,
    urdhva_matrix_cell_trace,
    verify_matrix_product_casting_nines,
)
from vedicplus.matrix.sankalana_vyavakalan import (
    sankalana_vyavakalan_matmul,
    OperationStats,
)
from vedicplus.matrix.bhavana import (
    bhavana_2x2_matmul,
    bhavana_circulant_matmul,
    is_circulant,
)
from vedicplus.matrix.lopana_sthapana import (
    lopana_sthapana_lu,
    lopana_sthapana_solve,
    paravartya_matrix_inverse,
)
from vedicplus.matrix.hardware_pe import (
    VedicProcessingElement,
    SystolicArraySimulator,
)
from vedicplus.matrix.nikhilam import (
    nikhilam_scalar_multiply,
    nikhilam_quantized_matmul,
    nikhilam_matrix_cell_trace,
    generate_realistic_llm_quantized_weights,
    NikhilamExecutionProfile,
    verify_generalized_nikhilam_all_precisions,
)


class TestUrdhvaTiryagbhyam(unittest.TestCase):
    """Tests for Sutra 1: Ūrdhva-Tiryagbhyām (Vertically and Crosswise)."""
    
    def test_bit_multiplier_integers(self):
        cases = [
            (0, 0), (1, 1), (5, 7), (12, 15), (255, 255),
            (-7, 9), (13, -4), (-20, -30), (1024, 2048)
        ]
        for x, y in cases:
            prod = urdhva_bit_multiplier(x, y, bit_width=32)
            self.assertEqual(prod, x * y, f"Failed for {x} * {y}")
            
    def test_outer_product_square(self):
        np.random.seed(42)
        A = np.random.randn(8, 8)
        B = np.random.randn(8, 8)
        C_expected = A @ B
        C_actual = urdhva_outer_product_matmul(A, B)
        np.testing.assert_allclose(C_actual, C_expected, rtol=1e-12, atol=1e-12)
        
    def test_outer_product_rectangular(self):
        np.random.seed(43)
        A = np.random.randn(5, 12)
        B = np.random.randn(12, 7)
        C_expected = A @ B
        C_actual = urdhva_outer_product_matmul(A, B)
        np.testing.assert_allclose(C_actual, C_expected, rtol=1e-12, atol=1e-12)
        
    def test_tiled_matmul(self):
        np.random.seed(44)
        A = np.random.randn(17, 19)
        B = np.random.randn(19, 13)
        C_expected = A @ B
        for tile_sz in [2, 4, 8, 16, 32]:
            C_actual = urdhva_tiled_matmul(A, B, tile_size=tile_sz)
            np.testing.assert_allclose(C_actual, C_expected, rtol=1e-12, atol=1e-12)
            
    def test_bit_level_matrix_matmul(self):
        np.random.seed(45)
        A = np.random.randint(-15, 15, size=(4, 5))
        B = np.random.randint(-15, 15, size=(5, 4))
        C_expected = A @ B
        C_actual = urdhva_bit_matrix_matmul(A, B, bit_width=16)
        np.testing.assert_array_equal(C_actual, C_expected)


class TestSankalanaVyavakalan(unittest.TestCase):
    """Tests for Sutra 2: Saṅkalana-Vyavakalanābhyām (Fast Decoupled GEMM)."""
    
    def test_strassen_2x2(self):
        A = np.array([[1.0, 2.0], [3.0, 4.0]])
        B = np.array([[5.0, 6.0], [7.0, 8.0]])
        C_expected = A @ B
        C_actual, stats = sankalana_vyavakalan_matmul(
            A, B, threshold=1, method="strassen", track_stats=True
        )
        np.testing.assert_allclose(C_actual, C_expected, rtol=1e-12, atol=1e-12)
        self.assertEqual(stats.multiplications, 7, "Strassen 2x2 must use exactly 7 multiplications")
        
    def test_winograd_2x2(self):
        A = np.array([[2.0, 5.0], [1.0, 3.0]])
        B = np.array([[4.0, -1.0], [2.0, 6.0]])
        C_expected = A @ B
        C_actual, stats = sankalana_vyavakalan_matmul(
            A, B, threshold=1, method="winograd", track_stats=True
        )
        np.testing.assert_allclose(C_actual, C_expected, rtol=1e-12, atol=1e-12)
        self.assertEqual(stats.multiplications, 7, "Winograd 2x2 must use exactly 7 multiplications")
        
    def test_power_of_two_dimensions(self):
        np.random.seed(46)
        for N in [8, 16, 32]:
            A = np.random.randn(N, N)
            B = np.random.randn(N, N)
            C_expected = A @ B
            
            # Strassen
            C_s = sankalana_vyavakalan_matmul(A, B, threshold=4, method="strassen")
            np.testing.assert_allclose(C_s, C_expected, rtol=1e-11, atol=1e-11)
            
            # Winograd
            C_w = sankalana_vyavakalan_matmul(A, B, threshold=4, method="winograd")
            np.testing.assert_allclose(C_w, C_expected, rtol=1e-11, atol=1e-11)
            
    def test_arbitrary_odd_and_rectangular_dimensions(self):
        np.random.seed(47)
        shapes = [(3, 5, 4), (7, 7, 7), (11, 13, 9), (1, 16, 1)]
        for M, K, N in shapes:
            A = np.random.randn(M, K)
            B = np.random.randn(K, N)
            C_expected = A @ B
            
            C_s = sankalana_vyavakalan_matmul(A, B, threshold=4, method="strassen")
            np.testing.assert_allclose(C_s, C_expected, rtol=1e-11, atol=1e-11)
            
            C_w = sankalana_vyavakalan_matmul(A, B, threshold=4, method="winograd")
            np.testing.assert_allclose(C_w, C_expected, rtol=1e-11, atol=1e-11)


class TestBhavanaIdentity(unittest.TestCase):
    """Tests for Brahmagupta's Bhāvanā (Structured & Circulant Systems)."""
    
    def test_bhavana_2x2_identity(self):
        # Structured Pell-type / Brahmagupta matrices with D=2
        D = 2.0
        x1, y1 = 3.0, 2.0
        x2, y2 = 5.0, 1.0
        A = np.array([[x1, D * y1], [y1, x1]])
        B = np.array([[x2, D * y2], [y2, x2]])
        
        C_expected = A @ B
        C_actual = bhavana_2x2_matmul(A, B, D=D)
        np.testing.assert_allclose(C_actual, C_expected, rtol=1e-12, atol=1e-12)
        
    def test_circulant_checker(self):
        N = 4
        first_col = np.array([1.0, 2.0, 3.0, 4.0])
        circ = np.zeros((N, N))
        for j in range(N):
            circ[:, j] = np.roll(first_col, j)
        self.assertTrue(is_circulant(circ))
        
        non_circ = circ.copy()
        non_circ[0, 1] += 1.0
        self.assertFalse(is_circulant(non_circ))
        
    def test_circulant_matmul(self):
        np.random.seed(48)
        for N in [4, 8, 16, 32]:
            a_col = np.random.randn(N)
            b_col = np.random.randn(N)
            A = np.zeros((N, N))
            B = np.zeros((N, N))
            for j in range(N):
                A[:, j] = np.roll(a_col, j)
                B[:, j] = np.roll(b_col, j)
                
            C_expected = A @ B
            C_actual = bhavana_circulant_matmul(A, B)
            np.testing.assert_allclose(C_actual, C_expected, rtol=1e-11, atol=1e-11)
            self.assertTrue(is_circulant(C_actual))


class TestLopanaSthapana(unittest.TestCase):
    """Tests for Sutra 3: Lopana-Sthāpana LU Solver and Parāvartya Inversion."""
    
    def test_lu_decomposition(self):
        np.random.seed(49)
        for N in [3, 5, 8]:
            A = np.random.randn(N, N) + 2.0 * np.eye(N)
            P, L, U = lopana_sthapana_lu(A)
            
            # Check lower unit triangular
            self.assertTrue(np.allclose(np.diag(L), np.ones(N)))
            self.assertTrue(np.allclose(np.triu(L, k=1), 0.0))
            
            # Check upper triangular
            self.assertTrue(np.allclose(np.tril(U, k=-1), 0.0))
            
            # Check PA = LU
            np.testing.assert_allclose(P @ A, L @ U, rtol=1e-12, atol=1e-12)
            
    def test_linear_solver(self):
        np.random.seed(50)
        for N in [3, 6, 10]:
            A = np.random.randn(N, N) + 3.0 * np.eye(N)
            b = np.random.randn(N)
            x_sol = lopana_sthapana_solve(A, b)
            np.testing.assert_allclose(A @ x_sol, b, rtol=1e-11, atol=1e-11)
            
    def test_matrix_inverse(self):
        np.random.seed(51)
        for N in [3, 5, 8]:
            A = np.random.randn(N, N) + 2.0 * np.eye(N)
            A_inv = paravartya_matrix_inverse(A)
            I_N = np.eye(N)
            np.testing.assert_allclose(A @ A_inv, I_N, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(A_inv @ A, I_N, rtol=1e-11, atol=1e-11)


class TestHardwarePE(unittest.TestCase):
    """Tests for Hardware Processing Element and Systolic Array Simulator."""
    
    def test_pe_profiles(self):
        pe = VedicProcessingElement(bit_width=16)
        booth = pe.profile_standard_booth_pe()
        vedic = pe.profile_vedic_pe()
        
        self.assertLess(vedic.critical_path_delay_ns, booth.critical_path_delay_ns)
        self.assertLess(vedic.dynamic_power_mw, booth.dynamic_power_mw)
        self.assertGreaterEqual(vedic.latency_reduction_pct, 20.0)
        self.assertGreaterEqual(vedic.power_reduction_pct, 20.0)
        
    def test_systolic_simulation(self):
        sim = SystolicArraySimulator(array_size=16, bit_width=16)
        res = sim.simulate_matmul(N=64)
        self.assertGreater(res["speedup_factor"], 1.2)
        self.assertLess(res["vedic_latency_us"], res["booth_latency_us"])
        self.assertLess(res["vedic_energy_uj"], res["booth_energy_uj"])


class TestVedicmathsIntegration(unittest.TestCase):
    """Tests for standalone step-wise matrix tracing and Navasesh digital-root integrity."""
    
    def test_vedicmaths_matmul(self):
        np.random.seed(52)
        A = np.random.randint(1, 50, size=(3, 4))
        B = np.random.randint(1, 50, size=(4, 3))
        C_expected = A @ B
        
        # Test urdhva mode
        C_urdhva = urdhva_vedicmaths_matmul(A, B, method="urdhva")
        np.testing.assert_array_equal(C_urdhva, C_expected)
        
        # Test via unified entry point
        C_unified = urdhva_tiryagbhyam_matmul(A, B, mode="vedicmaths")
        np.testing.assert_array_equal(C_unified, C_expected)
        
    def test_matrix_cell_trace(self):
        A = np.array([[12, 23], [34, 45]])
        B = np.array([[56, 67], [78, 89]])
        trace_info = urdhva_matrix_cell_trace(A, B, row_i=0, col_j=0)
        
        self.assertEqual(trace_info["cell"], (0, 0))
        self.assertEqual(trace_info["total_terms"], 2)
        expected_val = 12 * 56 + 23 * 78  # 672 + 1794 = 2466
        self.assertEqual(trace_info["cell_value"], expected_val)
        self.assertEqual(len(trace_info["term_traces"]), 2)
        self.assertEqual(trace_info["term_traces"][0]["product"], 12 * 56)
        self.assertEqual(trace_info["term_traces"][1]["product"], 23 * 78)
        
    def test_casting_out_nines_verification(self):
        np.random.seed(53)
        A = np.random.randint(10, 100, size=(4, 4))
        B = np.random.randint(10, 100, size=(4, 4))
        C_valid = A @ B
        
        is_valid, failed = verify_matrix_product_casting_nines(A, B, C_valid)
        self.assertTrue(is_valid)
        self.assertEqual(len(failed), 0)
        
        # Corrupt one entry
        C_corrupted = C_valid.copy()
        C_corrupted[2, 3] += 1
        is_valid_corrupt, failed_corrupt = verify_matrix_product_casting_nines(A, B, C_corrupted)
        self.assertFalse(is_valid_corrupt)
        self.assertGreaterEqual(len(failed_corrupt), 1)
        # Check that corrupted coordinate (2, 3) was detected
        failed_coords = [(f[0], f[1]) for f in failed_corrupt]
        self.assertIn((2, 3), failed_coords)


class TestNikhilamQuantized(unittest.TestCase):
    """Tests for Adaptive Nikhilam Base-Deviation Quantized LLM Multiplier."""
    
    def test_nikhilam_scalar_exhaustive(self):
        for x in range(16):
            for y in range(16):
                prod, path = nikhilam_scalar_multiply(x, y, base=8, base_log2=3)
                self.assertEqual(prod, x * y, f"Failed for {x} * {y}")
                self.assertIn(path, ["zero_bypass", "unit_bypass", "residual_mult"])
                
    def test_nikhilam_quantized_matmul_exactness(self):
        np.random.seed(54)
        W_q = np.random.randint(0, 16, size=(16, 24))
        X_q = np.random.randint(0, 16, size=(24, 16))
        C_expected = W_q @ X_q
        C_actual, profile = nikhilam_quantized_matmul(W_q, X_q, base=8, base_log2=3)
        np.testing.assert_array_equal(C_actual, C_expected)
        self.assertEqual(profile.total_mac_ops, 16 * 16 * 24)
        
    def test_nikhilam_llama3_quantized_profile(self):
        # 64 x 128 x 64 matrix matching transformer projection tile
        M, K, N = 64, 128, 64
        W_q = generate_realistic_llm_quantized_weights(M, K, distribution="llama3_awq")
        X_q = generate_realistic_llm_quantized_weights(K, N, distribution="llama3_awq")
        
        C_expected = W_q @ X_q
        C_actual, profile = nikhilam_quantized_matmul(W_q, X_q, base=8, base_log2=3)
        
        # 1. 100% Bit-exact
        np.testing.assert_array_equal(C_actual, C_expected)
        
        # 2. Multiplier duty cycle must be <= 20% (>80% bypassed!)
        self.assertLessEqual(profile.multiplier_duty_cycle_pct, 20.0)
        
        # 3. Dynamic energy reduction must exceed 60%
        self.assertGreaterEqual(profile.energy_reduction_pct, 60.0)

    def test_nikhilam_matrix_cell_trace(self):
        W_sample = np.array([[7, 8], [9, 6]], dtype=np.int64)
        X_sample = np.array([[8, 7], [9, 10]], dtype=np.int64)
        trace_info = nikhilam_matrix_cell_trace(W_sample, X_sample, row_i=0, col_j=0, base=8)
        
        self.assertEqual(trace_info["cell"], (0, 0))
        self.assertEqual(trace_info["total_terms"], 2)
        expected_val = 7 * 8 + 8 * 9  # 56 + 72 = 128
        self.assertEqual(trace_info["cell_value"], expected_val)
        self.assertEqual(trace_info["base"], 8)
        self.assertEqual(len(trace_info["term_traces"]), 2)
        self.assertEqual(trace_info["term_traces"][0]["product"], 56)
        self.assertEqual(trace_info["term_traces"][1]["product"], 72)
        self.assertIn("zero_bypass", trace_info["term_traces"][0]["bypass_mode"])

    def test_generalized_radix_k_all_precisions(self):
        """Verifies Radix-2^k Nikhilam across INT4, INT8, INT16, INT32 and FP mantissas."""
        results = verify_generalized_nikhilam_all_precisions()
        for name, is_valid in results.items():
            self.assertTrue(is_valid, f"Verification failed for precision format: {name}")


if __name__ == "__main__":
    unittest.main()
