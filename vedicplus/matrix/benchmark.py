"""
benchmark.py: Comparative Benchmark Suite for Vedic Matrix Multiplication.

Benchmarks:
1. Naive Schoolbook GEMM (O(N^3))
2. Ūrdhva-Tiryagbhyām Outer-Product GEMM (Concurrent rank-1 crosswise MAC)
3. Ūrdhva-Tiryagbhyām Tiled Crosswise GEMM
4. Saṅkalana-Vyavakalan GEMM (Strassen 7-Product Formulation)
5. Saṅkalana-Vyavakalan GEMM (Winograd 7-Product Formulation)
6. Brahmagupta Bhāvanā GEMM (Circulant Structured O(N log N))
7. NumPy BLAS Reference Baseline
"""

import time
from dataclasses import dataclass
from typing import Dict, List, Any, Optional
import numpy as np

from vedicplus.matrix.urdhva_tiryagbhyam import (
    urdhva_outer_product_matmul,
    urdhva_tiled_matmul,
)
from vedicplus.matrix.sankalana_vyavakalan import (
    sankalana_vyavakalan_matmul,
    OperationStats,
)
from vedicplus.matrix.bhavana import (
    bhavana_circulant_matmul,
    is_circulant,
)
from vedicplus.matrix.hardware_pe import (
    VedicProcessingElement,
    SystolicArraySimulator,
)


@dataclass
class BenchmarkResult:
    method_name: str
    matrix_dim: int
    mean_latency_ms: float
    gflops: float
    relative_frobenius_error: float
    multiplications: int
    additions: int


def naive_schoolbook_matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Standard triply-nested loop schoolbook matrix multiplication."""
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    for i in range(M):
        for j in range(N):
            s = 0.0
            for k in range(K):
                s += A[i, k] * B[k, j]
            C[i, j] = s
    return C


def create_random_circulant_matrix(N: int) -> np.ndarray:
    """Generates an N x N random circulant matrix."""
    first_col = np.random.randn(N)
    C = np.zeros((N, N), dtype=np.float64)
    for j in range(N):
        C[:, j] = np.roll(first_col, j)
    return C


def run_benchmark_for_dimension(
    N: int,
    repeats: int = 5,
    include_circulant: bool = True
) -> List[BenchmarkResult]:
    """
    Runs performance and numerical error benchmarks across all algorithms for dimension N.
    """
    np.random.seed(42)
    A = np.random.randn(N, N).astype(np.float64)
    B = np.random.randn(N, N).astype(np.float64)
    
    # Baseline truth using high-precision NumPy BLAS
    C_exact = A @ B
    exact_norm = np.linalg.norm(C_exact, ord="fro")
    flops = 2.0 * (N ** 3)
    
    results: List[BenchmarkResult] = []
    
    # 1. NumPy BLAS
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = A @ B
        times.append(time.perf_counter() - t0)
    lat_ms = (sum(times) / len(times)) * 1000.0
    results.append(BenchmarkResult(
        method_name="NumPy BLAS GEMM",
        matrix_dim=N,
        mean_latency_ms=round(lat_ms, 4),
        gflops=round((flops / (lat_ms * 1e-3)) / 1e9, 3),
        relative_frobenius_error=0.0,
        multiplications=N ** 3,
        additions=N ** 3 - N ** 2
    ))
    
    # 2. Ūrdhva-Tiryagbhyām Outer-Product
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        C_urdhva = urdhva_outer_product_matmul(A, B)
        times.append(time.perf_counter() - t0)
    lat_ms = (sum(times) / len(times)) * 1000.0
    err = float(np.linalg.norm(C_urdhva - C_exact, ord="fro") / (exact_norm + 1e-15))
    results.append(BenchmarkResult(
        method_name="Ūrdhva-Tiryagbhyām (Outer-Product)",
        matrix_dim=N,
        mean_latency_ms=round(lat_ms, 4),
        gflops=round((flops / (lat_ms * 1e-3)) / 1e9, 3),
        relative_frobenius_error=err,
        multiplications=N ** 3,
        additions=N ** 3 - N ** 2
    ))
    
    # 3. Ūrdhva-Tiryagbhyām Tiled
    tile_sz = min(32, max(8, N // 2)) if N > 8 else 4
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        C_tiled = urdhva_tiled_matmul(A, B, tile_size=tile_sz)
        times.append(time.perf_counter() - t0)
    lat_ms = (sum(times) / len(times)) * 1000.0
    err = float(np.linalg.norm(C_tiled - C_exact, ord="fro") / (exact_norm + 1e-15))
    results.append(BenchmarkResult(
        method_name=f"Ūrdhva-Tiryagbhyām Tiled (B={tile_sz})",
        matrix_dim=N,
        mean_latency_ms=round(lat_ms, 4),
        gflops=round((flops / (lat_ms * 1e-3)) / 1e9, 3),
        relative_frobenius_error=err,
        multiplications=N ** 3,
        additions=N ** 3 - N ** 2
    ))
    
    # 4. Saṅkalana-Vyavakalan (Strassen 7-Product)
    thresh = max(16, N // 2) if N >= 32 else N
    C_strassen, stats_s = sankalana_vyavakalan_matmul(
        A, B, threshold=thresh, method="strassen", track_stats=True
    )
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = sankalana_vyavakalan_matmul(A, B, threshold=thresh, method="strassen")
        times.append(time.perf_counter() - t0)
    lat_ms = (sum(times) / len(times)) * 1000.0
    err = float(np.linalg.norm(C_strassen - C_exact, ord="fro") / (exact_norm + 1e-15))
    results.append(BenchmarkResult(
        method_name="Saṅkalana-Vyavakalan (Strassen)",
        matrix_dim=N,
        mean_latency_ms=round(lat_ms, 4),
        gflops=round((flops / (lat_ms * 1e-3)) / 1e9, 3),
        relative_frobenius_error=err,
        multiplications=stats_s.multiplications,
        additions=stats_s.additions_subtractions
    ))
    
    # 5. Saṅkalana-Vyavakalan (Winograd 7-Product)
    C_winograd, stats_w = sankalana_vyavakalan_matmul(
        A, B, threshold=thresh, method="winograd", track_stats=True
    )
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = sankalana_vyavakalan_matmul(A, B, threshold=thresh, method="winograd")
        times.append(time.perf_counter() - t0)
    lat_ms = (sum(times) / len(times)) * 1000.0
    err = float(np.linalg.norm(C_winograd - C_exact, ord="fro") / (exact_norm + 1e-15))
    results.append(BenchmarkResult(
        method_name="Saṅkalana-Vyavakalan (Winograd)",
        matrix_dim=N,
        mean_latency_ms=round(lat_ms, 4),
        gflops=round((flops / (lat_ms * 1e-3)) / 1e9, 3),
        relative_frobenius_error=err,
        multiplications=stats_w.multiplications,
        additions=stats_w.additions_subtractions
    ))
    
    # 6. Brahmagupta Bhāvanā (for circulant matrices)
    if include_circulant:
        A_circ = create_random_circulant_matrix(N)
        B_circ = create_random_circulant_matrix(N)
        C_circ_exact = A_circ @ B_circ
        circ_norm = np.linalg.norm(C_circ_exact, ord="fro")
        
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            C_bhavana = bhavana_circulant_matmul(A_circ, B_circ)
            times.append(time.perf_counter() - t0)
        lat_ms = (sum(times) / len(times)) * 1000.0
        err = float(np.linalg.norm(C_bhavana - C_circ_exact, ord="fro") / (circ_norm + 1e-15))
        circ_mults = int(N * np.log2(max(2, N)))
        results.append(BenchmarkResult(
            method_name="Brahmagupta Bhāvanā (Circulant)",
            matrix_dim=N,
            mean_latency_ms=round(lat_ms, 4),
            gflops=round((flops / (lat_ms * 1e-3)) / 1e9, 3),
            relative_frobenius_error=err,
            multiplications=circ_mults,
            additions=circ_mults * 2
        ))
        
    return results
