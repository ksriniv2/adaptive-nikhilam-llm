"""
sankalana_vyavakalan.py: Sutra 2 — Saṅkalana-Vyavakalanābhyām (संकलन-व्यवकलनाभ्याम् — "By Addition and by Subtraction").

Mathematical Reference:
    Swami Bharati Krishna Tirtha, "Vedic Mathematics" (1965),
    Chapter 15 (Chunk 88) & Chapter 31.

Modern Linear Algebra Equivalence:
    Fast Matrix Multiplication via Decoupled Sum-Difference Bases (Strassen 1969 / Winograd 1971).
    Reduces the number of recursive block multiplications from 8 to 7,
    achieving O(N^{log_2 7}) = O(N^{2.807}) computational complexity.
"""

from dataclasses import dataclass
from typing import Tuple, Optional, Union
import numpy as np


@dataclass
class OperationStats:
    """Tracks scalar multiplications and additions/subtractions."""
    multiplications: int = 0
    additions_subtractions: int = 0
    recursive_depth: int = 0
    leaf_evaluations: int = 0


def _pad_to_even(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int]]:
    """
    Pads rectangular or odd-sized matrices to square 2^k x 2^k or even dimensions
    for clean block decomposition.
    """
    M, K = A.shape
    K2, N = B.shape
    
    max_dim = max(M, K, N)
    # Find next power of 2 (or next even number)
    next_dim = 1
    while next_dim < max_dim:
        next_dim *= 2
        
    res_dtype = np.result_type(A.dtype, B.dtype)
    A_pad = np.zeros((next_dim, next_dim), dtype=res_dtype)
    B_pad = np.zeros((next_dim, next_dim), dtype=res_dtype)
    
    A_pad[:M, :K] = A
    B_pad[:K, :N] = B
    
    return A_pad, B_pad, (M, K, N)


def _strassen_step(
    A: np.ndarray,
    B: np.ndarray,
    threshold: int,
    stats: Optional[OperationStats] = None,
    depth: int = 0
) -> np.ndarray:
    """
    Recursive Saṅkalana-Vyavakalan 7-product multiplication (Strassen Formulation).
    """
    N = A.shape[0]
    
    if N <= threshold:
        if stats:
            stats.multiplications += N ** 3
            stats.additions_subtractions += N ** 2 * (N - 1)
            stats.leaf_evaluations += 1
            stats.recursive_depth = max(stats.recursive_depth, depth)
        return A @ B
        
    mid = N // 2
    A11, A12 = A[:mid, :mid], A[:mid, mid:]
    A21, A22 = A[mid:, :mid], A[mid:, mid:]
    
    B11, B12 = B[:mid, :mid], B[:mid, mid:]
    B21, B22 = B[mid:, :mid], B[mid:, mid:]
    
    # Vedic Saṅkalana (Addition) & Vyavakalana (Subtraction) decoupled bases:
    # 10 matrix additions/subtractions to form auxiliary terms
    S1 = A21 + A22
    S2 = A11 + A22
    S3 = A21 - A11
    S4 = A11 + A12
    S5 = A12 - A22
    
    T1 = B12 - B22
    T2 = B11 + B22
    T3 = B21 - B11
    T4 = B11 + B12
    T5 = B21 + B22
    
    if stats:
        # 10 additions of size (mid x mid)
        stats.additions_subtractions += 10 * (mid * mid)
        
    # 7 Recursive Subproblems (saving 1 multiplication per 2x2 recursion)
    M1 = _strassen_step(S2, T2, threshold, stats, depth + 1)
    M2 = _strassen_step(S1, B11, threshold, stats, depth + 1)
    M3 = _strassen_step(A11, T1, threshold, stats, depth + 1)
    M4 = _strassen_step(A22, T3, threshold, stats, depth + 1)
    M5 = _strassen_step(S4, B22, threshold, stats, depth + 1)
    M6 = _strassen_step(S3, T4, threshold, stats, depth + 1)
    M7 = _strassen_step(S5, T5, threshold, stats, depth + 1)
    
    # Reconstruct C blocks via Saṅkalana & Vyavakalana (8 additions/subtractions)
    C11 = M1 + M4 - M5 + M7
    C12 = M3 + M5
    C21 = M2 + M4
    C22 = M1 - M2 + M3 + M6
    
    if stats:
        stats.additions_subtractions += 8 * (mid * mid)
        
    C = np.empty_like(A)
    C[:mid, :mid] = C11
    C[:mid, mid:] = C12
    C[mid:, :mid] = C21
    C[mid:, mid:] = C22
    
    return C


def _winograd_step(
    A: np.ndarray,
    B: np.ndarray,
    threshold: int,
    stats: Optional[OperationStats] = None,
    depth: int = 0
) -> np.ndarray:
    """
    Recursive Saṅkalana-Vyavakalan 7-product multiplication (Winograd Formulation).
    Reduces total additions from 18 to 15, accelerating crossover on modern CPUs.
    """
    N = A.shape[0]
    
    if N <= threshold:
        if stats:
            stats.multiplications += N ** 3
            stats.additions_subtractions += N ** 2 * (N - 1)
            stats.leaf_evaluations += 1
            stats.recursive_depth = max(stats.recursive_depth, depth)
        return A @ B
        
    mid = N // 2
    A11, A12 = A[:mid, :mid], A[:mid, mid:]
    A21, A22 = A[mid:, :mid], A[mid:, mid:]
    
    B11, B12 = B[:mid, :mid], B[:mid, mid:]
    B21, B22 = B[mid:, :mid], B[mid:, mid:]
    
    # Winograd Decoupled Bases:
    S1 = A21 + A22
    S2 = S1 - A11
    S3 = A11 - A21
    S4 = A12 - S2
    
    T1 = B12 - B11
    T2 = B22 - T1
    T3 = B22 - B12
    T4 = T2 - B21
    
    if stats:
        stats.additions_subtractions += 8 * (mid * mid)
        
    # 7 Products
    M1 = _winograd_step(A11, B11, threshold, stats, depth + 1)
    M2 = _winograd_step(A12, B21, threshold, stats, depth + 1)
    M3 = _winograd_step(S4, B22, threshold, stats, depth + 1)
    M4 = _winograd_step(A22, T4, threshold, stats, depth + 1)
    M5 = _winograd_step(S1, T1, threshold, stats, depth + 1)
    M6 = _winograd_step(S2, T2, threshold, stats, depth + 1)
    M7 = _winograd_step(S3, T3, threshold, stats, depth + 1)
    
    # 7 Additions/Subtractions to reconstruct
    U1 = M1 + M2
    U2 = M1 + M6
    U3 = U2 + M7
    U4 = U2 + M5
    U5 = U4 + M3
    U6 = U3 - M4
    U7 = U3 + M5
    
    C11 = U1
    C12 = U5
    C21 = U6
    C22 = U7
    
    if stats:
        stats.additions_subtractions += 7 * (mid * mid)
        
    C = np.empty_like(A)
    C[:mid, :mid] = C11
    C[:mid, mid:] = C12
    C[mid:, :mid] = C21
    C[mid:, mid:] = C22
    
    return C


def sankalana_vyavakalan_matmul(
    A: np.ndarray,
    B: np.ndarray,
    threshold: int = 32,
    method: str = "winograd",
    track_stats: bool = False
) -> Union[np.ndarray, Tuple[np.ndarray, OperationStats]]:
    """
    Universal entry point for Saṅkalana-Vyavakalan Matrix Multiplication.
    
    Args:
        A: (M, K) matrix.
        B: (K, N) matrix.
        threshold: Submatrix size below which direct base multiplication is called.
                   Typically 32 or 64.
        method: "winograd" (15 additions) or "strassen" (18 additions).
        track_stats: If True, returns a tuple (C, OperationStats).
        
    Returns:
        C (M, N) or (C, stats).
    """
    A = np.asarray(A)
    B = np.asarray(B)
    
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(f"Matrices must be 2D. Shapes: {A.shape}, {B.shape}")
        
    M, K = A.shape
    K2, N = B.shape
    if K != K2:
        raise ValueError(f"Inner dimensions mismatch: ({M}, {K}) vs ({K2}, {N})")
        
    stats = OperationStats() if track_stats else None
    
    # Pad to power of 2 for clean recursive submatrix partitioning
    A_pad, B_pad, (orig_m, orig_k, orig_n) = _pad_to_even(A, B)
    
    if method == "strassen":
        C_pad = _strassen_step(A_pad, B_pad, threshold=threshold, stats=stats)
    elif method == "winograd":
        C_pad = _winograd_step(A_pad, B_pad, threshold=threshold, stats=stats)
    else:
        raise ValueError(f"Unknown method '{method}'. Choose 'winograd' or 'strassen'.")
        
    # Unpad to original target shape (M, N)
    C = C_pad[:orig_m, :orig_n]
    
    if track_stats:
        return C, stats
    return C
