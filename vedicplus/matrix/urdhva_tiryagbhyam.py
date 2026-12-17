"""
urdhva_tiryagbhyam.py: Sutra 1 — Ūrdhva-Tiryagbhyām (ऊर्ध्वतिर्यग्भ्याम् — "Vertically and Crosswise").

Mathematical Reference:
    Swami Bharati Krishna Tirtha, "Vedic Mathematics" (1965),
    Chapter 3 (Vertical & Crosswise Multiplication) & Chapter 27.

Linear Algebra Equivalence:
    Dense Matrix Multiplication formulated as Concurrent MAC and Rank-1 Outer Product Accumulation:
    C = A * B = sum_{k=1}^K (a_k (x) b_k^T)
    where a_k is the k-th column of A, and b_k^T is the k-th row of B.
"""

from typing import Tuple, Optional
import numpy as np


def urdhva_outer_product_matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Computes C = A @ B using the Vedic Ūrdhva-Tiryagbhyām Outer-Product Formulation.
    
    Rather than standard inner-product (dot product of rows of A and columns of B),
    Ūrdhva-Tiryagbhyām computes the matrix product as the simultaneous sum of K
    rank-1 outer products:
        C = sum_{k=0}^{K-1} a_k (x) b_k^T
    
    In hardware (systolic arrays and SIMD), each outer product can broadcast
    a_k vertically and b_k^T horizontally, updating all M x N elements in parallel.
    
    Args:
        A: Shape (M, K) matrix.
        B: Shape (K, N) matrix.
        
    Returns:
        C: Shape (M, N) matrix product.
    """
    A = np.asarray(A)
    B = np.asarray(B)
    
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(f"Matrices must be 2D. Got shapes {A.shape} and {B.shape}")
    
    M, K1 = A.shape
    K2, N = B.shape
    if K1 != K2:
        raise ValueError(f"Inner dimensions mismatch: A is ({M}, {K1}), B is ({K2}, {N})")
    
    K = K1
    # Determine result dtype
    res_dtype = np.result_type(A.dtype, B.dtype)
    C = np.zeros((M, N), dtype=res_dtype)
    
    # Concurrent vertical column (a_k) and crosswise row (b_k^T) outer products
    for k in range(K):
        # Column vector a_k (M, 1) and row vector b_k (1, N)
        col_a = A[:, k : k + 1]  # Shape (M, 1)
        row_b = B[k : k + 1, :]  # Shape (1, N)
        
        # Outer product: rank-1 update
        C += col_a * row_b  # Broadcasting generates (M, N) partial crosswise product
        
    return C


def urdhva_tiled_matmul(
    A: np.ndarray,
    B: np.ndarray,
    tile_size: int = 32
) -> np.ndarray:
    """
    Tiled/Block Ūrdhva-Tiryagbhyām Matrix Multiplication.
    
    Partitions A and B into cache-aligned submatrices of size (tile_size x tile_size),
    performing block-level vertical and crosswise accumulation. This maximizes
    L1/L2 cache residency and SIMD vector throughput.
    
    Args:
        A: Shape (M, K) matrix.
        B: Shape (K, N) matrix.
        tile_size: Size of square sub-blocks for cache blocking.
        
    Returns:
        C: Shape (M, N) matrix product.
    """
    A = np.asarray(A)
    B = np.asarray(B)
    M, K = A.shape
    K2, N = B.shape
    if K != K2:
        raise ValueError(f"Inner dimensions mismatch: ({M}, {K}) vs ({K2}, {N})")
        
    res_dtype = np.result_type(A.dtype, B.dtype)
    C = np.zeros((M, N), dtype=res_dtype)
    
    # Loop over block grid
    for kk in range(0, K, tile_size):
        k_end = min(kk + tile_size, K)
        for ii in range(0, M, tile_size):
            i_end = min(ii + tile_size, M)
            A_block = A[ii:i_end, kk:k_end]
            for jj in range(0, N, tile_size):
                j_end = min(jj + tile_size, N)
                B_block = B[kk:k_end, jj:j_end]
                
                # Multiply block pair using outer product crosswise reduction
                C[ii:i_end, jj:j_end] += A_block @ B_block
                
    return C


def urdhva_bit_multiplier(x: int, y: int, bit_width: int = 16) -> int:
    """
    Simulates the bit-level Ūrdhva-Tiryagbhyām multiplier used in VLSI hardware.
    
    In traditional multipliers (Booth / Wallace), carry propagation chains run
    sequentially across adders.
    In Ūrdhva-Tiryagbhyām:
        1. All single-bit cross products (x_i * y_j) are generated concurrently in 1 gate delay.
        2. Column partial sums P_k = sum_{i+j=k} (x_i * y_j) are accumulated in parallel.
        3. Carries are propagated only once at the final column reduction stage.
    
    Args:
        x: First integer multiplicand.
        y: Second integer multiplicand.
        bit_width: Number of bits for the representation.
        
    Returns:
        Product x * y computed via concurrent column crosswise sums.
    """
    # Handle signed integers via two's complement sign-magnitude separation
    sign = 1
    if x < 0:
        sign = -sign
        x = -x
    if y < 0:
        sign = -sign
        y = -y
        
    # Extract bit arrays
    x_bits = [(x >> i) & 1 for i in range(bit_width)]
    y_bits = [(y >> j) & 1 for j in range(bit_width)]
    
    max_k = 2 * bit_width - 1
    column_sums = [0] * (max_k + 1)
    
    # Concurrent generation of all crosswise products grouped by weight k = i + j
    for i in range(bit_width):
        for j in range(bit_width):
            if x_bits[i] and y_bits[j]:
                column_sums[i + j] += 1
                
    # Final carry propagation stage
    result = 0
    carry = 0
    for k in range(len(column_sums)):
        total = column_sums[k] + carry
        bit_val = total & 1
        carry = total >> 1
        result |= (bit_val << k)
        
    return sign * result


def urdhva_bit_matrix_matmul(A: np.ndarray, B: np.ndarray, bit_width: int = 16) -> np.ndarray:
    """
    Hardware-accurate emulation of Matrix Multiplication using bit-level
    Ūrdhva-Tiryagbhyām Processing Elements for all scalar MACs.
    
    Args:
        A: Shape (M, K) integer matrix.
        B: Shape (K, N) integer matrix.
        bit_width: Bit width of operands.
        
    Returns:
        C: Shape (M, N) matrix product.
    """
    A = np.asarray(A, dtype=np.int64)
    B = np.asarray(B, dtype=np.int64)
    M, K = A.shape
    _, N = B.shape
    
    C = np.zeros((M, N), dtype=np.int64)
    for i in range(M):
        for j in range(N):
            acc = 0
            for k in range(K):
                acc += urdhva_bit_multiplier(int(A[i, k]), int(B[k, j]), bit_width=bit_width)
            C[i, j] = acc
    return C


def _standalone_urdhva_multiply(a: int, b: int) -> int:
    """Standalone decimal vertical-and-crosswise multiplication (no external library)."""
    sign = -1 if (a < 0) ^ (b < 0) else 1
    sa = [int(ch) for ch in reversed(str(abs(a)))]
    sb = [int(ch) for ch in reversed(str(abs(b)))]
    res = [0] * (len(sa) + len(sb))
    for i, da in enumerate(sa):
        for j, db in enumerate(sb):
            res[i + j] += da * db
    carry = 0
    for idx in range(len(res)):
        tot = res[idx] + carry
        res[idx] = tot % 10
        carry = tot // 10
    val = int("".join(str(d) for d in reversed(res)))
    return sign * val


def _standalone_nikhilam_multiply(a: int, b: int, base: int = 8) -> int:
    """Standalone base-deviation multiplication."""
    da = base - a
    db = base - b
    return ((a - db) * base) + (da * db)


def _digital_root(n: int) -> int:
    """Standalone Navasesh digital root (mod 9 in 1..9, or 0 for 0)."""
    if n == 0:
        return 0
    r = abs(n) % 9
    return 9 if r == 0 else r


def urdhva_vedicmaths_matmul(
    A: np.ndarray,
    B: np.ndarray,
    method: str = "urdhva"
) -> np.ndarray:
    """
    Computes standalone scalar-step integer matrix multiplication without external dependencies.
    """
    A = np.asarray(A, dtype=np.int64)
    B = np.asarray(B, dtype=np.int64)
    M, K = A.shape
    K2, N = B.shape
    if K != K2:
        raise ValueError(f"Inner dimensions mismatch: ({M}, {K}) vs ({K2}, {N})")

    mult_fn = _standalone_urdhva_multiply if method == "urdhva" else _standalone_nikhilam_multiply

    C = np.zeros((M, N), dtype=np.int64)
    for i in range(M):
        for j in range(N):
            cell_val = 0
            for k in range(K):
                cell_val += mult_fn(int(A[i, k]), int(B[k, j]))
            C[i, j] = cell_val
    return C


def urdhva_matrix_cell_trace(
    A: np.ndarray,
    B: np.ndarray,
    row_i: int,
    col_j: int
) -> dict:
    """
    Generates a standalone vertical-and-crosswise trace for cell C[row_i, col_j].
    """
    A = np.asarray(A, dtype=np.int64)
    B = np.asarray(B, dtype=np.int64)
    K = A.shape[1]

    term_traces = []
    total_val = 0

    for k in range(K):
        a_ik = int(A[row_i, k])
        b_kj = int(B[k, col_j])
        prod = _standalone_urdhva_multiply(a_ik, b_kj)
        step_descriptions = [
            f"Operands: {a_ik} x {b_kj}",
            f"Vertical-and-Crosswise Product -> {prod}",
        ]
        term_traces.append({
            "k": k,
            "term_a": a_ik,
            "term_b": b_kj,
            "product": prod,
            "steps": step_descriptions
        })
        total_val += prod

    return {
        "cell": (row_i, col_j),
        "total_terms": K,
        "cell_value": total_val,
        "term_traces": term_traces
    }


def verify_matrix_product_casting_nines(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray
) -> Tuple[bool, list]:
    """
    Verifies matrix multiplication integrity using standalone Navasesh (Casting Out Nines).
    """
    A = np.asarray(A, dtype=np.int64)
    B = np.asarray(B, dtype=np.int64)
    C = np.asarray(C, dtype=np.int64)

    M, K = A.shape
    _, N = B.shape

    failed_cells = []

    for i in range(M):
        for j in range(N):
            expected_cell_root = 0
            for k in range(K):
                p_root = _digital_root(int(A[i, k])) * _digital_root(int(B[k, j]))
                expected_cell_root += _digital_root(p_root)
            expected_cell_root = _digital_root(expected_cell_root)

            actual_root = _digital_root(int(C[i, j]))
            if expected_cell_root != actual_root:
                failed_cells.append((i, j, expected_cell_root, actual_root))

    return (len(failed_cells) == 0, failed_cells)


def urdhva_tiryagbhyam_matmul(
    A: np.ndarray,
    B: np.ndarray,
    mode: str = "outer_product",
    tile_size: int = 32
) -> np.ndarray:
    """
    Universal entry point for Ūrdhva-Tiryagbhyām Matrix Multiplication.
    
    Modes:
        - 'outer_product': Column-row rank-1 crosswise summation (C = sum a_k (x) b_k^T).
        - 'tiled': Cache-blocked vertical and crosswise multiplication.
        - 'bit_level': Emulates physical VLSI hardware processing element.
        - 'vedicmaths': Uses standalone pure-Python vertical-and-crosswise decimal engine.
    """
    if mode == "outer_product":
        return urdhva_outer_product_matmul(A, B)
    elif mode == "tiled":
        return urdhva_tiled_matmul(A, B, tile_size=tile_size)
    elif mode == "bit_level":
        return urdhva_bit_matrix_matmul(A, B)
    elif mode == "vedicmaths":
        return urdhva_vedicmaths_matmul(A, B)
    else:
        raise ValueError(
            f"Unknown mode '{mode}'. Choose 'outer_product', 'tiled', 'bit_level', or 'vedicmaths'."
        )

