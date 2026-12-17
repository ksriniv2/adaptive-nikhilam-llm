"""
lopana_sthapana.py: Sutra 3 — Lopana-Sthāpanābhyām (लोपन-स्थापनाभ्याम् — "By Elimination and by Retention")
and Parāvartya Yojayet (परावर्त्य योजयेत् — "Transpose and Apply").

Mathematical Reference:
    Swami Bharati Krishna Tirtha, "Vedic Mathematics" (1965),
    Chapter 5, Chapter 15 & Chapter 20 (Chunks 105–108).

Modern Linear Algebra Equivalence:
    Direct Linear System Solvers (Ax = b), Gaussian Elimination with Partial Pivoting,
    LU Matrix Factorization (PA = LU), and Determinant-Free In-Place Matrix Inversion.
"""

from typing import Tuple
import numpy as np


def lopana_sthapana_lu(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes LU Decomposition with Partial Pivoting using Vedic Lopana-Sthāpanābhyām:
        P @ A = L @ U
        
    - Lopana ("Elimination"): Systematically clears column sub-diagonal elements.
    - Sthāpana ("Retention"): Retains the cross-multiplier coefficients in lower unit matrix L.
    - Pivoting: Dynamically selects the maximum pivot element for numerical stability.
    
    Args:
        A: (N, N) square non-singular matrix.
        
    Returns:
        P: (N, N) permutation matrix.
        L: (N, N) lower triangular matrix with unit diagonal.
        U: (N, N) upper triangular matrix.
    """
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"Matrix must be square. Shape: {A.shape}")
        
    N = A.shape[0]
    L = np.eye(N, dtype=np.float64)
    U = A.copy()
    P = np.eye(N, dtype=np.float64)
    
    for i in range(N):
        # Sthāpana (Retention of optimal pivot): Find pivot row
        pivot_idx = i + np.argmax(np.abs(U[i:, i]))
        if abs(U[pivot_idx, i]) < 1e-14:
            raise np.linalg.LinAlgError("Matrix is singular or near-singular.")
            
        # Swap rows in U, P, and already computed parts of L
        if pivot_idx != i:
            U[[i, pivot_idx], :] = U[[pivot_idx, i], :]
            P[[i, pivot_idx], :] = P[[pivot_idx, i], :]
            if i > 0:
                L[[i, pivot_idx], :i] = L[[pivot_idx, i], :i]
                
        # Lopana (Elimination): Eliminate column entries below pivot
        pivot_val = U[i, i]
        for j in range(i + 1, N):
            multiplier = U[j, i] / pivot_val
            L[j, i] = multiplier  # Sthāpana: retain multiplier in L
            U[j, i:] -= multiplier * U[i, i:]  # Lopana: eliminate row
            U[j, i] = 0.0
            
    return P, L, U


def lopana_sthapana_solve(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Solves the linear system A @ x = b using Lopana-Sthāpana LU decomposition
    and Parāvartya Yojayet ("Transpose and Apply") forward-backward substitution.
    
    Args:
        A: (N, N) coefficient matrix.
        b: (N,) or (N, K) right-hand side vector/matrix.
        
    Returns:
        x: Solution vector/matrix.
    """
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    N = A.shape[0]
    
    P, L, U = lopana_sthapana_lu(A)
    
    # Apply permutation: b_perm = P @ b
    b_perm = P @ b
    
    # Parāvartya Yojayet: Step 1 — Forward substitution L @ y = b_perm
    if b.ndim == 1:
        y = np.zeros(N, dtype=np.float64)
        for i in range(N):
            y[i] = b_perm[i] - np.dot(L[i, :i], y[:i])
            
        # Parāvartya Yojayet: Step 2 — Backward substitution U @ x = y
        x = np.zeros(N, dtype=np.float64)
        for i in range(N - 1, -1, -1):
            x[i] = (y[i] - np.dot(U[i, i + 1:], x[i + 1:])) / U[i, i]
        return x
    else:
        # Multiple right-hand sides
        K = b.shape[1]
        x = np.zeros((N, K), dtype=np.float64)
        for col in range(K):
            x[:, col] = lopana_sthapana_solve(A, b[:, col])
        return x


def paravartya_matrix_inverse(A: np.ndarray) -> np.ndarray:
    """
    Computes A^{-1} using Parāvartya Yojayet applied to the identity matrix I_N.
    Solves A @ X = I_N simultaneously.
    
    Args:
        A: (N, N) invertible matrix.
        
    Returns:
        A_inv: (N, N) inverse matrix.
    """
    A = np.asarray(A, dtype=np.float64)
    N = A.shape[0]
    I_N = np.eye(N, dtype=np.float64)
    return lopana_sthapana_solve(A, I_N)
