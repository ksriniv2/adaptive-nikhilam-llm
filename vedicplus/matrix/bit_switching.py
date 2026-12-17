"""
bit_switching.py: Hardware Bit-Level Switching and Activity Profiler for
Generalized Radix-2^k Nikhilam vs. Standard Multipliers across Precisions (INT4, INT8, INT16, INT32).

Detailed Hardware Model:
In digital CMOS VLSI circuits, dynamic switching power is directly governed by:
    P_dynamic = alpha * C_load * V_dd^2 * f
where alpha is the switching activity factor (the number of logic bit transitions and active bit-lines).

1. Standard Multiplier (Array / Booth Multiplier):
   - For N-bit operands X and Y:
   - Core Bit Evaluation Capacity: N * N bit-cells in the multiplier array.
   - Active Partial Products: popcount(X) * popcount(Y).
   - Operand Active Bits: popcount(X) + popcount(Y).
   - Total Multiplier Dynamic Activity: (popcount(X) * popcount(Y)) + popcount(X) + popcount(Y).

2. Adaptive Radix-2^k Nikhilam Multiplier:
   - X * Y = ((X - d_Y) << k) + (d_X * d_Y)
   - Base shift term: ((X - d_Y) << k) is a hardwired copper wire shift.
     In silicon, fixed power-of-two shifts require ZERO logic gates and ZERO clock transitions.
   - Residual multiplier core (d_X * d_Y):
     * If d_X == 0 or d_Y == 0 (Zero-Bypass): Multiplier core is clock-gated (frozen).
       Core bit-cells evaluated = 0. Active partial products = 0.
     * If |d_X| == 1 or |d_Y| == 1 (Unit-Bypass): Multiplier core is bypassed.
       Core bit-cells evaluated = 0. Active partial products = 0 (routed directly to final adder).
     * If |d_X| >= 2 and |d_Y| >= 2 (Residual Mult):
       Core bit-cells evaluated = bit_length(|d_X|) * bit_length(|d_Y|) << N * N.
       Active partial products = popcount(|d_X|) * popcount(|d_Y|).
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Any, Optional
import numpy as np


@dataclass
class BitSwitchingTestCase:
    """Detailed bit-level breakdown for a single multiplication testcase."""
    precision: str
    bit_width: int
    radix_k: int
    base_b0: int
    weight_x: int
    activation_y: int
    exact_product: int
    nikhilam_product: int
    is_exact: bool
    
    # Deviations
    dev_x: int
    dev_y: int
    execution_path: str  # 'zero_bypass', 'unit_bypass', 'residual_mult'
    
    # Standard Multiplier Bit Metrics
    normal_core_cells_evaluated: int      # N * N
    normal_partial_products_on: int       # popcount(X) * popcount(Y)
    normal_operand_bits_on: int           # popcount(X) + popcount(Y)
    normal_total_switching_bits: int      # PP + Operands
    
    # Nikhilam Multiplier Bit Metrics
    nikhilam_core_cells_evaluated: int    # 0 if bypassed; W_dx * W_dy if active
    nikhilam_multiplier_pp_on: int        # 0 if bypassed; popcount(|dx|) * popcount(|dy|)
    nikhilam_adder_bits_on: int           # popcount(X - d_Y)
    nikhilam_total_switching_bits: int    # PP + Adder
    
    # Savings
    core_cells_saved: int
    core_savings_pct: float
    switching_bits_saved: int
    switching_savings_pct: float


@dataclass
class WeightSavingsBaseline:
    """Summary of bit-switching savings grouped by weight value."""
    weight: int
    deviation: int
    frequency: int
    avg_normal_core_cells: float
    avg_nikhilam_core_cells: float
    avg_core_savings_pct: float
    avg_normal_switching_bits: float
    avg_nikhilam_switching_bits: float
    avg_switching_savings_pct: float
    dominant_path: str


def popcount(val: int) -> int:
    """Returns the number of 1-bits (Hamming weight) of an integer."""
    return bin(abs(int(val))).count('1')


def bit_length(val: int) -> int:
    """Returns minimum number of bits needed to represent non-negative integer."""
    v = abs(int(val))
    if v <= 0:
        return 1
    return v.bit_length()


def analyze_single_multiply(
    x: int,
    y: int,
    bit_width: int,
    k: Optional[int] = None,
    precision_name: str = "INT"
) -> BitSwitchingTestCase:
    """
    Analyzes exact bit-level switching between standard multiplication and
    Adaptive Radix-2^k Nikhilam multiplication for a single pair of operands.
    """
    if k is None:
        k = bit_width - 1
    base = 1 << k
    
    x = int(x)
    y = int(y)
    
    # 1. Exact mathematical products
    normal_prod = x * y
    
    # 2. Nikhilam decomposition
    dx = base - x
    dy = base - y
    shift_term = (x - dy) << k
    residual = dx * dy
    nikhilam_prod = shift_term + residual
    is_exact = (normal_prod == nikhilam_prod)
    
    # Determine execution path
    if dx == 0 or dy == 0:
        path = "zero_bypass"
    elif abs(dx) == 1 or abs(dy) == 1:
        path = "unit_bypass"
    else:
        path = "residual_mult"
        
    # --- Standard Multiplier Activity ---
    norm_core_cells = bit_width * bit_width
    norm_pp_on = popcount(x) * popcount(y)
    norm_op_on = popcount(x) + popcount(y)
    norm_total_switching = norm_pp_on + norm_op_on
    
    # --- Nikhilam Multiplier Activity ---
    # Shift term requires only an (N+1)-bit adder for (x - dy). Shifting << k is a 0-cost wire shift.
    nik_adder_on = popcount(x - dy)
    
    if path == "zero_bypass":
        # Multiplier completely clock-gated / frozen
        nik_core_cells = 0
        nik_mult_pp = 0
        nik_total_switching = nik_adder_on
    elif path == "unit_bypass":
        # Multiplier completely bypassed: sign/pass-through directly to adder
        nik_core_cells = 0
        nik_mult_pp = 0
        nik_total_switching = nik_adder_on + popcount(abs(dy) if abs(dx) == 1 else abs(dx))
    else:
        # Residual multiplier: active ONLY for small deviation bit-widths
        w_dx = bit_length(abs(dx))
        w_dy = bit_length(abs(dy))
        nik_core_cells = w_dx * w_dy
        nik_mult_pp = popcount(abs(dx)) * popcount(abs(dy))
        nik_total_switching = nik_adder_on + nik_mult_pp + popcount(abs(dx)) + popcount(abs(dy))
        
    core_saved = norm_core_cells - nik_core_cells
    core_pct = (core_saved / norm_core_cells * 100.0) if norm_core_cells > 0 else 0.0
    
    switch_saved = norm_total_switching - nik_total_switching
    switch_pct = (switch_saved / norm_total_switching * 100.0) if norm_total_switching > 0 else 0.0
    
    return BitSwitchingTestCase(
        precision=precision_name,
        bit_width=bit_width,
        radix_k=k,
        base_b0=base,
        weight_x=x,
        activation_y=y,
        exact_product=normal_prod,
        nikhilam_product=nikhilam_prod,
        is_exact=is_exact,
        dev_x=dx,
        dev_y=dy,
        execution_path=path,
        normal_core_cells_evaluated=norm_core_cells,
        normal_partial_products_on=norm_pp_on,
        normal_operand_bits_on=norm_op_on,
        normal_total_switching_bits=norm_total_switching,
        nikhilam_core_cells_evaluated=nik_core_cells,
        nikhilam_multiplier_pp_on=nik_mult_pp,
        nikhilam_adder_bits_on=nik_adder_on,
        nikhilam_total_switching_bits=nik_total_switching,
        core_cells_saved=core_saved,
        core_savings_pct=round(core_pct, 2),
        switching_bits_saved=switch_saved,
        switching_savings_pct=round(switch_pct, 2)
    )


def compute_weight_savings_baselines(
    testcases: List[BitSwitchingTestCase]
) -> List[WeightSavingsBaseline]:
    """
    Aggregates testcases by weight value to produce average bit-savings per weight.
    """
    by_weight: Dict[int, List[BitSwitchingTestCase]] = {}
    for tc in testcases:
        by_weight.setdefault(tc.weight_x, []).append(tc)
        
    baselines = []
    for w, tcs in sorted(by_weight.items()):
        dev = tcs[0].dev_x
        paths = [t.execution_path for t in tcs]
        dominant_path = max(set(paths), key=paths.count)
        
        avg_norm_core = float(np.mean([t.normal_core_cells_evaluated for t in tcs]))
        avg_nik_core = float(np.mean([t.nikhilam_core_cells_evaluated for t in tcs]))
        avg_core_pct = float(np.mean([t.core_savings_pct for t in tcs]))
        
        avg_norm_sw = float(np.mean([t.normal_total_switching_bits for t in tcs]))
        avg_nik_sw = float(np.mean([t.nikhilam_total_switching_bits for t in tcs]))
        avg_sw_pct = float(np.mean([t.switching_savings_pct for t in tcs]))
        
        baselines.append(WeightSavingsBaseline(
            weight=w,
            deviation=dev,
            frequency=len(tcs),
            avg_normal_core_cells=round(avg_norm_core, 2),
            avg_nikhilam_core_cells=round(avg_nik_core, 2),
            avg_core_savings_pct=round(avg_core_pct, 2),
            avg_normal_switching_bits=round(avg_norm_sw, 2),
            avg_nikhilam_switching_bits=round(avg_nik_sw, 2),
            avg_switching_savings_pct=round(avg_sw_pct, 2),
            dominant_path=dominant_path
        ))
        
    return baselines


def run_precision_bit_analysis(
    bit_width: int,
    k: Optional[int] = None,
    precision_name: str = "INT",
    num_samples: int = 2000,
    seed: int = 42
) -> Tuple[List[BitSwitchingTestCase], List[WeightSavingsBaseline], Dict[str, Any]]:
    """
    Executes comprehensive bit-switching profiling across a realistic quantized
    distribution for a given bit-width (INT4, INT8, INT16, INT32).
    """
    if k is None:
        k = bit_width - 1
    base = 1 << k
    max_val = (1 << bit_width) - 1
    
    np.random.seed(seed)
    # Bell-curve distribution of weights centered around base centroid (Z = 2^k)
    # Neural weights cluster strongly near zero with standard deviation of a few discrete quanta
    scale_w = 1.5
    raw_w = np.random.laplace(loc=0.0, scale=scale_w, size=num_samples)
    weights = np.clip(np.round(raw_w) + base, 0, max_val).astype(np.int64)
    
    # Activations clustered around base with realistic spread
    scale_a = 2.5
    raw_a = np.random.laplace(loc=0.0, scale=scale_a, size=num_samples)
    activations = np.clip(np.round(raw_a) + base, 0, max_val).astype(np.int64)
    
    # Include boundary and key deviation testcases
    boundary_weights = [base, base - 1, base + 1, base - 2, base + 2, 0, max_val]
    boundary_acts = [base, base + 1, base - 1, base + 3, base - 3, base, max_val]
    all_w = boundary_weights + list(weights)
    all_a = boundary_acts + list(activations)
    
    testcases: List[BitSwitchingTestCase] = []
    for w, a in zip(all_w, all_a):
        tc = analyze_single_multiply(int(w), int(a), bit_width=bit_width, k=k, precision_name=precision_name)
        testcases.append(tc)
        
    baselines = compute_weight_savings_baselines(testcases)
    
    # Overall summary metrics
    all_exact = all(t.is_exact for t in testcases)
    total_norm_core = sum(t.normal_core_cells_evaluated for t in testcases)
    total_nik_core = sum(t.nikhilam_core_cells_evaluated for t in testcases)
    overall_core_savings_pct = ((total_norm_core - total_nik_core) / total_norm_core * 100.0) if total_norm_core > 0 else 0.0
    
    total_norm_sw = sum(t.normal_total_switching_bits for t in testcases)
    total_nik_sw = sum(t.nikhilam_total_switching_bits for t in testcases)
    overall_sw_savings_pct = ((total_norm_sw - total_nik_sw) / total_norm_sw * 100.0) if total_norm_sw > 0 else 0.0
    
    zero_bypasses = sum(1 for t in testcases if t.execution_path == "zero_bypass")
    unit_bypasses = sum(1 for t in testcases if t.execution_path == "unit_bypass")
    residual_mults = sum(1 for t in testcases if t.execution_path == "residual_mult")
    n_total = len(testcases)
    
    summary = {
        "precision": precision_name,
        "bit_width": bit_width,
        "radix_k": k,
        "base_b0": base,
        "total_operations": n_total,
        "all_exact": all_exact,
        "zero_bypass_pct": round(zero_bypasses / n_total * 100.0, 2),
        "unit_bypass_pct": round(unit_bypasses / n_total * 100.0, 2),
        "residual_mult_pct": round(residual_mults / n_total * 100.0, 2),
        "total_normal_core_cells": total_norm_core,
        "total_nikhilam_core_cells": total_nik_core,
        "overall_core_savings_pct": round(overall_core_savings_pct, 2),
        "total_normal_switching_bits": total_norm_sw,
        "total_nikhilam_switching_bits": total_nik_sw,
        "overall_switching_savings_pct": round(overall_sw_savings_pct, 2)
    }
    
    return testcases, baselines, summary
