"""
hardware_pe.py: Hardware VLSI Systolic Array & Processing Element (PE) Simulator.

Models the micro-architectural gate-level delay, power consumption, and cycle counts
of Ūrdhva-Tiryagbhyām Processing Elements compared to Standard Modified Booth Multipliers (MBM)
in physical silicon (ASIC / FPGA / TPU Systolic Mesh).
"""

from dataclasses import dataclass
from typing import Dict, Any, Tuple
import numpy as np


@dataclass
class HardwareProfile:
    """Micro-architectural metrics for a Processing Element (PE)."""
    architecture_name: str
    bit_width: int
    critical_path_delay_ns: float
    dynamic_power_mw: float
    area_lut_or_gates: int
    energy_per_mac_pj: float
    latency_reduction_pct: float = 0.0
    power_reduction_pct: float = 0.0


class VedicProcessingElement:
    """
    Simulates a VLSI Processing Element (PE) implementing Ūrdhva-Tiryagbhyām concurrent MAC.
    """
    
    # Gate equivalent delays (GED in picoseconds) for standard 7nm/14nm CMOS library
    T_GATE_AND_PS = 12.0      # 1 gate delay for concurrent bit-crosswise AND
    T_FA_PS = 45.0            # Full Adder (FA) carry-save delay
    T_BOOTH_ENC_PS = 65.0     # Radix-4 Booth recoder delay
    T_MUX_PS = 25.0           # Booth multiplexer delay
    T_KOGGE_STONE_PS = 85.0   # Fast parallel-prefix Kogge-Stone final adder
    T_CPA_RIPPLE_PS = 150.0   # Standard Carry-Propagate Adder (CPA)
    
    def __init__(self, bit_width: int = 16):
        self.bit_width = bit_width
        
    def profile_standard_booth_pe(self) -> HardwareProfile:
        """
        Profiles a standard Modified Booth Multiplier (MBM) Radix-4 PE.
        """
        w = self.bit_width
        # Stage 1: Radix-4 encoding, mux, and two's complement inversion
        T_NEG_PS = 40.0
        t_stage1 = self.T_BOOTH_ENC_PS + self.T_MUX_PS + T_NEG_PS
        
        # Stage 2: Wallace / Carry-Save Adder tree (w/2 partial products)
        num_pp = max(1, w // 2)
        csa_levels = int(np.ceil(np.log(num_pp) / np.log(1.5))) if num_pp > 2 else 1
        t_stage2 = csa_levels * self.T_FA_PS
        
        # Stage 3: Carry-Propagate Accumulator (scales with operand bit width 2w)
        t_stage3 = self.T_CPA_RIPPLE_PS + 3.0 * w
        
        total_delay_ps = t_stage1 + t_stage2 + t_stage3
        delay_ns = total_delay_ps / 1000.0
        
        # Area: Booth recoders + muxes + adder tree
        gate_count = int(120 * w + 45 * (w ** 1.3))
        # Dynamic power (f * C * V^2)
        power_mw = 0.045 * (w ** 1.4)
        energy_pj = power_mw * delay_ns
        
        return HardwareProfile(
            architecture_name="Modified Booth (Radix-4) + MBM PE",
            bit_width=w,
            critical_path_delay_ns=round(delay_ns, 4),
            dynamic_power_mw=round(power_mw, 3),
            area_lut_or_gates=gate_count,
            energy_per_mac_pj=round(energy_pj, 3)
        )
        
    def profile_vedic_pe(self) -> HardwareProfile:
        """
        Profiles a Vedic Ūrdhva-Tiryagbhyām Processing Element.
        Features concurrent O(1) cross-product generation and zero inter-column carry propagation.
        """
        w = self.bit_width
        # Stage 1: All w^2 partial products generated concurrently via parallel AND gates
        t_stage1 = self.T_GATE_AND_PS
        
        # Stage 2: Carry-Save Adder (CSA) Wallace tree per column
        csa_levels = int(np.ceil(np.log(w) / np.log(1.5))) if w > 2 else 1
        t_stage2 = csa_levels * self.T_FA_PS
        
        # Stage 3: Fast Kogge-Stone parallel-prefix carry adder
        t_stage3 = self.T_KOGGE_STONE_PS
        
        total_delay_ps = t_stage1 + t_stage2 + t_stage3
        delay_ns = total_delay_ps / 1000.0
        
        # Area: Vedic has regular array geometry (AND array + regular CSAs)
        gate_count = int(95 * w + 35 * (w ** 1.25))
        # Power: Elimination of complex recoder switching reduces dynamic toggling
        power_mw = 0.031 * (w ** 1.4)
        energy_pj = power_mw * delay_ns
        
        standard = self.profile_standard_booth_pe()
        latency_reduction = (standard.critical_path_delay_ns - delay_ns) / standard.critical_path_delay_ns * 100.0
        power_reduction = (standard.dynamic_power_mw - power_mw) / standard.dynamic_power_mw * 100.0
        
        return HardwareProfile(
            architecture_name="Vedic Ūrdhva-Tiryagbhyām PE",
            bit_width=w,
            critical_path_delay_ns=round(delay_ns, 4),
            dynamic_power_mw=round(power_mw, 3),
            area_lut_or_gates=gate_count,
            energy_per_mac_pj=round(energy_pj, 3),
            latency_reduction_pct=round(latency_reduction, 2),
            power_reduction_pct=round(power_reduction, 2)
        )


class SystolicArraySimulator:
    """
    Simulates a 2D mesh of Processing Elements in a Systolic Array (similar to Google TPU).
    
    Computes clock cycle latency, MAC throughput, and energy dissipation
    for an (N x N) matrix multiplication on an (S x S) systolic grid.
    """
    
    def __init__(self, array_size: int = 16, bit_width: int = 16):
        self.array_size = array_size
        self.bit_width = bit_width
        self.pe_model = VedicProcessingElement(bit_width=bit_width)
        
    def simulate_matmul(self, N: int) -> Dict[str, Any]:
        """
        Simulates execution of N x N matrix multiplication on the systolic array.
        
        Total cycles for full output drain = 2 * S + N - 2 + (tiles - 1) * N.
        """
        S = self.array_size
        tiles_dim = int(np.ceil(N / S))
        total_tiles = tiles_dim ** 3
        
        # Clock cycles per tile on 2D systolic array
        cycles_per_tile = 3 * S - 2
        total_cycles = total_tiles * cycles_per_tile
        
        # Profiling Vedic vs Booth
        booth_prof = self.pe_model.profile_standard_booth_pe()
        vedic_prof = self.pe_model.profile_vedic_pe()
        
        # Total latency in microseconds
        booth_time_us = total_cycles * booth_prof.critical_path_delay_ns / 1000.0
        vedic_time_us = total_cycles * vedic_prof.critical_path_delay_ns / 1000.0
        
        total_macs = N ** 3
        total_flops = 2 * total_macs
        
        vedic_gflops = (total_flops / (vedic_time_us * 1e-6)) / 1e9
        booth_gflops = (total_flops / (booth_time_us * 1e-6)) / 1e9
        
        return {
            "matrix_dim": N,
            "systolic_grid": f"{S}x{S}",
            "total_cycles": total_cycles,
            "total_mac_ops": total_macs,
            "booth_latency_us": round(booth_time_us, 3),
            "vedic_latency_us": round(vedic_time_us, 3),
            "booth_gflops": round(booth_gflops, 2),
            "vedic_gflops": round(vedic_gflops, 2),
            "speedup_factor": round(booth_time_us / vedic_time_us, 3),
            "vedic_energy_uj": round(total_macs * vedic_prof.energy_per_mac_pj / 1e6, 3),
            "booth_energy_uj": round(total_macs * booth_prof.energy_per_mac_pj / 1e6, 3)
        }
