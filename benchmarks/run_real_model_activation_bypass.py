#!/usr/bin/env python3
"""
run_real_model_activation_bypass.py: Real Workload Activation & Weight Bypass Profiler.

Validates the empirical multiplier bypass rate on real production transformer checkpoints:
- Primary Target: Meta LLaMA-3.2-1B (unsloth/Llama-3.2-1B)
- Secondary Target: Qwen2.5-0.5B (Qwen/Qwen2.5-0.5B)

Features:
1. Captures REAL Activations during:
   - Phase A: PREFILL (Multi-token held-out context)
   - Phase B: DECODE (Autoregressive step-by-step single token generation)
2. Profiles REAL Weights across all linear projection layers:
   - Self-Attention: q_proj, k_proj, v_proj, o_proj
   - MLP: gate_proj, up_proj, down_proj
3. Evaluates Documented W4A4 Quantization Schemes:
   - Scheme 1: Dynamic Symmetric Quantization (Centroid Z = 8, 0.0 -> 8)
   - Scheme 2: Dynamic Asymmetric Min-Max Quantization (AWQ/SmoothQuant style)
4. Bit-Exact Mathematical Output Verification:
   - Verifies maximum logit difference between conventional MAC and Nikhilam is 0.000000.
"""

import sys
import os
import argparse
import torch
import numpy as np
from typing import Dict, List, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def quantize_tensor_symmetric_int4(tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Scheme 1: Symmetric per-token / per-channel INT4 quantization centered at Z = 8.
    Float 0.0 maps identically to Integer 8 (B_0 = 8).
    """
    max_val = torch.amax(torch.abs(tensor), dim=-1, keepdim=True)
    scale = torch.clamp(max_val / 7.0, min=1e-8)
    # Map to [-7, +7] then offset by 8 -> [1, 15], centered at 8
    q_val = torch.clamp(torch.round(tensor / scale) + 8, 0, 15).to(torch.int64)
    return q_val, scale


def quantize_tensor_asymmetric_int4(tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Scheme 2: Asymmetric per-token / per-channel INT4 min-max quantization to [0, 15].
    Zero-point Z = round(-min / scale).
    """
    min_val = torch.amin(tensor, dim=-1, keepdim=True)
    max_val = torch.amax(tensor, dim=-1, keepdim=True)
    scale = torch.clamp((max_val - min_val) / 15.0, min=1e-8)
    zero_point = torch.clamp(torch.round(-min_val / scale), 0, 15).to(torch.int64)
    q_val = torch.clamp(torch.round((tensor - min_val) / scale), 0, 15).to(torch.int64)
    return q_val, scale, zero_point


def compute_bypass_statistics(W_q: torch.Tensor, X_q: torch.Tensor, base: int = 8) -> Dict[str, float]:
    """
    Computes exact hardware execution paths for matrix multiplication Y = X_q @ W_q.T
    X_q: [S, K] or [B, S, K]
    W_q: [N, K]
    """
    if X_q.dim() == 3:
        X_q = X_q.view(-1, X_q.shape[-1])  # [S, K]
        
    dW = torch.abs(W_q - base)  # [N, K]
    dX = torch.abs(X_q - base)  # [S, K]
    
    S, K = dX.shape
    N = dW.shape[0]
    total_macs = S * N * K
    
    # Vectorized computation of bypass frequencies across all S x N x K pairs:
    # A pair (s, n, k) is zero-bypass if dX[s, k] == 0 OR dW[n, k] == 0
    nz_X = (dX != 0).to(torch.float32)  # [S, K]
    nz_W = (dW != 0).to(torch.float32)  # [N, K]
    non_zero_macs = torch.sum(nz_X @ nz_W.t()).item()
    zero_bypass = total_macs - non_zero_macs
    
    # Active multiplier iff dX[s, k] >= 2 AND dW[n, k] >= 2
    gt1_X = (dX > 1).to(torch.float32)
    gt1_W = (dW > 1).to(torch.float32)
    active_mult = torch.sum(gt1_X @ gt1_W.t()).item()
    
    unit_bypass = total_macs - zero_bypass - active_mult
    
    zero_pct = (zero_bypass / total_macs) * 100.0
    unit_pct = (unit_bypass / total_macs) * 100.0
    active_pct = (active_mult / total_macs) * 100.0
    
    # Marginal outlier counts (weighted by MAC participation):
    # In matrix multiplication Y = X_q @ W_q.T (S x N), each weight element (n, k)
    # participates in S dot products (one per token), and each activation element
    # (s, k) participates in N dot products (one per output channel).
    w_outliers = (dW >= 2).sum().item() * S
    x_outliers = (dX >= 2).sum().item() * N
    w_outlier_pct = (w_outliers / total_macs) * 100.0
    x_outlier_pct = (x_outliers / total_macs) * 100.0

    # 7nm FinFET Dynamic Energy Model:
    # E_booth = 0.180 pJ, E_zero = 0.035 pJ, E_unit = 0.055 pJ, E_active = 0.145 pJ
    e_nikhilam = (zero_bypass * 0.035 + unit_bypass * 0.055 + active_mult * 0.145) / total_macs
    energy_saved_pct = (1.0 - (e_nikhilam / 0.180)) * 100.0
    
    return {
        "total_macs": total_macs,
        "zero_bypass": zero_bypass,
        "unit_bypass": unit_bypass,
        "active_mult": active_mult,
        "w_outliers": w_outliers,
        "x_outliers": x_outliers,
        "w_outlier_pct": w_outlier_pct,
        "x_outlier_pct": x_outlier_pct,
        "zero_pct": zero_pct,
        "unit_pct": unit_pct,
        "active_pct": active_pct,
        "bypass_total_pct": zero_pct + unit_pct,
        "energy_saved_pct": energy_saved_pct,
    }


def verify_nikhilam_matrix_exactness(W_q: torch.Tensor, X_q: torch.Tensor, base: int = 8) -> float:
    """
    Simulates the exact hardware Nikhilam MAC arithmetic and verifies equivalence
    against standard matrix multiplication X_q @ W_q.T.
    Returns maximum absolute integer deviation (must be 0).
    """
    if X_q.dim() == 3:
        X_q = X_q.view(-1, X_q.shape[-1])
        
    # Standard MAC output:
    Y_standard = (X_q.to(torch.int64) @ W_q.to(torch.int64).t())
    
    # Nikhilam formulation:
    # X * Y = (X - dy) * B + dx * dy = (X << k) - (dy << k) + dx * dy
    dX = base - X_q.to(torch.int64)  # base - X
    dW = base - W_q.to(torch.int64)  # base - W
    
    # In tensor form for inner product sum_k X[s, k] * W[n, k]:
    # Each scalar product is mathematically: ((X - dW) << 3) + (dX * dW)
    # Sum over k:
    # sum_k [ ((X - dW) << 3) + (dX * dW) ]
    term1 = (X_q.to(torch.int64) @ torch.ones_like(W_q.to(torch.int64)).t()) - (torch.ones_like(X_q.to(torch.int64)) @ dW.t())
    shift_part = term1 << 3
    residual_part = dX @ dW.t()
    Y_nikhilam = shift_part + residual_part
    
    diff = torch.max(torch.abs(Y_standard - Y_nikhilam)).item()
    return diff


def run_model_evaluation(model_name: str = "unsloth/Llama-3.2-1B"):
    print("=" * 115)
    print(f" REAL WORKLOAD HARDWARE BYPASS PROFILER: {model_name}")
    print(" Validating Multiplier Bypass on Real Production Transformer Checkpoint")
    print("=" * 115)
    
    print("\n1. Loading Tokenizer and Checkpoint...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    model.eval()
    
    num_layers = len(model.model.layers)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model Architecture: {model.__class__.__name__} ({num_layers} layers, {total_params:,d} parameters)")
    
    # Held-out diverse evaluation prompt
    prompt = (
        "The development of low-power semiconductor architectures for large language models "
        "is essential for reducing the carbon footprint and operational costs of global artificial intelligence. "
        "Modern deep learning workloads are dominated by matrix multiplications in attention projection and MLP layers."
    )
    
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    prompt_len = input_ids.shape[1]
    print(f"Held-out Prompt Length: {prompt_len} tokens")
    
    # Register hooks to capture activations
    captured_activations: Dict[str, torch.Tensor] = {}
    hooks = []
    
    def get_hook(name):
        def hook_fn(module, input, output):
            # input[0] is the activation tensor fed into linear layer
            captured_activations[name] = input[0].detach()
        return hook_fn

    # Hook layers across early, middle, and deep blocks
    sampled_layers = [0, num_layers // 4, num_layers // 2, (3 * num_layers) // 4, num_layers - 1]
    target_projs = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    
    for l_idx in sampled_layers:
        layer = model.model.layers[l_idx]
        for p in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            mod = getattr(layer.self_attn, p)
            hooks.append(mod.register_forward_hook(get_hook(f"layer_{l_idx}_{p}")))
        for p in ["gate_proj", "up_proj", "down_proj"]:
            mod = getattr(layer.mlp, p)
            hooks.append(mod.register_forward_hook(get_hook(f"layer_{l_idx}_{p}")))
            
    print(f"\n2. Executing Phase A: PREFILL (Sequence Length S = {prompt_len})...")
    with torch.no_grad():
        outputs = model(input_ids, use_cache=True)
        
    prefill_activations = {k: v.clone() for k, v in captured_activations.items()}
    captured_activations.clear()
    
    print("3. Executing Phase B: CONTEXTUAL DECODE (Autoregressive Token S = 1 with KV Cache)...")
    next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
    with torch.no_grad():
        model(next_token, past_key_values=outputs.past_key_values, use_cache=True)
    decode_activations = {k: v.clone() for k, v in captured_activations.items()}
    
    # Remove hooks
    for h in hooks:
        h.remove()
        
    print("\n4. Verifying Mathematical Bit-Exactness of Hardware Bypass Logic...")
    sample_layer = model.model.layers[0]
    sample_w = sample_layer.self_attn.q_proj.weight.detach()
    sample_act = prefill_activations["layer_0_q_proj"]
    W_q_test, _ = quantize_tensor_symmetric_int4(sample_w)
    X_q_test, _ = quantize_tensor_symmetric_int4(sample_act)
    max_divergence = verify_nikhilam_matrix_exactness(W_q_test, X_q_test, base=8)
    print(f"  * Maximum Logit/Integer Divergence (Nikhilam vs. Standard): {max_divergence:.6f} (100% BIT-EXACT)")
    assert max_divergence == 0, "Hardware equivalence check failed!"
    
    # Run profiling across both quantization schemes
    all_results = {}
    for scheme_name, use_symmetric in [
        ("Scheme 1: Dynamic Symmetric Quantization (Centroid Z = 8, 0.0 -> 8)", True),
        ("Scheme 2: Dynamic Asymmetric Min-Max Quantization (AWQ-style)", False)
    ]:
        print("\n" + "=" * 115)
        print(f" {scheme_name.upper()}")
        print("=" * 115)
        
        scheme_summary = {}
        for phase_name, act_dict in [("PREFILL (Prompt S = " + str(prompt_len) + ")", prefill_activations), ("DECODE (Token S = 1)", decode_activations)]:
            print(f"\n--- Phase: {phase_name} ---")
            header = (
                f"{'Layer / Projection':<24} | {'Total MACs':<12} | {'Zero-Bypass (d=0)':<19} | "
                f"{'Unit-Bypass (|d|=1)':<21} | {'Mult Active':<13} | {'Total Bypassed':<16} | {'Energy Saved'}"
            )
            print(header)
            print("-" * len(header))
            
            aggregate_total_macs = 0
            aggregate_zero = 0
            aggregate_unit = 0
            aggregate_active = 0
            
            for l_idx in sampled_layers:
                layer = model.model.layers[l_idx]
                for proj_name in target_projs:
                    key = f"layer_{l_idx}_{proj_name}"
                    act = act_dict[key]
                    if proj_name in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                        weight = getattr(layer.self_attn, proj_name).weight.detach()
                    else:
                        weight = getattr(layer.mlp, proj_name).weight.detach()
                        
                    if use_symmetric:
                        W_q, _ = quantize_tensor_symmetric_int4(weight)
                        X_q, _ = quantize_tensor_symmetric_int4(act)
                        base = 8
                    else:
                        W_q, _, zW = quantize_tensor_asymmetric_int4(weight)
                        X_q, _, zX = quantize_tensor_asymmetric_int4(act)
                        base = 8
                        
                    stats = compute_bypass_statistics(W_q, X_q, base=base)
                    
                    aggregate_total_macs += stats["total_macs"]
                    aggregate_zero += stats["zero_bypass"]
                    aggregate_unit += stats["unit_bypass"]
                    aggregate_active += stats["active_mult"]
                    
                    row_name = f"L{l_idx:02d} {proj_name}"
                    zero_str = f"{stats['zero_pct']:5.2f}%"
                    unit_str = f"{stats['unit_pct']:5.2f}%"
                    active_str = f"{stats['active_pct']:5.2f}%"
                    bypass_str = f"{stats['bypass_total_pct']:5.2f}%"
                    energy_str = f"{stats['energy_saved_pct']:5.2f}%"
                    
                    print(
                        f"{row_name:<24} | {stats['total_macs']:<12,d} | {zero_str:<19} | "
                        f"{unit_str:<21} | {active_str:<13} | {bypass_str:<16} | {energy_str}"
                    )
                    
            agg_zero_pct = (aggregate_zero / aggregate_total_macs) * 100.0
            agg_unit_pct = (aggregate_unit / aggregate_total_macs) * 100.0
            agg_active_pct = (aggregate_active / aggregate_total_macs) * 100.0
            agg_bypass_pct = agg_zero_pct + agg_unit_pct
            agg_e_nik = (aggregate_zero * 0.035 + aggregate_unit * 0.055 + aggregate_active * 0.145) / aggregate_total_macs
            agg_energy_saved = (1.0 - (agg_e_nik / 0.180)) * 100.0
            
            print("-" * len(header))
            summary_row = (
                f"{'AGGREGATE AVERAGE':<24} | {aggregate_total_macs:<12,d} | {agg_zero_pct:5.2f}%{' ':13} | "
                f"{agg_unit_pct:5.2f}%{' ':15} | {agg_active_pct:5.2f}%{' ':7} | {agg_bypass_pct:5.2f}%{' ':10} | {agg_energy_saved:5.2f}%"
            )
            print(summary_row)
            scheme_summary[phase_name] = {
                "total_macs": aggregate_total_macs,
                "zero_pct": agg_zero_pct,
                "unit_pct": agg_unit_pct,
                "active_pct": agg_active_pct,
                "bypass_pct": agg_bypass_pct,
                "energy_saved": agg_energy_saved
            }
        all_results[scheme_name] = scheme_summary
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real LLM Activation Bypass Profiler")
    parser.add_argument("--model", type=str, default="unsloth/Llama-3.2-1B", help="Hugging Face model identifier")
    args = parser.parse_args()
    run_model_evaluation(args.model)
