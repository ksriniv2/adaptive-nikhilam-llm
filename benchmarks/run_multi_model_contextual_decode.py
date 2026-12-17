#!/usr/bin/env python3
"""
run_multi_model_contextual_decode.py: Multi-Model, Multi-Prompt, Multi-Scheme Hardware Bypass Profiler.

Evaluates:
- Models: Meta LLaMA-3.2-1B AND Qwen2.5-0.5B
- Quantization:
    Scheme 1: Dynamic Symmetric Quantization (Centroid Z = 8)
    Scheme 2: Dynamic Asymmetric Min-Max Quantization (AWQ/SmoothQuant style)
- Workloads: Multiple diverse contextual prompts across:
    1. Prefill Phase (multi-token prompt ingestion)
    2. Contextual Decode Phase (autoregressive token generation)
"""

import sys
import os
import torch
import numpy as np
from typing import Dict, List, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer

# Ensure project root and benchmarks directory are in sys.path (supports both root and benchmarks/ execution)
script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.dirname(script_dir) if os.path.basename(script_dir) == "benchmarks" else script_dir
benchmarks_dir = script_dir if os.path.basename(script_dir) == "benchmarks" else os.path.join(script_dir, "benchmarks")

for p in [repo_root, benchmarks_dir, script_dir]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

try:
    from benchmarks.run_real_model_activation_bypass import (
        quantize_tensor_symmetric_int4,
        quantize_tensor_asymmetric_int4,
        compute_bypass_statistics
    )
except ImportError:
    from run_real_model_activation_bypass import (
        quantize_tensor_symmetric_int4,
        quantize_tensor_asymmetric_int4,
        compute_bypass_statistics
    )

PROMPTS = [
    (
        "Technical / Systems",
        "The design of energy-efficient deep learning accelerators requires rethinking fundamental arithmetic primitives. "
        "Dynamic switching power in standard CMOS circuits is dominated by multiplier partial product reduction."
    ),
    (
        "Algorithmic Reasoning",
        "Explain how fast matrix multiplication algorithms such as Strassen and Winograd achieve asymptotic sub-cubic complexity "
        "by reducing the number of scalar multiplications from eight to seven in recursive divide and conquer steps."
    ),
    (
        "Narrative / Prose",
        "The ancient observatory stood atop the misty mountain, its brass astrolabes silently tracking the seasonal movements "
        "of the stars across centuries of quiet contemplation and astronomical recording."
    ),
    (
        "Code / Implementation",
        "def binary_search(arr, target):\n    left = 0\n    right = len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n"
    )
]


def profile_model_across_prompts(model_name: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    print("\n" + "=" * 115)
    print(f" LOADING CHECKPOINT: {model_name}")
    print("=" * 115)
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    model.eval()
    
    num_layers = len(model.model.layers)
    sampled_layers = [0, num_layers // 4, num_layers // 2, (3 * num_layers) // 4, num_layers - 1]
    target_projs = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    
    results = {
        "Scheme 1 (Symmetric Z=8)": {"Prefill": [], "Decode": []},
        "Scheme 2 (Asymmetric Min-Max)": {"Prefill": [], "Decode": []}
    }
    
    for prompt_cat, prompt_text in PROMPTS:
        input_ids = tokenizer.encode(prompt_text, return_tensors="pt")
        prompt_len = input_ids.shape[1]
        
        captured_activations = {}
        hooks = []
        def get_hook(name):
            def hook_fn(mod, inp, out):
                captured_activations[name] = inp[0].detach()
            return hook_fn

        for l_idx in sampled_layers:
            layer = model.model.layers[l_idx]
            for p in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                hooks.append(getattr(layer.self_attn, p).register_forward_hook(get_hook(f"layer_{l_idx}_{p}")))
            for p in ["gate_proj", "up_proj", "down_proj"]:
                hooks.append(getattr(layer.mlp, p).register_forward_hook(get_hook(f"layer_{l_idx}_{p}")))

        # Prefill forward pass
        with torch.no_grad():
            outputs = model(input_ids, use_cache=True)
        prefill_acts = {k: v.clone() for k, v in captured_activations.items()}
        captured_activations.clear()
        
        # Contextual Decode forward pass (next token with prompt KV cache)
        next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        with torch.no_grad():
            model(next_token, past_key_values=outputs.past_key_values, use_cache=True)
        decode_acts = {k: v.clone() for k, v in captured_activations.items()}
        
        for h in hooks:
            h.remove()
            
        # Evaluate both schemes
        for scheme_name, use_symmetric in [
            ("Scheme 1 (Symmetric Z=8)", True),
            ("Scheme 2 (Asymmetric Min-Max)", False)
        ]:
            for phase_name, act_dict in [("Prefill", prefill_acts), ("Decode", decode_acts)]:
                tot_macs = 0
                tot_zero = 0
                tot_unit = 0
                tot_active = 0
                tot_w_outliers = 0
                tot_x_outliers = 0
                
                for l_idx in sampled_layers:
                    layer = model.model.layers[l_idx]
                    for proj_name in target_projs:
                        key = f"layer_{l_idx}_{proj_name}"
                        act = act_dict[key]
                        if proj_name in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                            w = getattr(layer.self_attn, proj_name).weight.detach()
                        else:
                            w = getattr(layer.mlp, proj_name).weight.detach()
                            
                        if use_symmetric:
                            W_q, _ = quantize_tensor_symmetric_int4(w)
                            X_q, _ = quantize_tensor_symmetric_int4(act)
                            base = 8
                        else:
                            W_q, _, _ = quantize_tensor_asymmetric_int4(w)
                            X_q, _, _ = quantize_tensor_asymmetric_int4(act)
                            base = 8
                            
                        st = compute_bypass_statistics(W_q, X_q, base=base)
                        tot_macs += st["total_macs"]
                        tot_zero += st["zero_bypass"]
                        tot_unit += st["unit_bypass"]
                        tot_active += st["active_mult"]
                        tot_w_outliers += st["w_outliers"]
                        tot_x_outliers += st["x_outliers"]
                        
                results[scheme_name][phase_name].append({
                    "prompt": prompt_cat,
                    "macs": tot_macs,
                    "zero": tot_zero,
                    "unit": tot_unit,
                    "active": tot_active,
                    "w_outliers": tot_w_outliers,
                    "x_outliers": tot_x_outliers,
                })
                
    return results


def run_comprehensive_evaluation():
    models = ["unsloth/Llama-3.2-1B", "Qwen/Qwen2.5-0.5B"]
    all_model_results = {}
    
    for m in models:
        all_model_results[m] = profile_model_across_prompts(m)
        
    print("\n" + "=" * 125)
    print(" COMPREHENSIVE MULTI-MODEL, MULTI-SCHEME, MULTI-PROMPT BENCHMARK SUMMARY (TABLE 3)")
    print("=" * 125)
    
    header = (
        f"{'Model Checkpoint':<20} | {'Quant Scheme':<27} | {'Phase':<8} | "
        f"{'Total MACs':<12} | {'Zero-Bypass':<12} | {'Unit-Bypass':<12} | {'Active Mult':<12} | "
        f"{'Total Bypassed':<15} | {'Modeled Dynamic Energy Saved'}"
    )
    print(header)
    print("-" * len(header))
    
    summary_table_rows = []
    
    for m_name in models:
        clean_model = "LLaMA-3.2-1B" if "Llama" in m_name else "Qwen2.5-0.5B"
        for scheme_key in ["Scheme 1 (Symmetric Z=8)", "Scheme 2 (Asymmetric Min-Max)"]:
            clean_scheme = "Symmetric (Z=8)" if "Symmetric" in scheme_key else "Asymmetric Min-Max"
            for phase_key in ["Decode", "Prefill"]:
                entries = all_model_results[m_name][scheme_key][phase_key]
                agg_macs = sum(e["macs"] for e in entries)
                agg_zero = sum(e["zero"] for e in entries)
                agg_unit = sum(e["unit"] for e in entries)
                agg_active = sum(e["active"] for e in entries)
                agg_w_out = sum(e["w_outliers"] for e in entries)
                agg_x_out = sum(e["x_outliers"] for e in entries)
                
                z_pct = (agg_zero / agg_macs) * 100.0
                u_pct = (agg_unit / agg_macs) * 100.0
                a_pct = (agg_active / agg_macs) * 100.0
                b_pct = z_pct + u_pct
                w_out_pct = (agg_w_out / agg_macs) * 100.0
                x_out_pct = (agg_x_out / agg_macs) * 100.0
                
                # ASAP7 standard cell energy model: 0.180 pJ baseline
                e_nik = (agg_zero * 0.035 + agg_unit * 0.055 + agg_active * 0.145) / agg_macs
                e_saved = (1.0 - (e_nik / 0.180)) * 100.0
                
                row_str = (
                    f"{clean_model:<20} | {clean_scheme:<27} | {phase_key:<8} | "
                    f"{agg_macs:<12,d} | {z_pct:5.2f}%{' ':6} | {u_pct:5.2f}%{' ':6} | {a_pct:5.2f}%{' ':6} | "
                    f"{b_pct:5.2f}%{' ':9} | {e_saved:5.2f}%"
                )
                print(row_str)
                summary_table_rows.append({
                    "model": clean_model,
                    "scheme": clean_scheme,
                    "phase": phase_key,
                    "macs": agg_macs,
                    "zero_pct": round(z_pct, 2),
                    "unit_pct": round(u_pct, 2),
                    "active_pct": round(a_pct, 2),
                    "bypassed_pct": round(b_pct, 2),
                    "energy_saved_pct": round(e_saved, 2),
                    "w_outlier_pct": round(w_out_pct, 2),
                    "x_outlier_pct": round(x_out_pct, 2),
                })
        print("-" * len(header))
        
    print("\n" + "=" * 125)
    print(" REPRODUCING SECTION 3.5: MARGINAL VS. JOINT OPERAND OUTLIER ANALYSIS (SYMMETRIC CONTEXTUAL DECODE)")
    print("=" * 125)
    print("MAC Participation Weighting Methodology:")
    print("  In matrix multiplication Y = X @ W.T with S tokens, N output channels, K features (Total MACs = S * N * K):")
    print("  - Each weight element W[n, k] is reused across S sequence tokens (scaled by S).")
    print("  - Each activation element X[s, k] is projected across N output channels (scaled by N).")
    print("  - Marginal Weight Outlier Rate: fraction of MAC operand pairs where |d_W| >= 2 (i.e. code not in {7, 8, 9}).")
    print("  - Marginal Activation Outlier Rate: fraction of MAC operand pairs where |d_X| >= 2 (i.e. code not in {7, 8, 9}).")
    print("  - Joint Outliers (Active Multiplier): fraction of MAC pairs where BOTH |d_W| >= 2 AND |d_X| >= 2.")
    print("  - Bypass Eligibility: 100% - Joint Outlier % (multiplier bypassed whenever EITHER operand has |d| <= 1).")
    print("-" * 125)
    sec35_header = (
        f"{'Symmetric Contextual Decode Workload':<35} | "
        f"{'Weight Outliers (|d_W|>=2)':<26} | "
        f"{'Activation Outliers (|d_X|>=2)':<30} | "
        f"{'Joint Outliers (Multiplier Active)':<34} | "
        f"{'Observed Bypass Eligibility'}"
    )
    print(sec35_header)
    print("-" * len(sec35_header))
    for row in summary_table_rows:
        if row["scheme"] == "Symmetric (Z=8)" and row["phase"] == "Decode":
            sec35_row = (
                f"{row['model']:<35} | "
                f"{row['w_outlier_pct']:5.2f}%{' ':20} | "
                f"{row['x_outlier_pct']:5.2f}%{' ':24} | "
                f"{row['active_pct']:5.2f}%{' ':28} | "
                f"{row['bypassed_pct']:5.2f}%"
            )
            print(sec35_row)
    print("-" * len(sec35_header))
        
    return summary_table_rows


if __name__ == "__main__":
    run_comprehensive_evaluation()
