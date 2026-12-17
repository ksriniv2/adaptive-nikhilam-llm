#!/usr/bin/env python3
"""
test_end_to_end_logits.py: End-to-End Model Logit Equivalence Verification.

Patches/swaps the linear projection arithmetic in a real production transformer
(Meta LLaMA-3.2-1B) across all 16 layers (all attention and MLP projections):
1. Standard Quantized Forward Pass (W_q @ X_q)
2. Nikhilam Base-Deviation Quantized Forward Pass (((X - dW) << 3) + dX * dW)

Verifies:
- Final vocabulary logits across all 128,256 tokens
- Maximum absolute logit divergence: max |L_nikhilam - L_standard|
- Top-1 token prediction agreement

Scope of Software Logit Equivalence vs Hardware RTL Accumulation:
- This software verification evaluates logit equivalence for one prompt using:
  * INT64 Nikhilam accumulation (evaluating base-deviation shifts and residual products in int64)
  * FP32 reference matrix multiplication (X_q @ W_q.T in float32)
  * FP32 hardware zero-point offset correction
  matching production transformer inference and commercial Tensor Core conventions.
- In contrast, the synthesizable single-lane RTL MAC unit (nikhilam_mac_int4.sv) implements an
  evaluated unit-cell prototype with a signed 16-bit accumulator [-32,768..32,767]
  exhibiting standard two's-complement wraparound semantics.
- For unconstrained 1,024-term or 2,048-term transformer dot products, physical
  accelerators avoid 16-bit wraparound by employing either:
  1. Hierarchical block reduction tiling where each 16-bit tile starts at zero (acc_in = 0):
     - In centered mode ((W-8)*(X-8)), K_tile <= 256 terms (max 256 * 64 = 16,384 <= 32,767).
     - In raw unsigned mode (W*X), K_tile <= 145 terms (max 145 * 225 = 32,625 <= 32,767;
       note that 256 raw terms can reach 57,600, wrapping to -7,936).
  2. Widening the accumulator to 24 or 32 bits (standard in commercial Tensor Cores).
"""

import sys
import os
import unittest
import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

# Ensure project root is in sys.path (supports both root and tests/ execution)
script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.dirname(script_dir) if os.path.basename(script_dir) == "tests" else script_dir
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)


def nikhilam_matmul_layer(X_q: torch.Tensor, W_q: torch.Tensor, base: int = 8) -> torch.Tensor:
    """
    Executes matrix multiplication using Nikhilam base-deviation arithmetic:
    Y = X_q @ W_q.t()
    Formula: sum_k [ ((X - dW) << 3) + (dX * dW) ]
    """
    # X_q: [B, S, K], W_q: [N, K]
    orig_shape = X_q.shape
    if X_q.dim() == 3:
        X_q_flat = X_q.view(-1, orig_shape[-1])
    else:
        X_q_flat = X_q
        
    dX = base - X_q_flat.to(torch.int64)  # base - X
    dW = base - W_q.to(torch.int64)      # base - W
    
    # Term 1: (X - dW) << 3
    # In vectorized form for sum_k (X[s, k] - dW[n, k]) << 3:
    # sum_k X[s, k] << 3 - sum_k dW[n, k] << 3
    # (X @ 1.t() - 1 @ dW.t()) << 3
    term1 = (X_q_flat.to(torch.int64) @ torch.ones_like(W_q.to(torch.int64)).t()) - (torch.ones_like(X_q_flat.to(torch.int64)) @ dW.t())
    shift_part = term1 << 3
    
    # Term 2: dX * dW
    res_part = dX @ dW.t()
    
    Y = shift_part + res_part
    if len(orig_shape) == 3:
        Y = Y.view(orig_shape[0], orig_shape[1], W_q.shape[0])
    return Y


class QuantizedLinearNikhilam(torch.nn.Module):
    def __init__(self, original_linear: torch.nn.Linear, mode: str = "nikhilam"):
        super().__init__()
        self.mode = mode
        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features
        
        # Quantize weights to INT4 with Z = 8
        weight = original_linear.weight.detach()
        max_val = torch.amax(torch.abs(weight), dim=-1, keepdim=True)
        self.scale_w = torch.clamp(max_val / 7.0, min=1e-8)
        self.W_q = torch.clamp(torch.round(weight / self.scale_w) + 8, 0, 15).to(torch.int64)
        # Precompute weight zero-point correction cross-term: 8 * sum(W_q)^T - 64 * in_features
        self.zp_w_term = 8.0 * self.W_q.to(torch.float32).sum(dim=-1, keepdim=True).t() - (64.0 * self.in_features)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dynamic symmetric per-token activation quantization
        max_val = torch.amax(torch.abs(x), dim=-1, keepdim=True)
        scale_x = torch.clamp(max_val / 7.0, min=1e-8)
        X_q = torch.clamp(torch.round(x / scale_x) + 8, 0, 15).to(torch.int64)
        
        if self.mode == "nikhilam":
            # Execute Nikhilam base-deviation hardware arithmetic
            int_out = nikhilam_matmul_layer(X_q, self.W_q, base=8)
        else:
            # Execute standard MAC
            int_out = X_q.to(torch.float32) @ self.W_q.to(torch.float32).t()
            
        # Hardware Zero-Point Correction:
        # X_real = (X_q - 8) * scale_x, W_real = (W_q - 8) * scale_w
        # Centered dot product: (X_q - 8) @ (W_q - 8)^T = int_out - 8*sum(X_q) - 8*sum(W_q)^T + 64*K
        X_sum = 8.0 * X_q.to(torch.float32).sum(dim=-1, keepdim=True)
        int_centered = int_out.to(torch.float32) - (X_sum + self.zp_w_term)
        
        # Dequantize back to float
        out = int_centered.to(x.dtype) * (scale_x * self.scale_w.t())
        return out


def test_end_to_end_logit_equivalence(model_name: str = "unsloth/Llama-3.2-1B"):
    print("=" * 110)
    print(" END-TO-END TRANSFORMER LOGIT EQUIVALENCE TEST")
    print(f" Target Model: {model_name}")
    print(" Verifying 0.000000 Divergence between Standard Quantized Inference & Nikhilam Inference")
    print("=" * 110)
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    model.eval()
    
    prompt = "The key to low power machine learning hardware is"
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    
    print(f"\nPrompt: '{prompt}' ({input_ids.shape[1]} tokens)")
    
    # 1. Patch model to use Standard Quantized Linear layers
    projections = ["q_proj", "k_proj", "v_proj", "o_proj"]
    mlp_projs = ["gate_proj", "up_proj", "down_proj"]
    
    print("\nPatching all 16 layers with Standard INT4 Quantized Arithmetic...")
    original_modules = {}
    for l_idx, layer in enumerate(model.model.layers):
        for p in projections:
            orig = getattr(layer.self_attn, p)
            original_modules[(l_idx, p)] = orig
            setattr(layer.self_attn, p, QuantizedLinearNikhilam(orig, mode="standard"))
        for p in mlp_projs:
            orig = getattr(layer.mlp, p)
            original_modules[(l_idx, p)] = orig
            setattr(layer.mlp, p, QuantizedLinearNikhilam(orig, mode="standard"))
            
    with torch.no_grad():
        out_standard = model(input_ids)
    logits_standard = out_standard.logits.clone()
    
    # 2. Patch model to use Nikhilam Base-Deviation Quantized Linear layers
    print("Patching all 16 layers with Adaptive Nikhilam Base-Deviation Arithmetic...")
    for l_idx, layer in enumerate(model.model.layers):
        for p in projections:
            orig = original_modules[(l_idx, p)]
            setattr(layer.self_attn, p, QuantizedLinearNikhilam(orig, mode="nikhilam"))
        for p in mlp_projs:
            orig = original_modules[(l_idx, p)]
            setattr(layer.mlp, p, QuantizedLinearNikhilam(orig, mode="nikhilam"))
            
    with torch.no_grad():
        out_nikhilam = model(input_ids)
    logits_nikhilam = out_nikhilam.logits.clone()
    
    # 3. Compare Logits
    max_abs_diff = torch.max(torch.abs(logits_standard - logits_nikhilam)).item()
    mean_abs_diff = torch.mean(torch.abs(logits_standard - logits_nikhilam)).item()
    
    top1_standard = torch.argmax(logits_standard[:, -1, :], dim=-1).item()
    top1_nikhilam = torch.argmax(logits_nikhilam[:, -1, :], dim=-1).item()
    
    word_standard = tokenizer.decode([top1_standard])
    word_nikhilam = tokenizer.decode([top1_nikhilam])
    
    print("\n" + "=" * 110)
    print(" LOGIT EQUIVALENCE RESULTS")
    print("=" * 110)
    print(f" Vocabulary Size:                {logits_standard.shape[-1]:,d} tokens")
    print(f" Maximum Absolute Logit Diff:    {max_abs_diff:.8f}")
    print(f" Mean Absolute Logit Diff:       {mean_abs_diff:.8f}")
    print(f" Standard Top-1 Predicted Token: '{word_standard}' (ID: {top1_standard})")
    print(f" Nikhilam Top-1 Predicted Token: '{word_nikhilam}' (ID: {top1_nikhilam})")
    
    match = (max_abs_diff == 0.0) and (top1_standard == top1_nikhilam)
    if match:
        print("\n VERIFICATION PASSED: 100% BIT-EXACT LOGIT PRESERVATION (Zero Divergence)!")
    else:
        print(f"\n VERIFICATION FAILED: Max diff = {max_abs_diff}")
        
    return match, max_abs_diff


class TestEndToEndLogits(unittest.TestCase):
    def test_llama3_end_to_end_logits(self):
        """Verifies 100% bit-exact logit preservation across all 16 layers of LLaMA-3.2-1B."""
        success, diff = test_end_to_end_logit_equivalence()
        self.assertTrue(success, f"Logit equivalence test failed with diff {diff}")
        self.assertEqual(diff, 0.0)


if __name__ == "__main__":
    unittest.main()
