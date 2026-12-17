#!/usr/bin/env python3
"""
Reproducible Quantization Perplexity & Nikhilam Bypass Benchmark on Meta LLaMA-3.2-1B.

Evaluates teacher-forced shifted next-token perplexity (PPL = exp(mean NLL)) and MAC-weighted
Nikhilam operand-bypass eligibility across:
  1. FP32 Baseline
  2. Un-smoothed Per-Channel/Per-Token Symmetric RTN (W4A4)
  3. Group(128) Symmetric W4A4 (Unrotated)
  4. Group(128) Symmetric W4A4 + Walsh-Hadamard H_128 Rotation (QuaRot-style)
  5. Group(128) Symmetric W4A8 (Unrotated & Hadamard-Rotated)
  6. Group(128) Symmetric W8A8 (Unrotated & Hadamard-Rotated)

Outputs exact checkpoint metadata, prompt texts, token lengths, PPL, and MAC-weighted
zero/unit/total bypass rates to stdout, benchmarks/quantization_quality_results.json,
and benchmarks/quantization_quality_results.log.
"""
import json
import math
import platform
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "benchmarks"
BENCH_DIR.mkdir(exist_ok=True)

MODEL_ID = "unsloth/Llama-3.2-1B"

# Fixed 6-prompt multi-domain evaluation corpus (concatenated with newline separator)
EVAL_PROMPTS = [
    "In low-power artificial intelligence accelerators, reducing dynamic switching energy inside 4-bit multiply-accumulate units is critical for edge deployment.",
    "Classic transformer language models exhibit tightly peaked weight and activation distributions clustered near numerical zero across self-attention and feed-forward layers.",
    "Matrix multiplication dominates deep learning compute workloads, where exploiting operand sparsity and small deviations enables substantial hardware multiplier bypassing.",
    "Careful compiler optimization and custom microarchitectural operand isolation ensure bit-exact numerical equivalence without introducing approximate quantization noise.",
    "When evaluating post-training quantization schemes, activation outliers can compress normal channels into central integer buckets unless rotated or grouped cleanly.",
    "Reproducible systems research combines formal hardware equivalence verification, real trace profiling, and standard-cell energy modeling from an open process design kit.",
]


def hadamard_128(device, dtype):
    """Normalized 128x128 Sylvester Walsh-Hadamard matrix (H @ H.T = I)."""
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    for _ in range(7):  # 2^7 = 128
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / math.sqrt(128.0)
    return h.to(dtype=dtype)


def sym_quantize_rtn(tensor: torch.Tensor, bits: int, group_size: int | None):
    """Symmetric unsigned offset quantization with base B_0 = 2^(bits-1).
    Returns (centered_int_tensor_float, scale_or_grouped_dequant_tensor, codes_int).
    """
    qmax = (1 << (bits - 1)) - 1  # 7 for INT4, 127 for INT8
    base = 1 << (bits - 1)        # 8 for INT4, 128 for INT8
    cmax = (1 << bits) - 1        # 15 for INT4, 255 for INT8

    if group_size is None:
        max_val = tensor.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = max_val / float(qmax)
        q_signed = torch.round(tensor / scale).clamp(-qmax, qmax)
        dequant = q_signed * scale
        codes = torch.clamp(q_signed + base, 0, cmax).to(torch.int32)
        return dequant, codes

    orig_shape = tensor.shape
    k_dim = orig_shape[-1]
    assert k_dim % group_size == 0, f"K={k_dim} not divisible by group_size={group_size}"
    t_grp = tensor.reshape(*orig_shape[:-1], k_dim // group_size, group_size)
    max_val = t_grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_val / float(qmax)
    q_signed = torch.round(t_grp / scale).clamp(-qmax, qmax)
    dequant = (q_signed * scale).reshape(orig_shape)
    codes = torch.clamp(q_signed + base, 0, cmax).to(torch.int32).reshape(orig_shape)
    return dequant, codes


class SimQuantLinear(nn.Module):
    def __init__(self, linear: nn.Linear, w_bits: int, a_bits: int, group_size: int | None, h_mat: torch.Tensor | None, stats: dict):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.a_bits = a_bits
        self.w_bits = w_bits
        self.group_size = group_size
        self.h_mat = h_mat
        self.stats = stats

        w_fp = linear.weight.detach().to(torch.float32)
        if h_mat is not None and (self.in_features % 128 == 0):
            w_rot = w_fp.reshape(self.out_features, self.in_features // 128, 128) @ h_mat.T
            w_fp = w_rot.reshape(self.out_features, self.in_features)
        w_deq, w_codes = sym_quantize_rtn(w_fp, w_bits, group_size)
        self.register_buffer("w_deq", w_deq)
        self.register_buffer("w_codes", w_codes)
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(torch.float32))
        else:
            self.bias = None

        w_base = 1 << (w_bits - 1)
        dw_abs = (w_codes - w_base).abs()
        # Fraction of weights per layer; MAC weighting happens inside forward over S tokens
        self.register_buffer("w_is_zero", (dw_abs == 0))
        self.register_buffer("w_is_unit", (dw_abs == 1))
        self.register_buffer("w_is_out", (dw_abs >= 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp = x.to(torch.float32)
        if self.h_mat is not None and (self.in_features % 128 == 0):
            orig = x_fp.shape
            x_fp = (x_fp.reshape(-1, self.in_features // 128, 128) @ self.h_mat.T).reshape(orig)
        x_deq, x_codes = sym_quantize_rtn(x_fp, self.a_bits, self.group_size)

        # Accumulate exact pairwise MAC bypass counts across (S, N, K)
        # x_codes: [B, S, K], w_codes: [N, K]
        x_flat = x_codes.reshape(-1, self.in_features)
        x_base = 1 << (self.a_bits - 1)
        dx_abs = (x_flat - x_base).abs()
        x_zero = (dx_abs == 0).to(torch.float64)  # [S, K]
        x_unit = (dx_abs == 1).to(torch.float64)  # [S, K]
        x_out = (dx_abs >= 2).to(torch.float64)   # [S, K]

        w_zero = self.w_is_zero.to(torch.float64)  # [N, K]
        w_unit = self.w_is_unit.to(torch.float64)
        w_out = self.w_is_out.to(torch.float64)

        s_tokens = x_flat.shape[0]
        n_out = self.out_features
        total_macs = s_tokens * n_out * self.in_features
        # Exact paired counts summed over K via matrix dot products:
        joint_out = int((x_out @ w_out.T).sum().item())
        # zero_bypass when either w=0 or x=0 -> total - both_nonzero
        x_nz = (1.0 - x_zero)
        w_nz = (1.0 - w_zero)
        both_nz = int((x_nz @ w_nz.T).sum().item())
        zero_bypass = total_macs - both_nz
        unit_bypass = total_macs - zero_bypass - joint_out

        self.stats["total_macs"] += total_macs
        self.stats["zero_bypass"] += zero_bypass
        self.stats["unit_bypass"] += unit_bypass
        self.stats["active_mult"] += joint_out

        return F.linear(x_deq, self.w_deq, self.bias)


def resolve_hf_snapshot_revision(model_id: str) -> str:
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{model_id.replace('/', '--')}"
    ref_main = cache_dir / "refs" / "main"
    if ref_main.exists():
        return ref_main.read_text().strip()
    return "local-cache"


def evaluate_config(input_ids: torch.Tensor, cfg_name: str, w_bits: int | None, a_bits: int | None, group_size: int | None, use_hadamard: bool):
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
    model.eval()
    stats = {"total_macs": 0, "zero_bypass": 0, "unit_bypass": 0, "active_mult": 0}

    if w_bits is not None and a_bits is not None:
        h_mat = hadamard_128(torch.device("cpu"), torch.float32) if use_hadamard else None
        for layer in model.model.layers:
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                orig_lin = getattr(layer.self_attn, attr)
                setattr(layer.self_attn, attr, SimQuantLinear(orig_lin, w_bits, a_bits, group_size, h_mat, stats))
            for attr in ("gate_proj", "up_proj", "down_proj"):
                orig_lin = getattr(layer.mlp, attr)
                setattr(layer.mlp, attr, SimQuantLinear(orig_lin, w_bits, a_bits, group_size, h_mat, stats))

    with torch.no_grad():
        logits = model(input_ids).logits
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        ppl = math.exp(loss.item())

    tot = stats["total_macs"]
    row = {
        "config": cfg_name,
        "w_bits": w_bits,
        "a_bits": a_bits,
        "group_size": group_size,
        "hadamard_128": use_hadamard,
        "ppl": round(ppl, 2),
        "mean_nll": round(loss.item(), 4),
        "total_macs": tot,
        "zero_bypass_pct": round(100.0 * stats["zero_bypass"] / tot, 2) if tot else None,
        "unit_bypass_pct": round(100.0 * stats["unit_bypass"] / tot, 2) if tot else None,
        "active_mult_pct": round(100.0 * stats["active_mult"] / tot, 2) if tot else None,
        "total_bypass_pct": round(100.0 * (stats["zero_bypass"] + stats["unit_bypass"]) / tot, 2) if tot else None,
    }
    del model
    return row


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    corpus_text = "\n".join(EVAL_PROMPTS)
    enc = tok(corpus_text, return_tensors="pt")
    input_ids = enc["input_ids"]
    seq_len = int(input_ids.shape[1])
    rev = resolve_hf_snapshot_revision(MODEL_ID)

    print("=" * 115)
    print(f" REPRODUCIBLE QUANTIZATION QUALITY & BYPASS BENCHMARK ({MODEL_ID}, rev={rev})")
    print(f" Corpus: {len(EVAL_PROMPTS)} concatenated multi-domain prompts | Token length: {seq_len} | Protocol: Shifted NLL PPL")
    print("=" * 115)

    configs = [
        ("FP32 Baseline", None, None, None, False),
        ("W4A4 Per-Ch/Per-Tok RTN (Unsmoothed)", 4, 4, None, False),
        ("W4A4 Group(128) Unrotated", 4, 4, 128, False),
        ("W4A4 Group(128) + Hadamard H_128", 4, 4, 128, True),
        ("W4A8 Group(128) Unrotated", 4, 8, 128, False),
        ("W4A8 Group(128) + Hadamard H_128", 4, 8, 128, True),
        ("W8A8 Group(128) Unrotated", 8, 8, 128, False),
        ("W8A8 Group(128) + Hadamard H_128", 8, 8, 128, True),
    ]

    rows = []
    for name, wb, ab, gs, had in configs:
        r = evaluate_config(input_ids, name, wb, ab, gs, had)
        rows.append(r)
        if r["total_macs"]:
            print(
                f"{name:<38} | PPL={r['ppl']:>9.2f} | Zero={r['zero_bypass_pct']:>5.2f}% | "
                f"Unit={r['unit_bypass_pct']:>5.2f}% | Active={r['active_mult_pct']:>5.2f}% | "
                f"Bypass={r['total_bypass_pct']:>5.2f}%"
            )
        else:
            print(f"{name:<38} | PPL={r['ppl']:>9.2f} | (FP32 reference)")

    payload = {
        "model_id": MODEL_ID,
        "snapshot_revision": rev,
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
        },
        "protocol": "Teacher-forced shifted next-token cross-entropy PPL = exp(mean NLL)",
        "prompts": EVAL_PROMPTS,
        "token_length": seq_len,
        "results": rows,
    }
    json_path = BENCH_DIR / "quantization_quality_results.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved structured output to {json_path}")


if __name__ == "__main__":
    main()
