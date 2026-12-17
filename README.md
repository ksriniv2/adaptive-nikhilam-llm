# Adaptive Nikhilam Base-Deviation Multipliers in Quantized LLMs

Standalone codebase, SystemVerilog RTL, formal Z3/Yosys SAT equivalence proofs, ASAP7 7.5T RVT synthesis flows, gate-level energy/timing scripts, and manuscript for:

> **Adaptive Nikhilam Base-Deviation Multipliers in Quantized LLMs: High Centroid-Bypass Eligibility vs. Post-Synthesis 7nm Energy Trade-Offs**  
> Karthik Srinivasan

## Repository Structure

- `paper/` — Full manuscript ([`ADAPTIVE_NIKHILAM_QUANTIZED_LLM_PAPER.md`](paper/ADAPTIVE_NIKHILAM_QUANTIZED_LLM_PAPER.md)), compiled PDF, self-contained arXiv LaTeX source (`ADAPTIVE_NIKHILAM_QUANTIZED_LLM_PAPER.tex`), and build scripts (`build_pdf.py`, `build_tex.py`).
- `vedicplus/` — Self-contained pure-Python fixed-base ($B_0 = 2^k$) Nikhilam, Urdhva-Tiryagbhyam, Sankalana, Bhavana, and Lopana-Sthapana kernels (no external `vedicmaths` package dependency).
- `benchmarks/` — LLaMA-3.2-1B & Qwen2.5-0.5B contextual decode bypass profilers and pilot perplexity/Hadamard sensitivity benchmark (`run_quantization_quality_and_bypass.py`).
- `tests/` — Standalone unit and end-to-end equivalence test suite (`37/37` tests, including 16-layer LLaMA-3.2-1B bit-exact logit check).
- `hardware/rtl/` — Synthesizable SystemVerilog RTL for all six single-lane MAC variants (`conventional_mac_int4`, `conventional_unsigned_bypass_mac_int4`, `conventional_centered_baseline_mac_int4`, `conventional_centered_mac_int4`, `nikhilam_mac_int4`) plus 16-lane amortized tile RTL (`hardware/rtl/tiles/`).
- `hardware/formal/` — Z3 bit-vector arithmetic proofs (`verify_formal_equivalence.py`) and Yosys RTL SAT equivalence script (`equiv_check.ys`).
- `hardware/scripts/` — Yosys 0.72 + ABC synthesis & CXXRTL flow (`run_yosys_asap7_flow.py`), post-synthesis zero-wireload energy estimator (`run_gate_level_power_sim.py`), 16-lane tile experiment (`run_tile16_yosys_experiment.py`), and analytical vs. post-synthesis model scripts.
- `hardware/synth/` — Yosys synthesis logs, ASAP7 mapped Verilog netlists, SAT equivalence logs, and post-synthesis energy/timing reports.

## Quick Verification

```bash
# 1. Standalone software & LLM logit equivalence suite (37 tests)
python -m unittest discover -s tests -v

# 2. Quantization pilot perplexity + bypass benchmark
python benchmarks/run_quantization_quality_and_bypass.py

# 3. Formal equivalence & ASAP7 synthesis + post-synthesis energy estimates
#    (requires yowasp-yosys, z3-solver, and ASAP7 .lib files via hardware/scripts/setup_eda.sh)
bash hardware/scripts/setup_eda.sh
.eda-venv/bin/python hardware/formal/verify_formal_equivalence.py
.eda-venv/bin/yowasp-yosys -s hardware/formal/equiv_check.ys
.eda-venv/bin/python hardware/scripts/run_yosys_asap7_flow.py
.eda-venv/bin/python hardware/scripts/run_gate_level_power_sim.py
.eda-venv/bin/python hardware/scripts/run_tile16_yosys_experiment.py
```

## License

- **Code, RTL, formal proofs, synthesis scripts, and benchmarks:** [MIT License](LICENSE) (`Copyright (c) 2026 Karthik Srinivasan`).
- **Manuscript (`paper/`):** Licensed under CC BY 4.0 unless transferred for peer-reviewed publication.
- **Third-Party PDK Note:** ASAP7 7.5T RVT Liberty `.lib` files are excluded from this repository and fetched locally by `hardware/scripts/setup_eda.sh` under the upstream OpenROAD/ASAP7 BSD-3-Clause license.
