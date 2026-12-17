# Adaptive Nikhilam Base-Deviation Multipliers in Quantized LLMs: High Centroid-Bypass Eligibility vs. Post-Synthesis 7nm Energy Trade-Offs

**Karthik Srinivasan**  
*Independent Researcher*  
`karthik.srinivasan02@gmail.com` · `https://github.com/ksriniv2/adaptive-nikhilam-llm`

---

### Abstract

Large Language Models (LLMs) such as LLaMA, Mistral, and Qwen require billions of matrix multiplications to generate text, consuming substantial electrical energy and generating thermal dissipation challenges in data centers and edge accelerators. To compress these models for hardware deployment, weights and activations are routinely quantized from 16-bit floating point down to 4-bit integers (`INT4`), where values are stored between $0$ and $15$, with centroid $8$ representing zero ($Z=8$).

This paper presents an empirical and microarchitectural observation: in trained transformer models, weights and activations are not uniformly distributed. Because sampled projection inputs and learned linear projection weights cluster tightly around numerical zero, in the evaluated symmetric INT4 contextual decode traces, codes $7$, $8$, and $9$ (deviations of $-1$, $0$, and $+1$ from centroid $8$) account for **$\approx 62\%$ of weight operands** ($62.48\%$ in LLaMA-3.2-1B, $61.80\%$ in Qwen2.5-0.5B) and **$91\% - 98\%$ of activation operands** ($91.05\%$ in LLaMA-3.2-1B, $98.17\%$ in Qwen2.5-0.5B), weighted by MAC participation. 

By applying the classical Vedic arithmetic principle *Nikhilam Navatashcaramam Dashatah* with fixed hardware reference base $B_0 = 8 = 2^3$ (where *"Adaptive"* refers to per-cycle dynamic path selection across zero-bypass, unit-bypass, and residual-multiplier paths):
$$X \cdot Y = ((X - d_Y) \ll 3) + (d_X \cdot d_Y)$$
multiplications involving these common operands bypass the physical hardware multiplier core entirely (with **uncentered mode** evaluating the raw product via the hardwired `<< 3` cross-shift above, and **centered mode** tying the shift term to zero to compute $d_X \cdot d_Y = (8 - X)(8 - Y)$ directly):
1. When an operand is **$8$** (deviation $d=0$), the operation evaluates either to an exact zero product in centered mode (`shift_term = 0`) or via a hardwired wire shift in raw unsigned mode, allowing the multiplier core inputs to be completely **silenced (isolated via operand isolation)**.
2. When an operand is **$7$ or $9$** (deviation $d = \pm 1$), the residual is evaluated via a single-stage wire pass-through or negation adder.
3. Crucially, a multiplication bypass occurs whenever **either** operand is in $\{7, 8, 9\}$; the physical residual multiplier array only toggles when **both** operands are simultaneous outliers ($|d_X| \ge 2$ and $|d_Y| \ge 2$). In the evaluated symmetric decode traces, activation outliers were rare ($8.95\%$ in LLaMA-3.2-1B and $1.83\%$ in Qwen2.5-0.5B), so despite moderate weight outlier rates ($37.52\%$ and $38.20\%$), very few operations paired two outliers simultaneously ($3.45\%$ and $0.57\%$). This yields an observed **$96.55\% - 99.43\%$ exact bypass eligibility** on the tested un-smoothed per-token symmetric INT4 contextual decode workloads (and **$83.19\%$** in unrotated `group_size=128` W4A4, or **$70.04\%$** when combined with QuaRot-style Walsh–Hadamard $H_{128}$ rotation to partially mitigate activation outlier collapse).

Across multi-prompt evaluations on production checkpoints (**Meta LLaMA-3.2-1B** and **Qwen2.5-0.5B**) incorporating full prefill KV-cache context during decode, fixed-base $B_0 = 8$ analysis yields empirical multiplier bypass eligibility of **$96.55\%$** (LLaMA-3.2) and **$99.43\%$** (Qwen2.5) under symmetric quantization ($Z=8$), and **$80.37\%$** / **$65.97\%$** under unconstrained asymmetric min-max quantization. In a separate executed end-to-end forward pass patching all 16 layers of LLaMA-3.2-1B under symmetric W4A4 with INT64 Nikhilam accumulation, FP32 reference matmul, and FP32 zero-point correction, the transform achieves **zero logit divergence relative to the host W4A4 quantizer** ($\max |\Delta L| = 0.00000000$) across all 128,256 vocabulary tokens on the tested prompt (noting that preserving perplexity relative to FP32 itself requires outlier mitigation such as group scaling or Hadamard rotation). The synthesizable RTL models an evaluated single-lane MAC unit-cell prototype with signed 16-bit wraparound semantics, scalable via mode-specific hierarchical reduction tiling ($K_{\text{tile}} \le 256$ terms centered; $K_{\text{tile}} \le 145$ uncentered) or 32-bit accumulators.

**Primary Post-Synthesis Hardware Finding vs. Analytical Assumptions:** When all six single-lane RTL architectures are synthesized directly with Yosys 0.72 + ABC onto the open ASAP7 7.5T RVT Liberty PDK ($27.37–39.77\ \mu\text{m}^2$, $469.2–682.0\text{ GE}$, $542.1–973.5\text{ ps}$ ABC delay against a $1\text{ ns}$ target), proven bit-exact via 4 single-lane Yosys RTL SAT proofs and 5 Z3 arithmetic proofs, and evaluated for zero-wireload post-synthesis energy estimates over $620$ test vectors, a recorded $10,000$-cycle Layer-0 trace, and a $10,000$-cycle synthetic decode stream ($0$ mismatches, $V_{DD} = 0.70\text{ V}$), **high bypass eligibility coexists with higher total MAC energy** (Table 4B). Because $42–45$ sequential flip-flops consume $44.06–54.12\text{ fJ/MAC}$ while the $4 \times 4$ combinational datapath consumes only $12.00–14.05\text{ fJ/MAC}$ (and zeroed register inputs naturally suppress downstream array switching), adding deviation subtraction, path muxing, and telemetry registers causes single-lane bypass prototypes ($61.23–75.18\text{ fJ/MAC}$) to consume $+8.89\%–26.08\%$ more total energy than minimal ungated baselines ($56.24–59.63\text{ fJ/MAC}$). Follow-on 16-lane tile synthesis without telemetry flip-flops confirms this energy and timing trade-off under synthetic LLaMA-derived operands ($28.06$ vs. $25.99\text{ fJ/MAC}$ and $2.10\text{ ns}$ vs. $1.81\text{ ns}$ ABC delay in a 16-term dot tile; $34.68$ vs. $33.93\text{ fJ/MAC}$ and $2.24\text{ ns}$ vs. $0.86\text{ ns}$ ABC delay in a 16-channel broadcast vector tile against a $1\text{ ns}$ target, Table 4C). Under high-compute analytical assumptions ($180\text{ fJ/MAC}$ un-gated reference, Table 4A), these bypass rates would model **$75.50\% - 78.70\%$** dynamic savings ($44.10$ vs. $46.00\text{ fJ/MAC}$ centered), illustrating how sensitive bypass-based claims are to baseline combinational/register energy ratios and critical-path constraints: a claim that Nikhilam reduces hardware power requires a design that beats the matched conventional baseline under post-synthesis energy estimates, timing, and workload checks. Complete standalone RTL, Yosys synthesis/netlist flows, formal SMT/SAT proofs, and execution logs are provided.

---

### 1. Introduction: Why AI Chips Burn Power on Repeated Multiplications

When a Large Language Model runs, matrix multiply-accumulate (MAC) operations dominate transformer inference compute, consuming substantial electrical energy and creating thermal dissipation challenges across data-center and edge accelerators. Billions of numbers are multiplied and accumulated on every generated token.

In computer chips, wires burn electricity and generate heat primarily when their electrical state flips between `0` and `1` (known as **dynamic switching**). A physical hardware multiplier contains dozens to hundreds of internal logic gates that toggle whenever operand bits change.

In standard AI accelerators (such as GPUs, Google TPUs, and neural processors), the hardware multiplier executes with uniform arithmetic circuitry on every operation—treating a trivial near-zero operand with the same multiplier datapath as a large outlier.

This paper studies the empirical distribution opportunity and the real-silicon synthesis trade-off of centroid operand bypass. We demonstrate **$96.55\% - 99.43\%$ multiplier bypass eligibility on the tested un-smoothed symmetric W4A4 contextual decode traces** (LLaMA-3.2-1B and Qwen2.5-0.5B) while preserving 100% bit-exact arithmetic equivalence. Crucially, however, matched Yosys + ASAP7 7nm post-synthesis energy estimates and ABC timing evaluations (Tables 4B–4C) show that **high bypass eligibility can coexist with higher total MAC energy and worse critical-path delay** because bypass detection, muxing, and sequential clock load outweigh the switching saved inside a small 4-bit combinational multiplier—contrasting directly with analytical high-compute assumptions ($180\text{ fJ/MAC}$, Table 4A) that omit full synthesis overhead.

---

### 2. A Gentle Primer: How Numbers Are Stored in 4-Bit AI Models

To understand why this method works so well, consider how modern AI models are compressed.

#### 2.1 The Bell Curve of AI Weights
Before compression, the weights of a trained transformer model are 16-bit decimal numbers. When plotted on a graph, they look like a tall, narrow bell curve centered around zero:

```
Percentage of Weights
       ▲                  *** (Tall peak right at 0.0)
       │                 *****
       │                *******
       │               *********
       │             *************
       │          *******************
       │       *************************
       └──────────────┼────────────────► Weight Value
                  -0.01  0.0  +0.01
```

Most weights are tiny numbers like $+0.0012$ or $-0.0008$. Only a tiny fraction are large numbers like $+0.25$.

#### 2.2 Compressing to 4 Bits (INT4)
A 4-bit binary slot (`0000` to `1111`) can only hold $16$ possible integer values:
$$\{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15\}$$
Notice that all 16 numbers are positive. To represent both negative and positive numbers, the industry standard technique (used in PyTorch, AWQ, and GPTQ) is to put **zero right in the middle at $8$**. This value is called the **Zero-Point ($Z=8$)**:

| Stored 4-bit Integer | Meaning in the Neural Network |
| :---: | :--- |
| **`0` to `6`** | Moderate-to-large negative numbers (outliers) |
| **`7`** | **Slightly negative weight (e.g., $-0.005$)** |
| **`8`** | **EXACT ZERO ($0.0000$) — The Zero-Point!** |
| **`9`** | **Slightly positive weight (e.g., $+0.005$)** |
| **`10` to `15`** | Moderate-to-large positive numbers (outliers) |

Because the bell curve of trained models is steep at zero, operands cluster heavily at the central buckets $\{7, 8, 9\}$ (deviations of $-1, 0, +1$ from centroid $8$):
* **Weight Operand Clustering**: When weighted by MAC participation across all sampled linear projections, codes `7`, `8`, and `9` account for **$\approx 62\%$ of all weight operands** ($62.48\%$ in LLaMA-3.2-1B and $61.80\%$ in Qwen2.5-0.5B), corresponding to moderate marginal weight outlier rates ($|d_W| \ge 2$) of $37.52\%$ and $38.20\%$.
* **Activation Operand Clustering**: Sampled projection inputs during contextual decode cluster even more tightly around numerical zero, with codes `7`, `8`, and `9` accounting for **$91\% - 98\%$ of all activation operands** ($91.05\%$ in LLaMA-3.2-1B and $98.17\%$ in Qwen2.5-0.5B), leaving activation outliers ($|d_X| \ge 2$) at only $8.95\%$ and $1.83\%$.
* **MAC Participation Weighting**: In matrix multiplication $Y = X W^T$ with token batch dimension $S$, output channels $N$, and input feature dimension $K$ (total scalar MACs = $S \cdot N \cdot K$), each weight element $W_{n, k}$ participates in $S$ scalar products (scaled by $S$), and each activation element $X_{s, k}$ participates in $N$ scalar products (scaled by $N$). Weighting operand counts by their MAC participation accurately reflects the operand distribution processed by the physical execution units across transformer layers.

---

### 3. The Nikhilam Principle: Turning Multiplication into Shifts and Small Deviations

The classical Vedic arithmetic principle *Nikhilam Navatashcaramam Dashatah* (rooted in ancient Indian mathematical traditions and codified in the 20th century by Swami Bharati Krishna Tirtha [4]) literally translates to:

> **"All from 9 and the last from 10."**

#### 3.1 Intuition from Everyday Arithmetic: Subtraction and Complements
In standard school arithmetic, subtracting a number from a round power of 10 (such as $1000 - 123$) requires tedious borrowing across cascading zeros:
```text
  0 9 9 10   (Tedious borrowing across cascading zeros)
  1 0 0  0
-   1 2  3
----------
    8 7  7
```
The *Nikhilam* rule eliminates borrowing entirely by subtracting each non-terminal digit from 9, and the final non-zero digit from 10:
* First digit: $9 - 1 = \mathbf{8}$
* Middle digit: $9 - 2 = \mathbf{7}$
* Last digit: $10 - 3 = \mathbf{7}$
* **Result: $877$** (obtained instantly left-to-right with zero borrowing).

#### 3.2 Classic Multiplication Near a Base ($98 \times 97$)
By evaluating numbers through their deviations from a convenient reference base $B_0$, multiplication of multi-digit numbers collapses into small arithmetic operations. For instance, multiplying $98 \times 97$ using base $B_0 = 100$:
1. **Find deviations from 100**:
   $$d_1 = 98 - 100 = \mathbf{-2}, \quad d_2 = 97 - 100 = \mathbf{-3}$$
2. **Cross-subtract for the high digits**:
   $$98 + (-3) = \mathbf{95} \quad (\text{or } 97 + (-2) = 95)$$
3. **Multiply deviations for the low digits**:
   $$(-2) \times (-3) = \mathbf{06}$$
4. **Combine**: $(95 \times 100) + 06 = \mathbf{9506}$.

In classical Sanskrit mathematical treatises, this concept is formalized as *Iṣṭa-guṇana* (multiplication using an assumed base deviation).

#### 3.3 Adapting Nikhilam to Binary Hardware (Base 8 for INT4)
Just as bases $10$, $100$, and $1000$ simplify decimal arithmetic, **powers of 2 simplify digital hardware**.

In an unsigned INT4 quantized model centered at zero-point $Z=8$, the reference base is set to **$B_0 = 8 = 2^3$**. In digital CMOS circuits, multiplying by $8$ is not an arithmetic operation—it is simply shifting wires left by 3 bit positions (`<< 3`), which **requires no additional shifter logic**:

$$\mathbf{X \cdot Y = ((X - d_Y) \ll 3) + (d_X \cdot d_Y)}$$

where deviations are measured from the base:
$$d_X = 8 - X, \quad d_Y = 8 - Y$$

Now observe what happens to the deviations $d$ for the most common weights in a quantized model:
* If the weight is **`8`**: deviation $d = 8 - 8 = \mathbf{0}$
* If the weight is **`7`**: deviation $d = 8 - 7 = \mathbf{+1}$
* If the weight is **`9`**: deviation $d = 8 - 9 = \mathbf{-1}$

#### Three Step-by-Step Examples:

1. **Example 1: Multiplying by 8 (Zero-Deviation — Multiplier Silenced via Operand Isolation)**  
   Consider a stored weight $X = 8$ (representing a real model weight of $0.0$, since $8 - Z = 0$) multiplied by an incoming activation $Y = 11$ (representing an activation value like $+0.3$ with scale $S=0.1$):
   * **Compute deviations from base 8**:
     $$d_X = 8 - 8 = \mathbf{0}, \quad d_Y = 8 - 11 = \mathbf{-3}$$
   * **Compute shift term**:
     $$(X - d_Y) = 8 - (-3) = 11_{10} = \mathbf{1011}_2$$
   * **Shift left 3 bits (`1011 << 3`)**:
     $$\mathbf{1011000}_2 = 64 + 16 + 8 = \mathbf{88}_{10}$$
   * **Residual term**:
     $$d_X \cdot d_Y = 0 \cdot (-3) = \mathbf{0}$$
   * **Total product**:
     $$88 + 0 = \mathbf{88}_{10} \quad (\text{Exact: } 8 \times 11 = 88)$$
   *Notice: The physical multiplier was never turned on. The answer came purely from an arithmetic 3-bit wire shift!*

2. **Example 2: Multiplying by 7 (Unit-Deviation — Multiplier Bypassed)**  
   Multiply weight $X = 7$ (representing $-0.1$) by incoming activation $Y = 11$ (representing $+0.3$):
   * **Compute deviations from base 8**:
     $$d_X = 8 - 7 = \mathbf{+1}, \quad d_Y = 8 - 11 = \mathbf{-3}$$
   * **Compute shift term**:
     $$(X - d_Y) = 7 - (-3) = 10_{10} = \mathbf{1010}_2$$
   * **Shift left 3 bits (`1010 << 3`)**:
     $$\mathbf{1010000}_2 = 64 + 16 = \mathbf{80}_{10}$$
   * **Residual term**:
     $$d_X \cdot d_Y = (+1) \cdot (-3) = \mathbf{-3}_{10} \quad (\text{Direct pass-through of } d_Y)$$
   * **Total product via simple adder**:
     $$80 + (-3) = \mathbf{77}_{10} \quad (\text{Exact: } 7 \times 11 = 77)$$
   *Notice: Multiplying by 1 requires no multiplier logic—the hardware simply routes $d_Y$ directly into a single-stage adder!*

3. **Example 3: Outlier Weight (Full Multiplier Activated)**  
   Multiply outlier weight $X = 2$ by input $Y = 13$:
   - $d_X = 8 - 2 = 6$, $d_Y = 8 - 13 = -5$
   - Both $|d| \ge 2$, so the hardware enables the multiplier for this cycle.

#### 3.4 Generalized Radix-$2^k$ Law: Future-Proofing Beyond INT4

While 4-bit integer quantization ($k=3$) represents the immediate frontier for Large Language Model deployment, the underlying mathematical theorem is **format-agnostic and precision-invariant**.

For any $N$-bit integer representation or floating-point mantissa with radix exponent $k$:
$$\mathbf{B_0 = 2^k}$$
The product is universally computed as:
$$\mathbf{X \cdot Y = ((X - d_Y) \ll k) + (d_X \cdot d_Y)}$$
where $d_X = B_0 - X$ and $d_Y = B_0 - Y$.

In digital hardware, multiplying by $B_0 = 2^k$ is always a **hardwired copper wire shift of $k$ bit positions (`<< k`) requiring no shifter logic**, completely independent of word length.

| Numerical Format | Application Domain | Bit-Width ($N$) | Radix Exponent ($k$) | Reference Base ($B_0 = 2^k$) | Hardware Shift Term | Mathematical Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **INT4** | LLM Attention / AWQ | 4-bit | $k = 3$ | $B_0 = 8$ | `<< 3` | 100% Bit-Exact |
| **INT8** | Standard Quantization | 8-bit | $k = 7$ | $B_0 = 128$ | `<< 7` | 100% Bit-Exact |
| **INT16 / Q15** | Audio, Radar, Robotics | 16-bit | $k = 15$ | $B_0 = 32,768$ | `<< 15` | 100% Bit-Exact |
| **INT32** | Scientific Computing | 32-bit | $k = 31$ | $B_0 = 2,147,483,648$ | `<< 31` | 100% Bit-Exact |
| **FP8 (E4M3)** | NVIDIA Blackwell B200 | 4-bit mantissa | $k = 3$ | $B_0 = 8$ | `<< 3` | 100% Bit-Exact |
| **FP8 (E5M2)** | Deep Learning Gradients | 3-bit mantissa | $k = 2$ | $B_0 = 4$ | `<< 2` | 100% Bit-Exact |
| **BF16** | Google TPU / LLaMA Training | 8-bit mantissa | $k = 7$ | $B_0 = 128$ | `<< 7` | 100% Bit-Exact |
| **FP16** | Standard Half Precision | 11-bit mantissa | $k = 10$ | $B_0 = 1,024$ | `<< 10` | 100% Bit-Exact |
| **FP32** | IEEE Single Precision | 24-bit mantissa | $k = 23$ | $B_0 = 8,388,608$ | `<< 23` | 100% Bit-Exact |

In floating-point multiplication (IEEE-754 / OCP FP8), signs and exponents are processed via trivial logic; the multi-bit mantissa product $M_A \times M_B$ is fixed-point integer multiplication, so the algebraic identity $X \cdot Y = ((X - d_Y) \ll k) + (d_X \cdot d_Y)$ remains 100% bit-exact across all $2^k$ formats in Table 2. **Important Bit-Width Scaling Boundary:** While the algebraic identity generalizes to any width, the *high frequency* of $\{−1, 0, +1\}$ bypass ($|d| \le 1$) is primarily a **4-bit quantization** phenomenon (`3/15` of positive/negative levels). At higher precisions such as `INT8` (`B_0 = 128`), `{127, 128, 129}` covers only `3/255` of the integer range—yielding **`10.57%` bypass eligibility** (`4.01%` zeros) unrotated and **`5.34%`** (`1.81%` zeros) under Walsh–Hadamard $H_{128}$ rotation in reproducible `Group(128) W8A8` tests on LLaMA-3.2-1B (`benchmarks/run_quantization_quality_and_bypass.py`) rather than the `>96%` W4A4 rate.

#### 3.5 Why Previous Attempts Failed and Why This Approach Works

For decades, engineers knew that the *Nikhilam* formula was fast (complementing algebraic multiplier decompositions such as Karatsuba–Ofman [5] that optimize large-word operands), but it suffered from a major catch in general computing: **it only works well when numbers are already close to the chosen base**.

* **Why Previous Attempts Failed**:  
  Past hardware designs (e.g., Kale et al. [7], Dwivedi [8]) tried to use Nikhilam for general-purpose computer math, setting the base at the very top of the number range (such as $B = 256$ for 8-bit numbers). Because everyday numbers in traditional programs are random and scattered, multiplying small numbers like $3 \times 4$ produced massive deviations ($253$ and $252$). Multiplying those huge deviations was actually harder than the original multiplication, so chip designers largely abandoned Nikhilam as impractical for general silicon.

* **Why This Approach Works for Modern AI**:  
  This work solves that long-standing problem by recognizing that **compressed AI models do not have random numbers**. 
  
  In trained Large Language Models (like LLaMA and ChatGPT), weights naturally cluster tightly in a steep peak around zero. In standard compression (quantization), this zero is deliberately placed right in the middle at a round power of two ($8$ for 4-bit, $128$ for 8-bit):
  1. **Numbers are already huddled around the base**: In the evaluated symmetric INT4 contextual decode traces, codes $\{7, 8, 9\}$ account for **$\approx 62\%$ of weight operands** and **$91\% - 98\%$ of activation operands** (weighted by MAC participation across layers). The deviations from center are thus predominantly $0$, $+1$, or $-1$, resolving the historical problem of large deviations.
  2. **The base calculation is a hardwired wire shift**: Because the center base is a pure power of two ($B_0 = 2^k$), the base multiplication $B_0 \cdot (X - d_Y)$ is implemented as a physical wire shift (`<< k`), which **requires no shifter logic** (though wire capacitance and bypass control/routing activity remain).
  3. **Paired outlier rarity during contextual decode**: Because a multiplication bypass occurs whenever *either* operand has deviation $0$ or $\pm 1$, the physical multiplier array only activates when *both* operands are simultaneous outliers ($|d_X| \ge 2$ and $|d_Y| \ge 2$). In the evaluated symmetric decode traces, activation outliers are rare ($8.95\%$ in LLaMA-3.2-1B, $1.83\%$ in Qwen2.5-0.5B), while weight outliers occur at $37.52\%$ and $38.20\%$. Because the profiler directly counts paired operands rather than assuming statistical independence, joint outliers that actually require the multiplier account for only **$3.45\%$** (LLaMA-3.2-1B) and **$0.57\%$** (Qwen2.5-0.5B) of decode operations.

The table below reports the empirical marginal outlier rates and joint paired outlier rates obtained from `benchmarks/run_multi_model_contextual_decode.py` (or `run_multi_model_contextual_decode.py` from the project root), weighted by MAC participation across all sampled linear projection layers ($M \cdot N \cdot K$, with weight participation scaled by $M$ tokens and activation participation scaled by $N$ projection channels):

| Symmetric Contextual Decode Workload | Weight Outliers ($|d_W| \ge 2$) | Activation Outliers ($|d_X| \ge 2$) | Joint Outliers (Multiplier Active) | Observed Multiplier Bypass Eligibility |
| :--- | :---: | :---: | :---: | :---: |
| **Meta LLaMA-3.2-1B** | $37.52\%$ | $8.95\%$ | **$3.45\%$** | **$96.55\%$** |
| **Qwen2.5-0.5B** | $38.20\%$ | $1.83\%$ | **$0.57\%$** | **$99.43\%$** |

Consequently, the heavy multiplier logic is eligible for operand isolation in **$96.55\% - 99.43\%$** of operations on the tested symmetric decode workloads while preserving 100% bit-exact equivalence—setting up the core hardware trade-off evaluated in Section 5.3 between analytical high-compute models and post-synthesis 7nm gate-level power.

---

### 4. Hardware Implementation: Three Execution Paths

In physical hardware, each Processing Element (PE) inspects the small deviation values and chooses one of three simple paths:

```
                            4-bit Inputs (Weight X, Activation Y)
                                             │
                   ┌─────────────────────────┴─────────────────────────┐
                   ▼                                                   ▼
            Deviation Generator                                 Deviation Generator
               (d_X = 8 - X)                                       (d_Y = 8 - Y)
                   │                                                   │
                   └─────────────────────────┬─────────────────────────┘
                                             │
                                   Bypass Decision Logic
                                             │
         ┌───────────────────────────────────┼───────────────────────────────────┐
         ▼                                   ▼                                   ▼
   ZERO-BYPASS                         UNIT-BYPASS                         RESIDUAL MULT
   (d_X = 0 or d_Y = 0)                (|d_X| = 1 or |d_Y| = 1)            (|d_X| >= 2 and |d_Y| >= 2)
   Real Decode: 70.03%                 Real Decode: 26.52%                 Real Decode: 3.45%  
   (Synthetic Model: 53.7%)            (Synthetic Model: 36.4%)            (Synthetic Model: 9.9%)
         │                                   │                                   │
         ▼                                   ▼                                   ▼
   SILENCE MULTIPLIER                  BYPASS MULTIPLIER                   TURN ON MULTIPLIER
   - Operand isolation (inputs to 0)   - Pass d_Y directly to adder        - Multiplier array active
   - Multiplier logic quiescent        - No multiplier needed              - Only for rare outliers
   - Burns minimal dynamic power       - Burns minimal power               - Full precision preserved
```
*(Note: In an initial synthetic distribution model, path frequencies were estimated at 53.7% zero-bypass, 36.4% unit-bypass, and 9.9% residual multiply. As empirically characterized across 63 billion operations in Section 5, real transformer contextual decode exhibits even stronger concentration around centroid 8: 70.03% zero-bypass and 26.52% unit-bypass on LLaMA-3.2-1B, bypassing the physical multiplier in 96.55% of operations).*

#### Simple Hardware Pseudocode (Verilog / Python Style)
Any hardware engineer or student can implement this logic in a few lines of code:

```python
def nikhilam_mac_pe(weight_x, act_y):
    # 1. Compute deviations from base 8
    dx = 8 - weight_x
    dy = 8 - act_y
    
    # 2. Base shift term (hardwired wire shift, requires no shifter logic)
    shift_term = (weight_x - dy) << 3
    
    # 3. Path selection
    if dx == 0 or dy == 0:
        # Multiplier inputs clamped to 0 via operand isolation
        product = shift_term
    elif abs(dx) == 1:
        # Multiplier bypassed: direct pass-through
        residual = dy if dx == 1 else -dy
        product = shift_term + residual
    elif abs(dy) == 1:
        residual = dx if dy == 1 else -dx
        product = shift_term + residual
    else:
        # Outlier: activate small 4x4 multiplier
        product = shift_term + (dx * dy)
        
    return product
```

---

### 5. Empirical Results on Real LLM Workloads (LLaMA-3.2 & Qwen2.5)

To rigorously validate that the theoretical base-deviation bypass holds in real-world neural network inference, the hardware architecture was evaluated on production transformer checkpoints: **Meta LLaMA-3.2-1B** (16 layers, 1.24B parameters) and **Qwen2.5-0.5B** (24 layers, 494M parameters).

#### 5.1 Documented W4A4 Quantization Schemes & Sampled Layers
Standard post-training quantization methods such as AWQ [1] and GPTQ [2] are weight-only quantization schemes (W4A16). To evaluate a true 4-bit Multiply-Accumulate (MAC) accelerator (W4A4), two explicit, documented quantization schemes were evaluated on both weights and activations:

1. **Scheme 1: Dynamic Symmetric Quantization ($Z = 8$)**:  
   Weights and activations are quantized symmetrically with centroid fixed at integer $8$:
   - *Weights ($W$)*: Quantized offline per output channel across the full input dimension to 4-bit unsigned integers $[0..15]$:
     $$S_W = \frac{\max(|W|)}{7}, \quad W_q = \text{clip}\left(\text{round}\left(\frac{W}{S_W}\right) + 8, 0, 15\right)$$
   - *Activations ($X$)*: Quantized dynamically per-token across the hidden dimension $K$:
     $$S_X = \frac{\max(|X|)}{7}, \quad X_q = \text{clip}\left(\text{round}\left(\frac{X}{S_X}\right) + 8, 0, 15\right)$$
   *Physical Mechanism*: Because transformer intermediate activations and projection inputs cluster tightly around zero ($0.0$), numerical zero maps identically to integer $8$. With hardware base $B_0 = 8$, either operand taking code $8$ triggers zero-bypass. The centered MAC selects a zero product. The raw unsigned MAC reconstructs the product with a hardwired shift.

2. **Scheme 2: Dynamic Asymmetric Min-Max Quantization (AWQ/SmoothQuant style)**:  
   Weights and activations are quantized via dynamic min-max scaling to span the full $[0..15]$ range:
   $$S = \frac{\max(T) - \min(T)}{15}, \quad Z = \text{clip}\left(\text{round}\left(\frac{-\min(T)}{S}\right), 0, 15\right), \quad T_q = \text{clip}\left(\text{round}\left(\frac{T - \min(T)}{S}\right), 0, 15\right)$$
   Under Scheme 2, the zero-point $Z$ shifts dynamically depending on activation dynamic ranges, while the profiler keeps the **hardware reference base fixed at $B_0 = 8$** (`base = 8` in `run_multi_model_contextual_decode.py`). This provides a stringent stress-test for whether fixed-$B_0 = 8$ centroid bypass persists when zero-centering is not enforced by software quantization.

**Sampled Architecture Layers**:  
To capture the full depth of the transformer hierarchy without selection bias, five representative transformer blocks were profiled across early, middle, and deep stages:
$$\text{Sampled Layers} = \left[0, \left\lfloor \frac{L}{4} \right\rfloor, \left\lfloor \frac{L}{2} \right\rfloor, \left\lfloor \frac{3L}{4} \right\rfloor, L - 1\right]$$
- For Meta LLaMA-3.2-1B ($L=16$ layers): layers $0, 4, 8, 12, 15$.
- For Qwen2.5-0.5B ($L=24$ layers): layers $0, 6, 12, 18, 23$.

Within each sampled block, all seven linear projection matrices were captured and profiled:
- **Self-Attention Projections**: Query (`q_proj`), Key (`k_proj`), Value (`v_proj`), and Output (`o_proj`).
- **MLP Projections**: Gate (`gate_proj`), Up (`up_proj`), and Down (`down_proj`).

#### 5.2 Trace-Based Real Workload Bypass Profiling across Models and Schemes
To evaluate hardware bypass eligibility across architectures, prompt contexts, and numerical formats, a trace-based profiling benchmark (`benchmarks/run_multi_model_contextual_decode.py`, or `run_multi_model_contextual_decode.py` from the project root) was executed across two production checkpoints: **Meta LLaMA-3.2-1B** (16 layers, 1.24B parameters) and **Qwen2.5-0.5B** (24 layers, 494M parameters). Diverse prompt domains were profiled:
1. *Systems Architecture* (Hardware accelerator design trade-offs)
2. *Algorithmic Reasoning* (Fast matrix multiplication complexity)
3. *Narrative Prose* (Literary and descriptive prose)
4. *Code Implementation* (Python algorithmic routines)

*Trace-Based Profiling Methodology*: The benchmark captures real intermediate activation tensors during standard FP32 forward passes (with contextual KV-cache retention across prompts), applies INT4 quantization to the captured operands, and classifies each pair-wise operation to count eligible hardware multiplier bypasses ($d=0$, $|d|=1$, and $|d| \ge 2$) across sampled projection layers. This trace-based profiling evaluates statistical bypass eligibility across diverse prompts by directly counting operand pairs; it is experimentally distinct from the separate end-to-end forward pass (`tests/test_end_to_end_logits.py`, or `test_end_to_end_logits.py` from the project root), which patches all 16 layers with INT4 arithmetic to evaluate vocabulary logit equivalence for a single prompt.

Both inference phases were evaluated with exact context retention:
* **Contextual Decode ($S = 1$ with KV Cache)**: Autoregressive token generation profiling **one next-token decode step per prompt with its KV cache** (`past_key_values`), evaluating real contextual activation dynamics.
* **Prefill ($S = \text{Prompt Length}$)**: Multi-token prompt ingestion and initial KV cache generation.

Table 3 summarizes the empirical execution frequencies across over $63$ Billion real MAC operations:

| Model Checkpoint | Quantization Scheme | Phase | Total MAC Operations | Multiplier Frozen ($d=0$) | Unit-Bypass ($\vert d\vert=1$) | Multiplier Active ($\vert d\vert \ge 2$) | **Total Multiplier Bypassed** | **Modeled Dynamic Energy Saved** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LLaMA-3.2-1B** | **Symmetric ($Z=8$)** | **Decode** | $1,216,348,160$ | **$70.03\%$** | **$26.52\%$** | **$3.45\%$** | **96.55%** | **75.50%** |
| **LLaMA-3.2-1B** | **Symmetric ($Z=8$)** | **Prefill** | $49,870,274,560$ | **$69.25\%$** | **$26.87\%$** | **$3.88\%$** | **96.12%** | **75.20%** |
| **LLaMA-3.2-1B** | **Asymmetric Min-Max** | **Decode** | $1,216,348,160$ | **$35.29\%$** | **$45.08\%$** | **$19.63\%$** | **80.37%** | **63.55%** |
| **LLaMA-3.2-1B** | **Asymmetric Min-Max** | **Prefill** | $49,870,274,560$ | **$35.64\%$** | **$43.55\%$** | **$20.81\%$** | **79.19%** | **63.00%** |
| **Qwen2.5-0.5B** | **Symmetric ($Z=8$)** | **Decode** | $298,188,800$ | **$85.92\%$** | **$13.51\%$** | **$0.57\%$** | **99.43%** | **78.70%** |
| **Qwen2.5-0.5B** | **Symmetric ($Z=8$)** | **Prefill** | $11,927,552,000$ | **$83.34\%$** | **$15.87\%$** | **$0.79\%$** | **99.21%** | **78.31%** |
| **Qwen2.5-0.5B** | **Asymmetric Min-Max** | **Decode** | $298,188,800$ | **$26.08\%$** | **$39.89\%$** | **$34.03\%$** | **65.97%** | **55.33%** |
| **Qwen2.5-0.5B** | **Asymmetric Min-Max** | **Prefill** | $11,927,552,000$ | **$26.37\%$** | **$38.50\%$** | **$35.13\%$** | **64.87%** | **54.81%** |

#### Key Takeaways:
1. **Contextual Decode Bypass Eligibility Reaches 96.55% – 99.43%**: Under Symmetric Quantization ($Z=8$), passing the prefill KV-cache into decode yields a **$96.55\%$ multiplier bypass eligibility in LLaMA-3.2-1B** and **$99.43\%$ in Qwen2.5-0.5B**. Under the analytical $180\text{ fJ/MAC}$ baseline assumptions (Table 4A), this maps to **$75.50\%$** and **$78.70\%$** modeled dynamic energy savings; whether those workload savings materialize in silicon depends on post-synthesis gate and clock overhead (evaluated directly in Table 4B).
2. **Robustness under Unconstrained Asymmetric Quantization**: Even under unconstrained Asymmetric Min-Max quantization where activations are not centered at $8$, LLaMA-3.2-1B retains **$80.37\%$ bypass eligibility** during contextual decode (**$79.19\%$** in prefill; $63.55\%$ under Table 4A's analytical assumption), confirming that high bypass eligibility persists for this checkpoint and workload under the tested asymmetric quantization scheme.
3. **Distinct Software Experiment: Scoped Bit-Exact Logit Equivalence & Pilot Quantizer-Quality Study**: Distinct from the multi-model trace profiling above, an executed end-to-end forward pass patching all 16 layers of Meta LLaMA-3.2-1B under symmetric W4A4 with INT64 Nikhilam accumulation, FP32 reference matmul, and FP32 zero-point correction (`tests/test_end_to_end_logits.py`) demonstrates zero logit divergence ($\max |\Delta L| = 0.00000000$) across all 128,256 vocabulary tokens on the evaluated prompt.  
   *Important Scope Clarification & Pilot Perplexity Experiment (`benchmarks/run_quantization_quality_and_bypass.py`)*: That test proves **exact equivalence to the standard per-channel/per-token W4A4 RTN host quantizer**, not preservation of FP32 perplexity. To evaluate how outlier mitigation affects both perplexity and bypass eligibility under one consistent baseline, `benchmarks/run_quantization_quality_and_bypass.py` (saved results in `benchmarks/quantization_quality_results.json` and `.log`) runs a **pilot experiment** evaluating `unsloth/Llama-3.2-1B` (snapshot revision `9535bd9b1d1dea6acafbdc4813b728796aeb28da`) on a concatenated `6`-prompt multi-domain corpus (`151` BPE tokens) using teacher-forced shifted next-token cross-entropy perplexity ($\text{PPL} = \exp(\text{mean NLL})$), pinned to **Python `3.12.14`**, **PyTorch `2.14.1`**, and **Transformers `5.19.0`**:

   | Pilot Configuration (LLaMA-3.2-1B, 151 Tokens) | Shifted-NLL PPL (`PyTorch 2.14.1`) | Zero-Bypass ($d=0$) | Unit-Bypass ($\vert d\vert=1$) | Active Mult ($\vert d\vert\ge 2$) | **Total Bypass Eligibility** |
   | :--- | :---: | :---: | :---: | :---: | :---: |
   | **FP32 Baseline** | **$122.12$** | — | — | — | — |
   | **W4A4 Per-Ch/Per-Tok RTN (Un-smoothed)** | $18,444.67$ | $61.11\%$ | $31.50\%$ | $7.39\%$ | **$92.61\%$** |
   | **W4A4 `Group(128)` Unrotated** | $386.97$ | $44.02\%$ | $39.17\%$ | $16.81\%$ | **$83.19\%$** |
   | **W4A4 `Group(128)` + Hadamard $H_{128}$ (QuaRot-style [13])** | $205.97$ | $29.83\%$ | $40.21\%$ | $29.96\%$ | **$70.04\%$** |
   | **W4A8 `Group(128)` Unrotated** | $189.19$ | $19.66\%$ | $32.06\%$ | $48.28\%$ | **$51.72\%$** |
   | **W4A8 `Group(128)` + Hadamard $H_{128}$** | $172.58$ | $16.89\%$ | $30.19\%$ | $52.92\%$ | **$47.08\%$** |
   | **W8A8 `Group(128)` Unrotated** | $121.58$ | $4.01\%$ | $6.56\%$ | $89.43\%$ | **$10.57\%$** |
   | **W8A8 `Group(128)` + Hadamard $H_{128}$** | $121.95$ | $1.81\%$ | $3.53\%$ | $94.66\%$ | **$5.34\%$** |

   Under un-smoothed per-token W4A4 RTN (`max(|X|)/7`), activation outliers compress normal channels into `{7, 8, 9}`, causing catastrophic perplexity collapse (`18,444.67` vs `122.12` FP32). Applying `group_size=128` (`PPL = 386.97`, unrotated bypass `83.19%`) and QuaRot-style [13] orthogonal Walsh–Hadamard ($H_{128}$) rotation (`PPL = 205.97`, **partial** quality recovery relative to FP32 `122.12`) preserves **`70.04%`** bypass eligibility (`47.08%` in Hadamard W4A8), confirming that high 4-bit centroid bypass persists even when activation outliers are distributed via Hadamard rotation, whereas lifting both weights and activations to W8A8 collapses bypass eligibility to `5.34%–10.57%`.  
   *Runtime Sensitivity & Corpus Scope*: An independent cross-environment rerun under **Python `3.9`**, **PyTorch `2.7.1`**, and **Transformers `4.55.4`** reproduced both `70.04%` Hadamard W4A4 bypass eligibility and `122.12` FP32 perplexity while returning **`188.46`** for Hadamard W4A4 perplexity (versus `205.97` in the pinned `PyTorch 2.14.1` / `Transformers 5.19.0` run), reflecting numeric sensitivity across runtime/BLAS kernel stacks on steep W4A4 token distributions. Accordingly, we scope this `151`-token multi-prompt run strictly as a pilot experiment; evaluating over a standard held-out corpus such as **WikiText-2** is necessary to establish benchmark-grade perplexity comparisons for conference review.

---

### 5.3 Hardware Evaluation: Post-Synthesis Energy Estimates vs. Analytical Assumptions

A central question for any bypass architecture is whether high **statistical bypass eligibility** translates into net **hardware energy savings** once control logic, muxes, and sequential clocking are synthesized in real standard-cell silicon. To answer this without ambiguity, we evaluate the six SystemVerilog MAC architectures first via **matched Yosys ASAP7 post-synthesis PPA and post-synthesis energy estimates** (**Table 4B**, primary hardware evidence) and follow-on **16-lane amortized tile synthesis** (**Table 4C**), and contrast those measurements directly against our initial **analytical reference model** (**Table 4A**, conditional on a high-compute $180\text{ fJ/MAC}$ baseline assumption):

* **Evaluated Six-Design Architectural Matrix ($V_{DD} = 0.70\text{ V}$, $25^\circ\text{C}$ TT ASAP7 7.5T RVT @ $1.0\text{ GHz}$)**:
  - *Uncentered / Raw Dot-Product Group ($W \cdot X$)*:
    1. **Conventional Baseline Array MAC (Ungated)**: Standard 4x4 unsigned multiplier array and 16-bit ripple-carry accumulator without bypass logic (`hardware/rtl/conventional_mac_int4.sv`).
    2. **Conventional Direct Unsigned Bypass MAC**: Direct $\{7, 8, 9\}$ code detection, hardwired wire shift (`<< 3`) with $\pm$ operand addition/subtraction, 4x4 unsigned multiplier core, and multiplexer (`hardware/rtl/conventional_unsigned_bypass_mac_int4.sv`).
    3. **Adaptive Radix-$2^k$ Nikhilam MAC (Uncentered Mode)**: Hardware base deviation unit ($B_0 = 8$), cross-term subtractor $(W - d_X)$, 5x5 signed residual multiplier core, and product reconstruction adder (`hardware/rtl/nikhilam_mac_int4.sv` with `CENTERED_MODE=0`).
  - *Centered Dot-Product Group ($(W - 8) \cdot (X - 8)$)*:
    4. **Conventional Centered Baseline MAC (Ungated)**: Offset-binary MSB sign-bit inversion ($W_c = \{\sim W[3], W[2:0]\}$), continuous 4x4 signed multiplier array, and 16-bit accumulator without bypass logic (`hardware/rtl/conventional_centered_baseline_mac_int4.sv`).
    5. **Conventional Centered MAC (with $0, \pm 1$ Bypass)**: Offset-binary MSB sign-bit inversion, 5-bit sign-extended unit bypass logic, 4x4 signed multiplier core, and product multiplexer (`hardware/rtl/conventional_centered_mac_int4.sv`).
    6. **Adaptive Radix-$2^k$ Nikhilam MAC (Centered Mode)**: Hardware base deviation unit ($B_0 = 8$), unit-residual pass-through multiplexer, and 5x5 signed residual multiplier core (`hardware/rtl/nikhilam_mac_int4.sv` with `CENTERED_MODE=1`).

#### Primary Result: Matched Yosys ASAP7 Synthesis & Post-Synthesis Energy Estimates (Table 4B)

Using Yosys 0.72 + ABC (`hardware/scripts/run_yosys_asap7_flow.py`) targeting the official OpenROAD ASAP7 7.5T RVT TT NLDM Liberty libraries (`SIMPLE`, `INVBUF`, `AO`, `OA`, `SEQ`, $V_{DD} = 0.70\text{ V}$, `1000 ps` / `1 ns` timing target [10]) and our gate-level netlist energy estimator (`hardware/scripts/run_gate_level_power_sim.py`), every synthesized Verilog netlist (`hardware/synth/*_asap7_netlist.v`) was first verified against all `620` testbench vectors and `10,000` real `trace_llama3.dat` cycles (`0` arithmetic mismatches). **Table 4B** reports synthesized cell counts, ASAP7 Liberty areas ($\mu\text{m}^2$, `NAND2xp33 = 0.05832 μm²`), ABC delay estimates against the `1 ns` target, combinational toggles, and zero-wireload **post-synthesis energy estimates** (Liberty switching + internal + clock/sequential dynamic energy) across two distinct workloads: (i) the **recorded 10,000-cycle Layer-0 `trace_llama3.dat` stream** (`Trace` $E_{\text{dyn}}$), and (ii) a **separate synthetic 10,000-cycle decode stream** sampled directly by bypass class to match Table 3's LLaMA-3.2-1B decode frequencies ($70.03\%$ zero, $26.52\%$ unit, $3.45\%$ active; `Synthetic Decode` $E_{\text{tot}}$):

**Table 4B: Primary Post-Synthesis ASAP7 7.5T RVT PPA & Zero-Wireload Post-Synthesis Energy Estimates ($V_{DD} = 0.70\text{ V}$, $1\text{ ns}$ Target)**

| Synthesized Architecture | ASAP7 Cells (Comb) | Liberty Area ($\mu\text{m}^2$) | `NAND2xp33` GE | ABC Delay Estimate | Slack (vs. 1 ns) | Recorded L0 Trace $E_{\text{dyn}}$ (`trace_llama3.dat`) | Synthetic Decode $E_{\text{tot}}$ (**Comb** + **Seq/Clk**) | Comb Toggles / Cycle | Static Leakage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Conventional Baseline Array MAC** (`W*X`) | $187$ ($145$) | $27.367$ | $469.2$ | $542.06\text{ ps}$ | $+457.94\text{ ps}$ | $54.10\text{ fJ}$ | **$59.63\text{ fJ}$** ($12.54 + 47.09$) | $41.41$ | $22.0\text{ nW}$ |
| **Conventional Direct Unsigned Bypass** (`W*X`) | $277$ ($232$) | $35.079$ | $601.5$ | $825.97\text{ ps}$ | $+174.03\text{ ps}$ | $62.83\text{ fJ}$ | **$70.98\text{ fJ}$** ($16.87 + 54.12$) | $56.23$ | $27.9\text{ nW}$ |
| **Adaptive Nikhilam MAC (Uncentered)** (`W*X`) | $327$ ($282$) | $39.774$ | $682.0$ | $904.21\text{ ps}$ | $+95.79\text{ ps}$ | $64.60\text{ fJ}$ | **$75.18\text{ fJ}$** ($22.69 + 52.49$) | $62.80$ | $33.7\text{ nW}$ |
| **Conventional Centered Baseline** (`(W-8)(X-8)`) | $203$ ($161$) | $29.437$ | $504.8$ | $717.17\text{ ps}$ | $+282.83\text{ ps}$ | $43.33\text{ fJ}$ | **$56.24\text{ fJ}$** ($12.18 + 44.06$) | $31.61$ | $24.3\text{ nW}$ |
| **Conventional Centered Bypass** (`(W-8)(X-8)`) | $265$ ($220$) | $34.919$ | $598.8$ | $973.50\text{ ps}$ | $+26.50\text{ ps}$ | $50.70\text{ fJ}$ | **$61.23\text{ fJ}$** ($12.00 + 49.24$) | $34.10$ | $28.7\text{ nW}$ |
| **Adaptive Nikhilam MAC (Centered)** (`(W-8)(X-8)`) | $291$ ($246$) | $37.048$ | $635.3$ | $880.53\text{ ps}$ | $+119.47\text{ ps}$ | $50.83\text{ fJ}$ | **$62.77\text{ fJ}$** ($14.05 + 48.72$) | $38.04$ | $30.5\text{ nW}$ |

*Key Post-Synthesis Findings (High Bypass Eligibility Coexists with Higher Total MAC Energy)*:
1. **Bypass Circuitry Increases Total Post-Synthesis Energy (`+8.89%` to `+26.08%`)**: Contrary to high-level bypass expectations, all four bypass-capable prototypes in Table 4B consume **more** total dynamic energy per MAC than their minimal ungated baselines (`61.23` and `62.77 fJ/MAC` vs. `56.24 fJ/MAC` centered; `70.98` and `75.18 fJ/MAC` vs. `59.63 fJ/MAC` uncentered), and Nikhilam Centered consumes `2.51%` more energy (`+6.10%` area, though `93 ps` faster at `-D 1000`) than Conventional Centered Bypass.
2. **Why Combinational Savings Vanish at INT4 (`12.18 fJ` Comb vs. `44.06 fJ` Seq/Clk)**: In 7nm FinFET ($V_{DD} = 0.70\text{ V}$), the ungated 4×4 signed multiplier + 16-bit adder (`conventional_centered_baseline_mac_int4`) burns only **$12.18\text{ fJ/MAC}$** combinational energy (because zeroed register inputs naturally quench downstream partial products to `23.0` comb toggles on zero-bypass cycles), while `42` `DFFASRHQNx1` flip-flops consume **$44.06\text{ fJ/MAC}$** (`78%` of total energy). Adding deviation subtractors (`8 - w`), path classifiers, muxes, and `3` diagnostic flag flip-flops adds `+62` to `+137` combinational gates and raises sequential+clock load by $\approx 4.7–5.2\text{ fJ/MAC}$, swamping the combinational multiplier.

#### Follow-On 16-Lane Tile Synthesis Check (Table 4C)

To test whether removing all diagnostic flag flip-flops and amortizing one shared 16-bit accumulator (or activation centroid detector) across `16` parallel INT4 lanes rescues energy efficiency, we synthesized two 16-lane tile pairs with Yosys 0.72 + ABC (`hardware/scripts/run_tile16_yosys_experiment.py`), proved `acc_out` and `valid_out` equivalence via Yosys SAT (`126,738` and `184,316` SAT variables), and computed **post-synthesis energy estimates** across a **`2,000`-cycle synthetic operand stream** drawn independently from LLaMA-3.2-1B marginal decode probabilities (`0` mismatches):

**Table 4C: 16-Lane Amortized Tile Post-Synthesis Evaluation (No Telemetry DFFs, `2,000`-Cycle Synthetic Stream from LLaMA-3.2-1B Marginals)**

| 16-Lane Synthesized Tile (`K = 16`) | Cells (Comb) | Liberty Area ($\mu\text{m}^2$) | ABC Delay Estimate (vs. 1 ns) | Total Est. $E$ / MAC | **Comb** + **Seq/Clk** (/MAC) | Comb Toggles / Cyc | Delta vs. Tile Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`tile16_dot_baseline`** (1 shared acc) | $1,720$ ($1,558$) | $208.363$ | **$1.81\text{ ns}$** ($1,810.92\text{ ps}$) | **$25.99\text{ fJ}$** | $12.69 + 13.30\text{ fJ}$ | $510.8$ | Baseline ($0.00\%$) |
| **`tile16_dot_nikhilam`** (zero/unit bypass) | $2,457$ ($2,295$) | $264.685$ | **$2.10\text{ ns}$** ($2,097.07\text{ ps}$) | $28.06\text{ fJ}$ | $13.02 + 15.04\text{ fJ}$ | $536.6$ | **$+7.96\%$ energy, $+16.0\%$ delay, $+27.0\%$ area** |
| **`vec16_bcast_baseline`** (shared `x_in`) | $2,846$ ($2,520$) | $339.145$ | **$0.86\text{ ns}$** ($855.52\text{ ps}$) | **$33.93\text{ fJ}$** | $11.48 + 22.45\text{ fJ}$ | $444.2$ | Baseline ($0.00\%$) |
| **`vec16_bcast_nikhilam`** (shared `x_in` hold) | $3,462$ ($3,136$) | $383.017$ | **$2.24\text{ ns}$** ($2,238.44\text{ ps}$) | $34.68\text{ fJ}$ | $12.70 + 21.98\text{ fJ}$ | $484.2$ | **$+2.21\%$ energy, $+161.6\%$ delay, $+12.9\%$ area** |

Two hardware bottlenecks persist even after 16× amortization. First, cutting sequential/clock load down to `13.30 fJ/MAC` still leaves combinational bypass energy in `tile16_dot_nikhilam` (`13.02 fJ/MAC`) `+2.6%` higher than `tile16_dot_baseline` (`12.69 fJ/MAC`): at 4-bit width, bypass detection + muxing roughly equals the gate count of a bare 4×4 multiplier while the physical 4×4 multiplier must still remain in hardware for the `3.45%` outliers. Second, **critical-path timing degrades sharply**: under ABC delay estimates against the `1 ns` (`1,000 ps`) synthesis target, the broadcast baseline maps cleanly to **`0.86 ns`** (`855.52 ps`, meeting `1 ns`), whereas adding shared activation zero/unit detection and lane gating pushes `vec16_bcast_nikhilam` to **`2.24 ns`** (`2,238.44 ps`, $2.6\times$ slower and violating the `1 ns` target); similarly, the 16-term dot-product baseline and Nikhilam tiles map to **`1.81 ns`** and **`2.10 ns`** (`+16.0%` delay penalty), both exceeding the `1 ns` target. Physical wire parasitics (`SPEF`), integrated clock-gating macros (`ICG`), and OpenROAD place-and-route remain outside zero-wireload Table 4B/4C scope.

#### Analytical Reference Assumptions (Table 4A)

To preserve traceability to Horowitz-style architectural energy scaling [9] and explain why high-compute assumptions diverge from Tables 4B–4C, **Table 4A** retains our initial analytical reference model, which assumed an un-gated 4-bit MAC baseline of **$0.1800\text{ pJ}$ ($180\text{ fJ/MAC}$)** ($145\text{ fJ}$ multiplier core + $35\text{ fJ}$ accumulation/clocking) and fixed per-path costs ($E_{\text{zero}} = 35.0\text{ fJ}$, $E_{\text{unit}} = 55.0\text{ fJ}$, $E_{\text{full}} = 145.0\text{ fJ}$):

**Table 4A: Analytical Reference Model (Assumed $180\text{ fJ/MAC}$ Ungated Baseline — Outcome Conditional on Analytical Assumptions)**

| Hardware Architecture | Arithmetic Mode / Output | Cell Area (Analytical, $\mu\text{m}^2$) | Mapped NAND2 GE | Critical Delay ($T_{\text{crit}}$) | Timing Slack (@ 1 GHz) | Trace Dynamic Energy | Reconciled Decode Dynamic Energy | Modeled Decode Energy Savings |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Conventional Baseline Array MAC** | Uncentered ($W \cdot X$) | $4.518\ \mu\text{m}^2$ | $387.4\text{ GE}$ | $221.0\text{ ps}$ | $+779.0\text{ ps}$ | $180.00\text{ fJ/MAC}$ | $180.00\text{ fJ/MAC}$ | Baseline ($0.00\%$) |
| **Conventional Direct Unsigned Bypass MAC** | Uncentered ($W \cdot X$) | $5.984\ \mu\text{m}^2$ | $513.0\text{ GE}$ | $222.0\text{ ps}$ | $+778.0\text{ ps}$ | $37.33\text{ fJ/MAC}$ | $45.45\text{ fJ/MAC}$ | $+74.75\%$ |
| **Adaptive Nikhilam MAC (Uncentered Mode)** | Uncentered ($W \cdot X$) | $6.586\ \mu\text{m}^2$ | $564.7\text{ GE}$ | $252.9\text{ ps}$ | $+747.1\text{ ps}$ | $36.88\text{ fJ/MAC}$ | $45.52\text{ fJ/MAC}$ | $+74.71\%$ |
| **Baseline Conventional Centered MAC (Ungated)** | Centered ($(W-8)(X-8)$) | $4.533\ \mu\text{m}^2$ | $388.7\text{ GE}$ | $225.1\text{ ps}$ | $+774.9\text{ ps}$ | $180.00\text{ fJ/MAC}$ | $180.00\text{ fJ/MAC}$ | Baseline ($0.00\%$) |
| **Conventional Centered MAC (with Bypass)** | Centered ($(W-8)(X-8)$) | $5.408\ \mu\text{m}^2$ | $463.7\text{ GE}$ | $228.4\text{ ps}$ | $+771.6\text{ ps}$ | $37.83\text{ fJ/MAC}$ | $46.00\text{ fJ/MAC}$ | $+74.44\%$ |
| **Adaptive Nikhilam MAC (Centered Mode)** | Centered ($(W-8)(X-8)$) | $5.801\ \mu\text{m}^2$ | $497.4\text{ GE}$ | $230.5\text{ ps}$ | $+769.5\text{ ps}$ | $35.84\text{ fJ/MAC}$ | $44.10\text{ fJ/MAC}$ | $\mathbf{+75.50\%}$ |

*Key Analytical Hardware Findings & Direct Baseline Head-to-Head Comparison*:
1. **Direct Result Against Strongest Bypassed Baselines**:
   - *Centered Mode*: On LLaMA-3.2 decode, Centered Nikhilam ($44.10\text{ fJ/MAC}$) consumes **$4.13\%$ less modeled dynamic energy per MAC** ($1.90\text{ fJ/MAC}$ reduction) than the Conventional Centered Bypass MAC ($46.00\text{ fJ/MAC}$), while incurring a $+7.26\%$ cell area overhead ($5.801$ vs $5.408\ \mu\text{m}^2$) and comparable timing ($230.5$ vs $228.4\text{ ps}$). Because routing and control energy are not separately characterized, this $1.90\text{ fJ/MAC}$ edge remains an analytical estimate. Relative to their shared Ungated Centered Baseline ($180.00\text{ fJ/MAC}$), both achieve $\approx 74.4\% - 75.5\%$ dynamic energy savings conditional on that assumed reference baseline.
   - *Uncentered Mode*: On LLaMA-3.2 decode, Uncentered Nikhilam ($45.52\text{ fJ/MAC}$) consumes **$0.15\%$ more modeled energy per MAC** than the Conventional Direct Unsigned Bypass MAC ($45.45\text{ fJ/MAC}$) and requires **$10.07\%$ more estimated area** ($6.586$ vs $5.984\ \mu\text{m}^2$) due to the cross-term subtractor $(W - d_X)$ and 10-bit reconstruction adder. Relative to their shared Ungated Unsigned Baseline ($180.00\text{ fJ/MAC}$), both achieve identical $\approx 74.7\%$ dynamic energy savings conditional on that baseline.
2. **Provenance of Decode Dynamic Energy Figures**: Table 4A's decode energy column is analytically derived by evaluating standard-cell path costs ($E_{\text{zero}}, E_{\text{unit}}, E_{\text{active}}$) parameterized by ASAP7 7nm FinFET standard cell tables against the empirical path frequencies measured across 1.2 billion contextual decode operations in Table 3 ($70.03\%$ zero-bypass, $26.52\%$ unit-bypass, $3.45\%$ active multiplier). It is not derived from gate-level toggle simulation (which is reported separately in Table 4B).
3. **Decisive Dynamic Energy Reduction vs. Un-Gated Baselines**: Across both arithmetic modes, the decisive hardware advantage of all four bypass architectures is against their respective un-gated baseline MACs ($180.00\text{ fJ/MAC}$), cutting dynamic energy by **$\approx 74.4\% - 75.5\%$** in decode and $\approx 79.0\% - 80.1\%$ on real inference traces. Both un-gated baselines assume the reference energy cost of $180.00\text{ fJ/MAC}$ for an un-gated 4-bit array MAC in 7nm CMOS undergoing continuous switching, so all dynamic energy savings are evaluated conditional on this shared reference baseline.
4. **Analytical Timing Budget**: Based on logical effort delays of standard ASAP7 cells, all designs exhibit analytical critical path delays of $\approx 221 - 253\text{ ps}$, well within the nominal 1,000 ps budget at 1.0 GHz (all maintaining $> +747\text{ ps}$ positive timing slack).

* **Sensitivity & Path-Cost Decomposition of the 4.13% Centered Advantage**:  
  On the LLaMA-3.2 contextual decode workload ($70.03\%$ zero-bypass, $26.52\%$ unit-bypass, $3.45\%$ active multiplier), Centered Nikhilam models $44.10\text{ fJ/MAC}$ versus $46.00\text{ fJ/MAC}$ for Conventional Centered Bypass, establishing an analytical gap of $1.9019\text{ fJ/MAC}$ ($4.13\%$). The table below decomposes this advantage across the three hardware execution paths and evaluates its sensitivity to zero-bypass path cost assumptions:

  | Execution Path | Frequency (LLaMA-3.2 Decode) | Conventional Centered Cost | Centered Nikhilam Cost | Path Cost Delta ($\Delta$) | Weighted Contribution to Gap | Fraction of 1.90 fJ Advantage |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
  | **Zero-Bypass Path ($d=0$)** | $70.03\%$ | $37.0\text{ fJ}$ | $35.0\text{ fJ}$ | $2.0\text{ fJ}$ | $1.4006\text{ fJ/MAC}$ | **$73.64\%$** |
  | **Unit-Bypass Path ($\vert d\vert=1$)** | $26.52\%$ | $56.5\text{ fJ}$ | $55.0\text{ fJ}$ | $1.5\text{ fJ}$ | $0.3978\text{ fJ/MAC}$ | **$20.92\%$** |
  | **Active Multiplier Path ($\vert d\vert\ge 2$)** | $3.45\%$ | $148.0\text{ fJ}$ | $145.0\text{ fJ}$ | $3.0\text{ fJ}$ | $0.1035\text{ fJ/MAC}$ | **$5.44\%$** |
  | **Total / Reconciled Decode Energy** | $100.00\%$ | **$46.00\text{ fJ/MAC}$** | **$44.10\text{ fJ/MAC}$** | — | **$1.9019\text{ fJ/MAC}$** | **$100.00\%$** |

  *Sensitivity Analysis (Zero-Bypass Cost Equalization)*:  
  As shown in the decomposition, approximately **$74\%$ ($73.64\%$, or $1.40\text{ fJ/MAC}$)** of the modeled $1.90\text{ fJ/MAC}$ advantage is driven by assigning $35.0\text{ fJ}$ to Nikhilam's zero-bypass path versus $37.0\text{ fJ}$ to conventional centered bypass as a modeling assumption. Both centered RTL implementations select a constant zero for the product on this path.  
  - If both architectures assume an equal zero-bypass path cost of $35.0\text{ fJ/MAC}$, Conventional Centered Bypass decode energy drops to $44.60\text{ fJ/MAC}$, contracting Centered Nikhilam's modeled advantage from **$1.90\text{ fJ/MAC}$ ($4.13\%$)** down to **$0.50\text{ fJ/MAC}$ ($1.12\%$)**.  
  - If both zero-bypass paths are evaluated at $37.0\text{ fJ/MAC}$, Centered Nikhilam decode energy increases to $45.50\text{ fJ/MAC}$, retaining the identical **$0.50\text{ fJ/MAC}$ ($1.09\%$)** residual margin driven by unit-bypass ($0.40\text{ fJ/MAC}$) and active multiplier ($0.10\text{ fJ/MAC}$) path differentials.  
  This demonstrates that the headline $4.13\%$ dynamic energy advantage over conventional centered bypass is sensitive to the assumed path-cost differential on the dominant zero-bypass path. Both the path decomposition and sensitivity analysis can be verified directly by running `python3 hardware/scripts/compare_centered_mac.py` from the project root.

* **Weighted Average Dynamic Energy Calculation (Contextual Decode)**:
  - *LLaMA-3.2-1B Decode, Symmetric ($Z=8$)*:
    $$E_{\text{Nikhilam}} = (0.7003 \times 0.0350\text{ pJ}) + (0.2652 \times 0.0550\text{ pJ}) + (0.0345 \times 0.1450\text{ pJ}) = \mathbf{0.04410\text{ pJ}} \ (44.10\text{ fJ})$$
    $$\text{Modeled Dynamic Energy Saved} = \left(1 - \frac{0.04410\text{ pJ}}{0.18000\text{ pJ}}\right) \times 100\% = \mathbf{75.50\%}$$
  - *LLaMA-3.2-1B Decode, Asymmetric Min-Max*:
    $$E_{\text{Nikhilam}} = (0.3529 \times 0.0350\text{ pJ}) + (0.4508 \times 0.0550\text{ pJ}) + (0.1963 \times 0.1450\text{ pJ}) = \mathbf{0.06561\text{ pJ}} \ (65.61\text{ fJ})$$
    $$\text{Modeled Dynamic Energy Saved} = \left(1 - \frac{0.06561\text{ pJ}}{0.18000\text{ pJ}}\right) \times 100\% = \mathbf{63.55\%}$$

* **Analytical Modeling Scope & Contrast with Post-Synthesis Reality**:  
  All dynamic energy savings ($75.50\%–78.70\%$ symmetric, $55.33\%–63.55\%$ asymmetric), cell areas, and propagation delays in Table 4A are **analytical estimates** resulting directly from the high-compute $180\text{ fJ/MAC}$ multiplier baseline and assumed fixed path costs ($35.0$ / $55.0$ / $145.0\text{ fJ/MAC}$) [9], [10]. As established in **Table 4B** and **Table 4C**, full Yosys ASAP7 synthesis reverses the net total-energy conclusion at single-lane and 16-lane INT4 granularity because real 7nm 4×4 combinational multipliers consume an order of magnitude less energy ($\approx 12\text{ fJ/MAC}$) than assumed in Table 4A.

---

### 5.4 Hardware Implementation, RTL Equivalence & Formal Verification Evidence

To establish rigorous mathematical and gate-level output equivalence across software and hardware domains, the architecture was implemented and verified across complementary engineering layers:

1. **Synthesizable SystemVerilog RTL Implementation**:  
   All six architectures are codified in synthesizable SystemVerilog:
   - `hardware/rtl/nikhilam_mac_int4.sv`: Adaptive Radix-$2^k$ Base-Deviation MAC unit with integrated operand isolation (combinational multiplier inputs clamped to zero on bypass), 16-bit signed accumulator with wraparound semantics, and parameterized `CENTERED_MODE` (`0` uncentered, `1` centered).
   - `hardware/rtl/conventional_mac_int4.sv`: Baseline conventional ungated 4x4 unsigned array multiplier MAC.
   - `hardware/rtl/conventional_centered_baseline_mac_int4.sv`: Baseline conventional ungated 4x4 signed centered MAC (`w_c = {~w_r[3], w_r[2:0]}`).
   - `hardware/rtl/conventional_centered_mac_int4.sv`: Conventional centered MAC with 4-bit MSB inversion and 5-bit sign-extended `{0, ±1}` bypass logic.
   - `hardware/rtl/conventional_unsigned_bypass_mac_int4.sv`: Conventional direct unsigned MAC with `{7, 8, 9}` wire shift and adder/subtractor bypass.

2. **Behavioral & Yosys CXXRTL Compiled Hardware Simulation (`run_tb_nikhilam.py`, `run_yosys_asap7_flow.py`, `run_gate_level_power_sim.py`)**:  
   - **SystemVerilog Testbench (`hardware/tb/tb_nikhilam_mac_int4.sv`)**: Authored with falling-edge stimulus (`@(negedge clk)`) and mandatory assertions across `620` transactions. **Vendor HDL simulators (`VCS`/`Verilator`/`Icarus`) were not executed locally** due to the absence of those binaries in this environment.
   - **Cycle-Accurate Python Behavioral Simulation (`hardware/sim/run_tb_nikhilam.py`, `hardware/sim/tb_nikhilam_mac_int4.log`)**: Models register transfers and path flags across all **620 evaluated operations** (256 exhaustive grid pairs + 100 chained accumulations + 8 corner cases + 256 direct bypass pairs) with **0 mismatches**.
   - **Executed Yosys CXXRTL Compiled RTL & Gate-Level Netlist Simulation (`hardware/synth/cxxrtl_sim.log`, `hardware/synth/tb_nikhilam_cxxrtl.vcd`, `hardware/synth/gate_level_power_sim.log`)**: Yosys 0.72 `write_cxxrtl` compiled all six SystemVerilog RTL designs directly to native C++ (`clang++`) and verified **620/620 testbench transactions** and **10,000/10,000 `trace_llama3.dat` cycles** with **0 arithmetic mismatches**. Independently, our gate-level simulator executed all six Yosys-synthesized ASAP7 Verilog netlists (`hardware/synth/*_asap7_netlist.v`) over the same **620 + 10,000 cycles** with **0 mismatches**.

3. **Arithmetic Z3 SMT & Yosys RTL SAT Formal Equivalence (`verify_formal_equivalence.py`, `equiv_check.ys`, `yosys_rtl_equiv.log`)**:  
   - **Z3 Bit-Vector Arithmetic Proofs (`hardware/formal/verify_formal_equivalence.py`, `equiv_check.log`)**: Executed under `z3-solver 5.5.0.0`, proving **5/5 theorems (`UNSAT`, 0 counterexamples)** over the Python/Z3 bit-vector arithmetic specifications (full 16-bit MAC equivalence across all $256 \times 65,536$ states, centered 5-bit sign extension, unit-bypass residual invariance, zero-bypass exactness, and uncentered direct bypass equivalence).
   - **Yosys RTL SAT Proofs (`hardware/formal/equiv_check.ys`, `hardware/synth/yosys_rtl_equiv.log`)**: Executed directly on the SystemVerilog RTL modules via Yosys 0.72 `miter -equiv` + `sat -seq 5 -verify` across post-reset pipeline cycles (`12,963–15,743` SAT variables), proving `acc_out` and `valid_out` bit-equivalence (`UNSAT / SUCCESS`) for all four bypass-vs-baseline pairs (Uncentered Nikhilam, Uncentered Direct Bypass, Centered Bypass, and Centered Nikhilam).

4. **End-to-End Scoped Transformer Logit Verification & Hardware Accumulator Scoping (`tests/test_end_to_end_logits.py`)**:  
   In an executed end-to-end forward pass patching all 16 layers (all attention and MLP projections) of Meta LLaMA-3.2-1B under symmetric W4A4 quantization with INT64 Nikhilam accumulation, FP32 reference matmul, and FP32 zero-point correction (`tests/test_end_to_end_logits.py`, or `test_end_to_end_logits.py` from the project root), the maximum absolute logit divergence across the entire $128,256$-token vocabulary was **$0.00000000$**, with zero top-1 token divergence on the evaluated prompt.  
   *Scoping Software Equivalence vs. RTL Prototype Accumulator Limits*: The software logit test evaluates end-to-end mathematical equivalence of the base-deviation transformation for one prompt using high-precision INT64 Nikhilam accumulation, FP32 reference matrix multiplication, and FP32 hardware zero-point correction, matching production transformer inference conventions and commercial Tensor Core architectures. In contrast, the synthesizable single-lane RTL MAC (`hardware/rtl/nikhilam_mac_int4.sv`) is implemented as an evaluated unit-cell prototype with a signed 16-bit accumulator ($[-32,768, +32,767]$) exhibiting standard two's-complement wraparound semantics. For unconstrained 1,024-term or 2,048-term transformer dot products, centered INT4 products (which reach $(-8) \times (-8) = +64$ per term) can sum to $50,176$ or more under high-magnitude inputs, exceeding 16-bit capacity. Therefore, physical hardware inference deployment requires either: (a) mode-specific hierarchical block reduction tiling where each 16-bit sub-accumulation tile starts at zero (`acc_in = 0`): for centered arithmetic ($(W-8)(X-8)$), $K_{\text{tile}} \le 256$ terms fits within signed 16 bits ($256 \times 64 = 16,384 \le 32,767$); for raw unsigned arithmetic ($W \cdot X$), where 256 raw products reach $256 \times 225 = 57,600$ (wrapping to $-7,936$), raw unsigned tiles must be capped at $K_{\text{tile}} \le 145$ terms ($145 \times 225 = 32,625 \le 32,767$) prior to reduction; or (b) widening the accumulator register to 24 or 32 bits (standard in commercial Tensor Cores).

5. **Executed Yosys Logic Synthesis, Post-Synthesis Energy Estimates & Future P&R (`synth_asap7.tcl`, `run_yosys_asap7_flow.py`, `run_gate_level_power_sim.py`, `run_tile16_yosys_experiment.py`)**:  
   Yosys 0.72 + ABC standard-cell synthesis targeting the ASAP7 7.5T RVT Liberty PDK (`hardware/synth/*_yosys_synth.log`, `hardware/synth/*_asap7_netlist.v`, `hardware/synth/tiles/tile16_experiment.log`) and zero-wireload post-synthesis energy estimates (`hardware/synth/gate_level_power_sim.log`) were executed locally to produce Table 4B and Table 4C. In addition, the analytical high-compute comparison (`hardware/scripts/compare_centered_mac.py`) reproduces Table 4A's 10,000-pair Layer-0 `q_proj` trace energy (`35.84 fJ/MAC`, *Trace Dynamic Energy* column) and the reconciled LLaMA-3.2-1B decode energy (`44.10 fJ/MAC`, *Reconciled Decode* column weighted by Table 3's 1.2B-MAC path frequencies). OpenROAD physical place-and-route and parasitic wire-extraction (`SPEF`) remain provided for future physical tape-out validation.

---

### 5.5 Comparison with Alternative Energy-Reduction Paradigms

Prior literature has explored various hardware techniques to reduce arithmetic power in deep neural network accelerators. The adaptive Nikhilam formulation relates to these paradigms as follows:

1. **Approximate and Truncated Multipliers (Lossy)** [12]:  
   Approximate computing intentionally truncates or approximates lower-order partial products to reduce dynamic switching activity, trading numerical exactness for energy savings and typically introducing systematic numeric errors that require retraining or calibration [12]. In contrast, adaptive Nikhilam targets **$100\%$ bit-exact arithmetic equivalence relative to the host quantized W4A4 baseline** (modeling up to $75.50\%$ symmetric / $63.55\%$ asymmetric dynamic savings only under Table 4A's high-compute analytical assumptions, whereas Tables 4B–4C demonstrate that isolated 4-bit scalar bypass incurs net post-synthesis energy overhead in 7nm CMOS) and pairs orthogonally with SmoothQuant [3] or QuaRot-style Hadamard rotation [13].

2. **Zero-Skipping Accelerators (Eyeriss [11])**:  
   Traditional zero-gating architectures suppress computation when an operand is numerical zero. After software quantization values are centered around zero (mapping offset zero-point $Z$ to signed two's complement `0`), conventional zero-gating hardware can cleanly detect and skip centered zeros ($W_c = 0$ or $X_c = 0$). Wait-free asymmetric raw-code representations where zero maps to a variable quantizer offset $Z$ (typically $Z \approx 8$ in balanced distributions, or shifted dynamically under Scheme 2 min-max) fail literal zero-value detectors (`W = 0`) unless centered or base-shifted. Adaptive Nikhilam fixes the hardware reference base at $B_0 = 8 = 2^3$ regardless of software $Z$, capturing both zero deviations ($d = 0$ at code `8`) and unit deviations ($\vert d \vert = 1$ at codes `7` and `9`) under one unified base-deviation formulation—extending bypass eligibility beyond zero alone ($70.03\%$ zero-bypass $+ 26.52\%$ unit-bypass $= 96.55\%$ on LLaMA-3.2 symmetric decode; $35.29\% + 45.08\% = 80.37\%$ even when quantizer $Z$ drifts under asymmetric min-max). Whether exploiting unit deviations or raw-code bypass reduces real hardware power depends on whether the microarchitecture avoids adding combinational/clock overhead exceeding the underlying multiplier core (Tables 4B–4C).

3. **Structured Weight Pruning (2:4 Sparsity)**:  
   Hardware-enforced weight pruning achieves a theoretical $2\times$ ($50\%$) reduction in arithmetic operations, imposing structural constraints on neural network weights and requiring sparse tensor-core indexing. Adaptive Nikhilam operates directly on dense weight matrices produced by standard post-training quantization without requiring sparse compression formats, though as Tables 4B–4C show, dense bit-level operand bypass inside small 4-bit datapaths cannot bypass clock/mux overheads without structural cycle-skipping or memory-level gating.

#### Artifact Availability & Validation Status
* **Self-Contained Standalone Artifact Repository (`adaptive-nikhilam-llm`)**: All software kernels (`vedicplus/`), LLM profiling and pilot perplexity benchmarks (`benchmarks/`), SystemVerilog RTL (`hardware/rtl/`), ASAP7 synthesis/CXXRTL/post-synthesis energy estimation scripts and logs (`hardware/scripts/`, `hardware/synth/`), formal Z3/Yosys SAT proofs (`hardware/formal/`), and regression tests (`tests/`) are packaged in one clean, standalone repository [6] with zero dependency on external `vedicmaths` packages. Every check in the repository passes locally: `37/37` standalone unit tests in `tests/`, `620` behavioral/CXXRTL/gate-level vectors and `10,000` trace cycles (`0` mismatches), `5/5` Z3 arithmetic proofs, `6/6` Yosys RTL SAT proofs (`4` single-lane + `2` 16-lane tiles), and the pinned pilot quantization benchmark (`benchmarks/run_quantization_quality_and_bypass.py`). Note that ASAP7 PDK Liberty files (`.lib`) must be obtained or linked locally via the open OpenROAD/ASAP7 repository when re-running synthesis from scratch.

---

### 6. Conclusion

This paper evaluates both the statistical workload promise and the physical standard-cell trade-off of fixed-base *Nikhilam* centroid-bypass hardware in quantized LLMs:

1. **High Statistical Bypass Eligibility & Bit-Exact Equivalence**: By pairing the clustering of 4-bit quantized weights and activations around centroid $Z=8$ with fixed base $B_0 = 8 = 2^3$ base-deviation arithmetic, physical multiplier arrays exhibit bypass eligibility in **$96.55\% - 99.43\%$** of operations on tested un-smoothed symmetric INT4 contextual decode workloads (Meta LLaMA-3.2-1B and Qwen2.5-0.5B), **$83.19\%$** in unrotated `group_size=128` W4A4, **$70.04\%$** with QuaRot-style Walsh–Hadamard $H_{128}$ rotation [13], and **$65.97\% - 80.37\%$** under unconstrained asymmetric min-max quantization, with formal verification across `6` Yosys RTL SAT proofs (single-lane and 16-lane), `5` Z3 arithmetic proofs, `37/37` standalone unit tests, and `0` mismatches across CXXRTL, gate-level simulation, and single-prompt `128,256`-token logit checks relative to the host W4A4 quantizer.
2. **Primary Post-Synthesis Hardware Finding (Table 4B & Table 4C)**: High bypass eligibility does **not** automatically guarantee lower MAC energy or equal timing in synthesized silicon. Executed Yosys 0.72 + ABC synthesis onto the open ASAP7 7.5T RVT Liberty PDK and zero-wireload post-synthesis energy estimates ($V_{DD} = 0.70\text{ V}$) show that single-lane INT4 bypass prototypes consume **higher total energy (`61.23–75.18 fJ/MAC`)** than minimal ungated baselines (`56.24–59.63 fJ/MAC`), and Centered Nikhilam consumes `2.51%` more energy (`62.77` vs. `61.23 fJ/MAC`) than Conventional Centered Bypass. Follow-on 16-lane tile synthesis under synthetic LLaMA-derived operands confirms both energy and critical-path penalties: `tile16_dot_nikhilam` consumes `28.06` vs. `25.99 fJ/MAC` (`+7.96%` energy) with ABC delay `2.10` vs. `1.81 ns` against the `1 ns` target, while `vec16_bcast_nikhilam` consumes `34.68` vs. `33.93 fJ/MAC` (`+2.21%` energy) and degrades ABC critical delay from `0.86 ns` (passing `1 ns`) to `2.24 ns` (`2.6×` slower). In 7nm FinFET, bypass detection, muxing, and sequential/clock overhead match or exceed the switching cost of a small 4×4 multiplier (`~12 fJ/MAC`), which naturally quenches when zero-centered inputs drive array AND/NAND gates.
3. **Scope of Analytical Model (Table 4A) & Requirement for Future Hardware Claims**: Under Table 4A's high-compute analytical assumptions ($180.00\text{ fJ/MAC}$ un-gated baseline), these same bypass rates model **$75.50\% - 78.70\%$** dynamic energy savings ($44.10$ vs. $46.00\text{ fJ/MAC}$ centered). Reconciling Table 4A against Tables 4B–4C establishes a clear engineering criterion: any future claim that Nikhilam reduces energy in physical hardware requires a design (for example, macro-level clock-gating/cycle-skipping or multiplier-free shift-and-add encodings) that beats its matched conventional baseline in post-synthesis energy estimates, timing constraints, and real-workload checks.

---

### References

* [1] J. Lin, J. Tang, H. Tang, C. Yang, X. Dang, and S. Han, "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration," *Proc. Conf. Machine Learning and Systems (MLSys)*, 2024.
* [2] E. Frantar, S. Ashkboos, T. Hoefler, and D. Alistarh, "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers," *arXiv:2210.17323*, 2022.
* [3] G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth, and S. Han, "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models," *Proc. Int. Conf. Machine Learning (ICML)*, 2023.
* [4] Swami Bharati Krishna Tirtha, *Vedic Mathematics: Sixteen Simple Mathematical Formulae from the Vedas*, Motilal Banarsidass Publishers, Delhi, 1965 (codifying classical Indian base-deviation and cross-arithmetic techniques whose algorithmic lineage traces to early *Śulba Sūtra* and classical *gaṇita* traditions).
* [5] A. Karatsuba and Y. Ofman, "Multiplication of Multidigit Numbers on Automata," *Soviet Physics Doklady*, vol. 7, pp. 595–596, 1963.
* [6] K. Srinivasan, "adaptive-nikhilam-llm: Standalone Python Simulation, SystemVerilog RTL, Formal Proofs, and Yosys ASAP7 Synthesis Suite," GitHub: https://github.com/ksriniv2/adaptive-nikhilam-llm, 2026.
* [7] A. Kale, S. Vaidya, and A. Joglekar, "A Generalized Recursive Algorithm for Binary Multiplication based on Vedic Mathematics," *arXiv:0910.1969*, 2009.
* [8] S. P. Dwivedi, "An Efficient Multiplication Algorithm Using Nikhilam Method," *arXiv:1307.2735*, 2013.
* [9] M. Horowitz, "1.1 Computing's energy problem (and what we can do about it)," *IEEE International Solid-State Circuits Conference (ISSCC) Digest of Technical Papers*, pp. 10–14, 2014.
* [10] L. T. Clark, V. Vashishtha, L. Shifren, A. Gujja, S. Sinha, B. Cline, C. Ramamurthy, and G. Yeric, "ASAP7: A 7-nm FinFET predictive process design kit," *Microelectronics Journal*, vol. 53, pp. 105–115, 2016.
* [11] Y.-H. Chen, T. Krishna, J. S. Emer, and V. Sze, "Eyeriss: An Energy-Efficient Accelerator for Deep Convolutional Neural Networks," *IEEE Journal of Solid-State Circuits (JSSC)*, vol. 52, no. 1, pp. 127–138, 2017.
* [12] S. Venkataramani, A. Ranjan, K. Roy, and A. Raghunathan, "AxNN: Energy-efficient neuromorphic systems using approximate computing," *IEEE/ACM International Symposium on Low Power Electronics and Design (ISLPED)*, pp. 27–32, 2014.
* [13] S. Ashkboos, A. Mohtashami, M. L. Croci, B. Li, P. Cameron, M. Jaggi, D. Alistarh, T. Hoefler, and J. Hensman, "QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs," *Advances in Neural Information Processing Systems (NeurIPS)* / *arXiv:2404.00456*, 2024.

