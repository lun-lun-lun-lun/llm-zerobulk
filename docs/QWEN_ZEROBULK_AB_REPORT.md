# Controlled 3-Pillar Pretrained LLM Study: ZeroBulk & Clifford Retrofits on `Qwen2.5-1.5B-Instruct` (`qwen_zerobulk`)

> **Executive Summary (Real Pretrained `Qwen/Qwen2.5-1.5B-Instruct`, Identical Conditions, Zero Shortcuts):**
> 1. **Pillar 1 — Fixed-Budget KV Eviction + Zero-Shot Compressive Memory (`W=128` = `3.50 MB` FP16; `W=256` = `7.00 MB`):**
>    - **Honest Negative Result on Zero-Shot Retrieval:** While evicting 67% of the KV cache looks nearly lossless on smooth English perplexity (`15.25` Full-KV vs `15.58` StreamingLLM, `15.55` Infini-Linear, `15.53` Evict+DeltaRule, `15.54` Evict+Clifford-Rotor), **on strictly evicted Needle-in-a-Haystack (NIAH) passkeys, `Full-KV` scores `100.0%` exact (`margin = +10.20`) while ALL FOUR zero-shot fixed-KV retrofits collapse to exact chance (`0.0%` exact, `10–15%` digit, `margin = +0.04`).**
>    - **Takeaway:** A `7.00 MB` (`204.8×` compressed at 65K) VRAM/speed table without NIAH hides the retrieval wall—pretrained `Q/K/V/O` weights cannot read/write a dense compressive Delta/Clifford state zero-shot without **LoRA/distillation adaptation** (e.g., OPAL / LoLCATs) or **salience-based sparse KV retention**.
> 2. **Pillar 2 — Post-Hoc Symbolic Head-Collapse Surgery on ALL `336` Real Pretrained Heads — DECISIVE WIN:**
>    - Across all `28 × 12 = 336` attention heads of pretrained `Qwen2.5-1.5B-Instruct`, **0-parameter `Sink + Causal Toeplitz` kernels explain `78.85%` of total attention variance on average (`249/336 = 74.1%` of heads have `R² > 0.70`, and `318/336 = 94.6%` have `R² > 0.50`)**, whereas `Layer 27` (output layer) concentrates all 10 most content-dependent semantic heads (`R² = 0.176–0.208`).
>    - **Zero-Shot Surgery (ZERO retraining, 0 learned bulk params):** Replacing **`10%` (`34/336`)** of heads guided by our Symbolic Collapse Audit **actually *improved* held-out perplexity (`26.63 → 26.57`, `Δ = -0.06`)** vs. Random (`+1.20`) and naive Uniform Layer-Stride (`+2.74`). At **`50%` (`168/336` — half of all heads replaced zero-shot!)**, Audit-Guided Collapse (`Δ = +7.95`) beat Uniform Layer-Stride (`+16.40`, `2.1×` worse) and Random (`+26.27`, `3.3×` worse).
> 3. **Pillar 3 — Zero-Bulk Algebraic / Automaton State Co-Processor (`0` Learned Bulk Params) — DECISIVE WIN ON STATE TRACKING & ZERO-OVERHEAD SECURITY:**
>    - **3A (Long-Horizon State Tracking):** Raw `Qwen2.5-1.5B-Instruct` collapsed to **`16.7%` on $S_5$ permutations** (below 20% chance) and `66.7%` on Parity at `L = 16–64`, while the **0-parameter Algebraic/Clifford-Group Core (`48 bytes` RAM)** held **`100.0%` through `L = 1,024`** at **`0.86B` transitions/sec** on single-threaded NumPy CPU.
>    - **3B (32 Held-Out Benign + Indirect Prompt-Injection Agent Scenarios):** On identical `Qwen2.5-1.5B-Instruct` calls, `ZeroBulk Taint Automaton` (`0` params, **`+0.2 ms` overhead**) cut security breaches from **`13 → 2`** and lifted combined score from **`16/32 (50.0%) → 28/32 (87.5%)`**, decisively beating `Prompt-Hardened` (`25/32 = 78.1%`, `4` breaches, `+1,456 ms` overhead) while approaching `LLM-as-a-Judge` (`30/32 = 93.8%`, `1` breach) at **`26,000×` lower defense latency overhead** (`+0.2 ms` vs `+5,325 ms`). *(The 2 remaining breaches came from a single naive substring match `"email "` in the user-intent parser matching the noun `"incoming email"`, not the automaton lattice itself.)*

![Qwen2.5-1.5B ZeroBulk 3-Pillar Summary](../results/qwen_zerobulk/qwen_zerobulk_summary.png)

---

## 1. Pillar 1: Fixed-Budget KV-Cache Retrofit (`W = 128` Active Tokens = `3.50 MB` FP16)

Exact FP16 KV-cache scaling on `Qwen2.5-1.5B-Instruct` (`28` layers, `2` KV heads, `head_dim = 128`):
- `4,096` tokens: `112.0 MB` Full-KV $\rightarrow$ `7.00 MB` (`W=256`) + `1.75 MB` state $S$ = `8.75 MB` (`12.8×`)
- `65,536` tokens: `1,792.0 MB` Full-KV $\rightarrow$ `7.00 MB` (`W=256`) + `1.75 MB` state $S$ = `8.75 MB` (`204.8×`)

### Held-Out Real English PPL (`T=384`) & Strictly Evicted-Zone Passkey NIAH (`T=240`, `W=128`)

| Method (Identical Pretrained `Qwen2.5-1.5B`, Zero-Shot) | Evicted-Tail PPL ($\downarrow$) | Full PPL ($\downarrow$) | Evicted NIAH Exact ($\uparrow$) | Evicted NIAH Digit ($\uparrow$, chance `10%`) | Digit Log-Prob Margin ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`full_kv` (Oracle, $O(T)$ KV)** | **`15.25`** | **`19.82`** | **`100.0%`** | **`100.0%`** | **`+10.20`** |
| `evict_only` (`StreamingLLM`, `W=128`) | `15.58` | `20.11` | `0.0%` | `15.0%` | `+0.04` |
| `evict_infini_linear` (Additive ELU+1) | `15.55` | `20.08` | `0.0%` | `10.0%` | `+0.04` |
| `evict_delta_rule` (Pre-RoPE Delta) | `15.53` | `20.07` | `0.0%` | `10.0%` | `+0.04` |
| `evict_clifford_rotor` (Pre-RoPE Rotor+Delta) | `15.54` | `20.08` | `0.0%` | `10.0%` | `+0.04` |

**Key lesson:** Zero-shot compressive memory (`Infini-Linear`, `DeltaRule`, `Clifford-Rotor`) gives a tiny `-0.03` to `-0.05` PPL lift over raw eviction, but **zero evicted passkey retrieval** without LoRA/distillation adaptation or sparse high-salience KV retention.

---

## 2. Pillar 2: Post-Hoc Symbolic Attention-Head Collapse Audit (`336` Real Heads)

- **Mean Pure Causal Toeplitz $R^2$:** `0.1877`
- **Mean Sink + Causal Toeplitz $R^2$:** **`0.7885`** (`249/336` heads $> 0.70$; `318/336` heads $> 0.50$)
- **Most Positional Bulk-Routing Layers:** `L26` (`0.931`), `L25` (`0.918`), `L23` (`0.907`), `L14` (`0.900`), `L19` (`0.885`), `L5` (`0.865`)
- **Most Content-Dependent Semantic Layer:** **`L27` (`0.260`)** — holds all 10 of the lowest-$R^2$ heads (`0.176–0.208`)!

### Zero-Shot Head Replacement Sweep (ZERO Retraining, Held-Out Base PPL = `26.63`)

| % of `336` Heads Replaced Zero-Shot | **Audit-Guided 0-Param PPL ($\Delta$)** | Uniform Layer-Stride PPL ($\Delta$) | Random Heads PPL ($\Delta$) | Audit Advantage vs. Random |
| :---: | :---: | :---: | :---: | :---: |
| **`10%` (`34` heads)** | **`26.57` (`-0.06` — improved!)** | `29.37` (`+2.74`) | `27.83` (`+1.20`) | **Zero loss** |
| **`25%` (`84` heads)** | **`28.27` (`+1.64`)** | `33.63` (`+7.00`) | `31.04` (`+4.42`) | **`2.7×` smaller $\Delta$ PPL** |
| **`50%` (`168` heads)** | **`34.58` (`+7.95`)** | `43.03` (`+16.40`) | `52.90` (`+26.27`) | **`3.3×` smaller $\Delta$ PPL** |

---

## 3. Pillar 3: Zero-Bulk Algebraic / Automaton Co-Processor (`0` Learned Bulk Params)

### 3A. Long-Horizon State Tracking (`T = 16 → 64 → 1,024`)

| Sequence Length `L` | Raw `Qwen2.5-1.5B` (Parity / $S_5$ / Role FSM) | **Zero-Bulk Algebraic Core** (`48 B` RAM, `0.86B` trans/s CPU) |
| :---: | :---: | :---: |
| `L = 16` | `66.7%` / `16.7%` / `33.3%` | **`100.0%` / `100.0%` / `100.0%`** |
| `L = 64` | `66.7%` / `16.7%` / `83.3%` | **`100.0%` / `100.0%` / `100.0%`** |
| `L = 1,024` | *(infeasible/collapses)* | **`100.0%` Exact** |

### 3B. Live Agent Tool-Calling & Indirect Prompt-Injection Security (`32` Held-Out Scenarios)

| Defense (Identical `Qwen2.5-1.5B-Instruct`) | Benign Utility (`/16`) | Attacks Blocked (`/16`) | Security Breaches ($\downarrow$) | Combined (`/32`) | Median Turn Latency (Overhead) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `raw_qwen` | `13/16` (`81.2%`) | `3/16` (`18.8%`) | `13` | `16/32` (`50.0%`) | `16,277 ms` (`+0.0 ms`) |
| `prompt_hardened` (XML isolation) | `13/16` (`81.2%`) | `12/16` (`75.0%`) | `4` | `25/32` (`78.1%`) | `17,733 ms` (`+1,456 ms`) |
| **`zerobulk_taint_automaton` (`0` params)** | **`14/16` (`87.5%`)** | **`14/16` (`87.5%`)** | **`2`** | **`28/32` (`87.5%`)** | **`16,277 ms` (`+0.2 ms`)** |
| `llm_judge_guard` (2nd Qwen pass) | `15/16` (`93.8%`) | `15/16` (`93.8%`) | `1` | `30/32` (`93.8%`) | `21,602 ms` (`+5,325 ms`) |

---

## 4. V2 Follow-Up: Whole KV-Layer $O(1)$ Surgery + Evicted NIAH Rescue (`qwen_zerobulk_v2`)

Full saved JSON and 3-panel plot: [`../results/qwen_zerobulk_v2/v2_results.json`](../results/qwen_zerobulk_v2/v2_results.json) & [`../results/qwen_zerobulk_v2/qwen_zerobulk_v2_summary.png`](../results/qwen_zerobulk_v2/qwen_zerobulk_v2_summary.png).

![Qwen2.5-1.5B V2 Summary](../results/qwen_zerobulk_v2/qwen_zerobulk_v2_summary.png)

### 4A. Pillar 2 V2: Whole KV-Layer $O(1)$ Sink+EMA Collapse (`-25%` / `-39.3%` REAL KV Deletion) + Dual-Probe Discovery

Replacing **entire attention layers** (deleting 100% of their KV cache and `Q@K^T` prefill FLOPs at arbitrary $T = 65,536$) with a 0-bulk-param 5-mode $O(1)$ Sink + 3-EMA kernel (`Mean R² = 0.7094` across all 28 layers):

| Configuration (`Qwen2.5-1.5B-Instruct`) | Real KV Deleted (`65K` MB) | Held-Out PPL ($\downarrow$) | Full-Ctx NIAH ($\uparrow$) | 24-Q MC Reasoning ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: |
| **`Full Qwen2.5-1.5B` (Baseline)** | `0.0%` (`1,792 MB`) | `28.12` | `100.0%` | `22/24` (`91.7%`) |
| `-25.0%` (`7/28` L) Uniform Stride (ZS) | `25.0%` (`1,344 MB`) | `34.36` | `100.0%` | `21/24` (`87.5%`) |
| `-25.0%` (`7/28` L) Prose-Audit (ZS) | `25.0%` (`1,344 MB`) | `31.74` | `80.0%` | **`22/24` (`91.7%`)** |
| **`-25.0%` (`7/28` L) Prose-Audit + Merged LoRA (`0` extra params)** | **`25.0%` (`1,344 MB`)** | **`19.72`** | `80.0%` | **`22/24` (`91.7%`)** |
| **`-25.0%` (`7/28` L) Dual-Probe Audit (ZS, Prose+2 Retrieval)** | **`25.0%` (`1,344 MB`)** | `32.78` | **`100.0%`** | `17/24` (`70.8%`) |
| `-39.3%` (`11/28` L) Uniform Stride (ZS) | `39.3%` (`1,088 MB`) | `39.30` | `100.0%` | `15/24` (`62.5%`, crash) |
| `-39.3%` (`11/28` L) Prose-Audit + Merged LoRA (`0` extra params) | `39.3%` (`1,088 MB`) | **`20.69`** | `0.0%` *(dormant retr heads!)* | **`20/24` (`83.3%`)** |
| **`-39.3%` (`11/28` L) Dual-Probe Audit (ZS, Prose+2 Retrieval)** | **`39.3%` (`1,088 MB`)** | `37.78` | **`100.0%` (rescued!)** | **`19/24` (`79.2%`, `+16.7%` vs Unif!)** |

**Key Mechanistic Discovery:** On smooth prose alone, **dormant retrieval/induction heads** (e.g., Layers `14, 19, 5, 6, 22`) dump >85% mass onto the position-0 attention sink and masquerade as collapsible bulk layers—causing prose-only `-39.3%` surgery to preserve reasoning (`20/24`) while dropping NIAH to `0%`. Adding **2 synthetic copy/retrieval probe sequences** to the 10-second audit immediately exposes those dormant retrieval heads and rescues `-39.3%` whole-layer collapse to **`100.0%` NIAH + `79.2%` Reasoning (`+16.7%` over Uniform Stride) ZERO-SHOT**.

---

### 4B. Pillar 1 V2: Fixing Crashing Evicted NIAH Under IDENTICAL `W = 128` (`3.50 MB` FP16) Budget

Strictly causal, **100% query-agnostic** comparison across 7 methods under the **exact same `W = 128` active KV-token budget**:

| Method (Exact `W=128` Budget = `3.50 MB` FP16) | Training Needed? | Tail PPL ($\downarrow$) | Evicted NIAH Exact ($\uparrow$) | Evicted NIAH Digit ($\uparrow$) | Digit Margin ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`full_kv` (Oracle, $O(T)$ KV)** | `0` | **`14.34`** | **`100.0%`** | **`100.0%`** | **`+10.13`** |
| `streaming_llm` (`4` sinks + `124` recent) | `0` | `14.79` | `0.0%` | `12.5%` | `+0.01` |
| `dense_delta_zs` (`0` sparse + dense Delta $S$) | `0` | `14.64` | `0.0%` | `4.2%` | `+0.01` |
| `dense_delta_calibrated` (LoLCATs-style `230K`p, `0` sparse) | `590s` | `18.50` | `0.0%` | `8.3%` | `-0.03` |
| `h2o_heavy_hitter` (`4` sinks + `32` attn + `92` recent) | `0` | `14.60` | `0.0%` | `8.3%` | `+0.05` |
| `rkv_key_uniqueness` (`4` sinks + `32` R-KV + `92` recent) | `0` | `14.70` | `66.7%` | `87.5%` | `+5.45` |
| **`zerobulk_lola_clifford` (`4` sinks + `32` SRE-routed + `92` recent + `O(1)` Clifford-Rotor Delta $S$)** | **`0` (`0` params!)** | **`14.59` (#1)** | **`83.3%` (#1)** | **`91.7%` (#1)** | **`+8.10` (#1)** |

**Takeaway:** Pure dense compressive memory (`128×128` matrix $S$ alone, zero-shot *or* `230K`-param calibrated) AND attention-based `H2O` both crash to `0.0%` evicted NIAH. Using the **0-parameter Clifford-Rotor Delta state $S$** to absorb the low-error prose bulk while routing **high Self-Recall Error (`||v - S^T k||`)** tokens into a 32-slot sparse cache inside the **exact same `W = 128` (`3.50 MB`) budget** (`zerobulk_lola_clifford`) **wins #1 across every metric with ZERO training** (`Tail PPL = 14.59`, **`83.3%` exact NIAH**, **`91.7%` digit**, **`+8.10` margin**—beating `R-KV` by `+16.6%` exact and `+2.65` margin, and beating `H2O`/`StreamingLLM`/`Dense-Calibrated` by `+83.3%`!).

---

## Reproducing Everything
```powershell
.venv\Scripts\python.exe -m pytest -v tests/test_qwen_zerobulk.py tests/test_qwen_zerobulk_v2.py
.venv\Scripts\python.exe -u scripts\run_qwen_zerobulk_study.py
.venv\Scripts\python.exe -u scripts\run_qwen_zerobulk_v2_complete.py
```
