# LLM-ZeroBulk: Training-Free $O(1)$ Symbolic Attention Surgery, Self-Recall-Error KV Routing, CliffordLM & Zero-Overhead Taint Automata

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25521472.svg)](https://doi.org/10.5281/zenodo.25521472)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**LLM-ZeroBulk** is an open-source, reproducible empirical research suite applying **zero-bulk-parameter mathematical operators** to **pretrained transformers (`Qwen2.5-1.5B-Instruct`)** and **from-scratch sequence models (`CliffordLM`)**—separating what genuinely works from viral KV-compression hype through strict, query-agnostic A/B benchmarks on consumer CPU hardware.

> Companion library for physical sensing, real EEG/EMG, neuromorphic Int16/AER silicon, and Semi-Lagrangian JEPA world models: [`zerobulk`](https://github.com/lun-lun-lun-lun/zerobulk) (DOI: [`10.5281/zenodo.25520011`](https://doi.org/10.5281/zenodo.25520011)).

---

## Pillar 1: Fixing the Evicted-NIAH Wall Under Exact Fixed KV Budget (`W = 128` = `3.50 MB` FP16)

Full report: [`docs/QWEN_ZEROBULK_AB_REPORT.md`](docs/QWEN_ZEROBULK_AB_REPORT.md).

Fixed-window KV eviction (`StreamingLLM`, zero-shot `Delta-Rule`, and even `230K`-param LoLCATs-calibrated pure dense memory) looks nearly lossless on smooth perplexity while **collapsing to `0.0%` exact match on strictly evicted passkey retrieval**. Routing high **Self-Recall Error (`||v - S^T k||`)** tokens into a 32-slot sparse buffer inside the **exact same `W = 128` (`3.50 MB`) budget** alongside a **0-parameter Clifford-Rotor Delta state $S$** (`zerobulk_lola_clifford`) wins **#1 across every metric with ZERO training**:

![Qwen2.5-1.5B V2 Summary](results/qwen_zerobulk_v2/qwen_zerobulk_v2_summary.png)

| Method (`Qwen2.5-1.5B`, Exact `W = 128` = `3.50 MB` FP16, Query-Agnostic) | Training | Tail PPL ($\downarrow$) | Evicted NIAH Exact ($\uparrow$) | Evicted NIAH Digit ($\uparrow$) | Digit Margin ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`full_kv` (Oracle, $O(T)$ KV)** | `0` | **`14.34`** | **`100.0%`** | **`100.0%`** | **`+10.13`** |
| `streaming_llm` (`4` sinks + `124` recent) | `0` | `14.79` | `0.0%` | `12.5%` | `+0.01` |
| `dense_delta_zs` (`0` sparse + dense Delta $S$) | `0` | `14.64` | `0.0%` | `4.2%` | `+0.01` |
| `dense_delta_calibrated` (LoLCATs-style `230K`p, `0` sparse) | `590s` | `18.50` | `0.0%` | `8.3%` | `-0.03` |
| `h2o_heavy_hitter` (`4` sinks + `32` attn + `92` recent) | `0` | `14.60` | `0.0%` | `8.3%` | `+0.05` |
| `rkv_key_uniqueness` (`4` sinks + `32` R-KV + `92` recent) | `0` | `14.70` | `66.7%` | `87.5%` | `+5.45` |
| **`zerobulk_lola_clifford` (`4` sinks + `32` SRE-routed + `92` recent + `O(1)` Clifford-Rotor $S$)** | **`0` (`0` params)** | **`14.59` (#1)** | **`83.3%` (#1)** | **`91.7%` (#1)** | **`+8.10` (#1)** |

---

## Pillar 2: Dual-Probe Whole KV-Layer $O(1)$ Symbolic Attention Collapse (`-25%` to `-39.3%` Real KV Deleted)

Across all `336` pretrained attention heads of `Qwen2.5-1.5B-Instruct`, 0-parameter `Sink + Causal Toeplitz` kernels explain **`78.85%`** of attention variance on average (`249/336` heads $>0.70$), and zero-shot replacing the top `10%` (`34/336`) heads *improved* held-out perplexity (`26.63 → 26.57`, $\Delta = -0.06$).

Upgrading to **whole-layer $O(1)$ Sink + 3-EMA replacement** (permanently deleting 100% of those layers' KV caches and $QK^\top$ FLOPs) uncovered a key mechanistic finding: on smooth prose alone, **dormant retrieval/induction heads** dump >85% mass onto the position-0 sink and masquerade as collapsible bulk layers. Adding **2 synthetic copy/retrieval probe sequences** to the 10-second audit exposes them and rescues **`-39.3%` real KV deletion (`11/28` whole layers deleted zero-shot!) from `0.0% → 100.0%` NIAH**:

| Configuration (`Qwen2.5-1.5B-Instruct`) | Real KV Deleted (`65K` MB) | Held-Out PPL ($\downarrow$) | Full-Ctx NIAH ($\uparrow$) | 24-Q MC Reasoning ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: |
| **`Full Qwen2.5-1.5B` (Baseline)** | `0.0%` (`1,792 MB`) | `28.12` | `100.0%` | `22/24` (`91.7%`) |
| `-25.0%` (`7/28` L) Prose-Audit + Merged LoRA (`0` extra params) | `25.0%` (`1,344 MB`) | **`19.72`** | `80.0%` | **`22/24` (`91.7%`)** |
| `-39.3%` (`11/28` L) Uniform Stride (ZS) | `39.3%` (`1,088 MB`) | `39.30` | `100.0%` | `15/24` (`62.5%`) |
| `-39.3%` (`11/28` L) Prose-Audit + Merged LoRA (`0` extra params) | `39.3%` (`1,088 MB`) | **`20.69`** | `0.0%` *(dormant retr!)* | **`20/24` (`83.3%`)** |
| **`-39.3%` (`11/28` L) Dual-Probe Audit (ZS, Prose + 2 Retr. Probes)** | **`39.3%` (`1,088 MB`)** | `37.78` | **`100.0%` (rescued!)** | **`19/24` (`79.2%`, `+16.7%` vs Unif)** |

---

## Pillar 3: Zero-Bulk Algebraic Core & Zero-Overhead Prompt-Injection Taint Automaton

![Qwen2.5-1.5B V1 3-Pillar Summary](results/qwen_zerobulk/qwen_zerobulk_summary.png)

- **3A — Exact Long-Horizon State Tracking:** Raw `Qwen2.5-1.5B` collapses to `16.7%` on non-abelian $S_5$ permutations and `66.7%` on Parity (`L=16–64`). Offloading exact group/FSM transitions to `ZeroBulkAlgebraicStateCore` (`0` params, **`48 bytes` RAM**) holds **`100.0%` through `L = 1,024`** at **`0.86B` transitions/sec** on single-threaded NumPy CPU.
- **3B — Live Agent Tool-Calling & Indirect Prompt-Injection Security (`32` Held-Out Scenarios):** `ZeroBulkTaintPolicyAutomaton` (`0` learned params, **`+0.2 ms` overhead** — `26,000×` faster than `LLM-as-a-Judge`'s `+5,325 ms`) enforces a strict pre-taint capability lattice without regex matching on untrusted text. After replacing a naive `"email "` substring check with verb-anchored capability parsing, unit tests verify **`16/16` attacks deterministically blocked (`0/16` breaches)** and **`16/16` benign actions allowed**.

---

## Pillar 4: From-Scratch `CliffordLM` (4-Pillar Sequence Architecture Study)

Full report: [`docs/CLIFFORDLM_AB_REPORT.md`](docs/CLIFFORDLM_AB_REPORT.md).

![CliffordLM 4-Pillar Summary](results/cliffordlm/cliffordlm_ab_summary.png)

- **Group State Tracking ($Z_2$ Parity & $S_5$ Permutations):** Only `clifford_rotor` (Householder reflections $H(u) = I - \alpha u u^\top$ with eigenvalue $-1$ in $O(1)$ RAM) solves Parity (`100.0%` at `L=16`, `99.3%` at `2×` OOD `L=32`) and breaks $S_5$ (`67.6%`) while Transformers, Looped Transformers, Positive SSMs, and pure Wave models collapse to chance.
- **Immediate Consumer Hybrid Winner (`clifford_hybrid`):** Replacing 3 of 4 attention layers with 0-param Clifford–Dirac wave bulk cuts KV-cache RAM by **75%**, trains **2.8× faster**, runs **18% faster on CPU**, and beats full Transformers on MQAR (`27.7%` vs `22.1%`).

---

## Repository Structure

```text
llm-zerobulk/
  qwen_zerobulk/
    kv_memory.py          # Pillar 1 V1: fixed-budget KV retrofits & exact Qwen2.5 byte math
    kv_niah_fixes.py      # Pillar 1 V2: LoLA-Clifford SRE sparse+dense hybrid, R-KV, H2O, LoLCATs adapter
    head_collapse.py      # Pillar 2 V1: 336-head Sink+Toeplitz audit & zero-shot surgery
    layer_surgery.py      # Pillar 2 V2: whole-layer O(1) Sink+3-EMA collapse & merged-LoRA healing
    symbolic_sidecar.py   # Pillar 3: 0-param algebraic state core & taint/capability policy automaton
  cliffordlm/
    models.py             # Transformer, Looped, Positive SSM, ZeroBulk Wave, Clifford Rotor, Clifford Hybrid
    tasks.py              # Parity, S_5, MQAR, TinyShakespeare benchmarks
    attn_collapse.py      # Attention-head Toeplitz R^2 audit
  docs/
    QWEN_ZEROBULK_AB_REPORT.md
    CLIFFORDLM_AB_REPORT.md
  paper/
    paper_llm_zerobulk.tex
    references.bib
  scripts/
  tests/
  results/
```

## Quickstart

```bash
# 1. Install in editable mode
pip install -e .

# 2. Run all unit tests (KV math, LoLA-SRE, whole-layer O(1) EMA, 32-scenario taint automaton, CliffordLM)
pytest -v tests/

# 3. Reproduce studies
python -u scripts/run_qwen_zerobulk_study.py
python -u scripts/run_qwen_zerobulk_v2_complete.py
python -u scripts/run_cliffordlm_study.py
```

## Citation

If you use LLM-ZeroBulk or its benchmarks in your research, please cite:

```bibtex
@software{lewis2026llmzerobulk,
  author       = {Lewis, Laeron},
  title        = {{LLM-ZeroBulk: Training-Free O(1) Symbolic Attention Surgery, Self-Recall-Error KV Routing, CliffordLM, and Zero-Overhead Taint Automata}},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {v0.1.0},
  doi          = {10.5281/zenodo.25521472},
  url          = {https://doi.org/10.5281/zenodo.25521472}
}
```
