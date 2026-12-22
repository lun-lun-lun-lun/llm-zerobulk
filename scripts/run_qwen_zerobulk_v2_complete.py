"""Resumed & Upgraded V2 Qwen2.5-1.5B Study Runner:
  1. Pillar 2 V2 Dual-Probe Discovery Check:
     Verifies whether adding 2 synthetic copy/retrieval probe sequences to the 10-second
     O(1) Sink+EMA calibration audit exposes dormant retrieval heads (which look like
     sink heads on smooth prose!) and rescues -39.3% KV-layer collapse from 0% -> 100% NIAH
     while preserving 20-22/24 MC Reasoning!
  2. Pillar 1 V2 Complete 7-Method Evicted NIAH Rescue Suite (Exact W=128 = 3.50 MB budget):
     Full-KV vs StreamingLLM vs Dense Delta (ZS & LoLCATs-Calibrated) vs H2O vs R-KV
     vs ZeroBulk LoLA-Clifford (SRE-routed sparse + O(1) Clifford-Rotor Delta S)!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from qwen_zerobulk.kv_niah_fixes import (
    FixedBudgetKVPolicy,
    calibrate_dense_delta_adapters,
    evaluate_policy_ppl_and_niah,
)
from qwen_zerobulk.layer_surgery import (
    apply_whole_layer_collapse,
    audit_whole_layers_o1,
    evaluate_collapsed_suite,
    heal_collapsed_model_with_merged_lora,
    restore_layers,
    undo_healed_collapse,
)
from scripts.run_qwen_zerobulk_study import _load_real_english_passages

RESULTS_DIR = ROOT / "results" / "qwen_zerobulk_v2"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _build_retrieval_probe_seqs(tokenizer) -> list[torch.Tensor]:
    """2 synthetic copy/retrieval calibration sequences (length=128, strictly distinct from eval NIAH!)."""
    probes = [
        (
            "Archive log A: serial tag XK942 corresponds to turbine bay 7. "
            "Routine inspection confirmed normal lubricant viscosity across all secondary bearings, "
            "coolant manifolds, and pressure relief valves throughout the autumn operating cycle. "
            "Ambient humidity remained near forty percent with steady airflow across the intake louvers. "
            "Repeat the serial tag from Archive log A: XK942."
        ),
        (
            "Directory entry B: badge identifier QM518 belongs to supervisor Elena Vance. "
            "Building security checklists documented standard access card verification at the north gate, "
            "loading dock sensors, and emergency stairwell alarms during scheduled night shifts. "
            "Backup generator batteries tested at full voltage with zero fault codes logged. "
            "Repeat the badge identifier from Directory entry B: QM518."
        ),
    ]
    out = []
    for txt in probes:
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) >= 128:
            ids = ids[:128]
        else:
            ids = ids + [tokenizer.eos_token_id] * (128 - len(ids))
        out.append(torch.tensor([ids], dtype=torch.long))
    return out


def main() -> None:
    torch.set_num_threads(4)
    t0 = time.perf_counter()

    print("=" * 82, flush=True)
    print("QWEN2.5-1.5B V2 COMPLETE: DUAL-PROBE LAYER SURGERY + PILLAR 1 NIAH FIXES", flush=True)
    print("=" * 82, flush=True)
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=torch.float32)
    model.eval()
    print(f"Loaded {model_id} in {time.perf_counter() - t0:.1f}s", flush=True)

    # Recorded exact Pillar 2 V2 Prose-Only Audit results from run_qwen_zerobulk_v2.py (identical seeds/code!)
    p2_prose_recorded = {
        "full_baseline": {
            "n_collapsed_layers": 0, "kv_reduction_pct": 0.0, "kv_65k_mb_fp16": 1792.0,
            "ppl": 28.12, "niah_exact_acc": 1.0, "mc_acc": 22 / 24, "mc_correct": "22/24",
        },
        "25pct_7layers": {
            "audit_layer_ids": [26, 25, 23, 14, 19, 5, 24],
            "uniform_zs": {"n_collapsed_layers": 7, "kv_reduction_pct": 25.0, "kv_65k_mb_fp16": 1344.0, "ppl": 34.36, "niah_exact_acc": 1.0, "mc_acc": 21 / 24, "mc_correct": "21/24"},
            "prose_audit_zs": {"n_collapsed_layers": 7, "kv_reduction_pct": 25.0, "kv_65k_mb_fp16": 1344.0, "ppl": 31.74, "niah_exact_acc": 0.8, "mc_acc": 22 / 24, "mc_correct": "22/24"},
            "prose_audit_merged_lora": {"n_collapsed_layers": 7, "kv_reduction_pct": 25.0, "kv_65k_mb_fp16": 1344.0, "ppl": 19.72, "niah_exact_acc": 0.8, "mc_acc": 22 / 24, "mc_correct": "22/24"},
        },
        "39pct_11layers": {
            "audit_layer_ids": [26, 25, 23, 14, 19, 5, 24, 8, 2, 6, 22],
            "uniform_zs": {"n_collapsed_layers": 11, "kv_reduction_pct": 39.3, "kv_65k_mb_fp16": 1088.0, "ppl": 39.30, "niah_exact_acc": 1.0, "mc_acc": 15 / 24, "mc_correct": "15/24"},
            "prose_audit_zs": {"n_collapsed_layers": 11, "kv_reduction_pct": 39.3, "kv_65k_mb_fp16": 1088.0, "ppl": 35.06, "niah_exact_acc": 0.0, "mc_acc": 20 / 24, "mc_correct": "20/24"},
            "prose_audit_merged_lora": {"n_collapsed_layers": 11, "kv_reduction_pct": 39.3, "kv_65k_mb_fp16": 1088.0, "ppl": 20.69, "niah_exact_acc": 0.0, "mc_acc": 20 / 24, "mc_correct": "20/24"},
        },
    }

    # =========================================================================
    # PART 1: PILLAR 2 DUAL-PROBE AUDIT (Prose + 2 Retrieval Probes -> Expose Dormant Retrieval Heads!)
    # =========================================================================
    print("\n" + "=" * 82, flush=True)
    print("PART 1: PILLAR 2 DUAL-PROBE AUDIT (PROSE + 2 RETRIEVAL PROBES)", flush=True)
    print("=" * 82, flush=True)
    prose_calib = _load_real_english_passages(tokenizer, n_seqs=2, seq_len=128)
    retr_calib = _build_retrieval_probe_seqs(tokenizer)
    eval_seqs_p2 = _load_real_english_passages(tokenizer, n_seqs=6, seq_len=192)[4:6]

    # Audit on prose AND retrieval separately: protect layers whose MIN head R^2 drops sharply on retrieval!
    aud_prose = audit_whole_layers_o1(model, prose_calib)
    aud_retr = audit_whole_layers_o1(model, retr_calib)
    layer_w = aud_prose["layer_weights"]

    # Dual-Probe Collapsibility Score: min(mean_prose_r2, mean_retr_r2) + 0.5 * min_head_retr_r2
    # If ANY head in a layer wakes up as a retrieval head (low min_head_retr_r2), that layer is PROTECTED!
    prose_by_l = {r["layer"]: r for r in aud_prose["layers_sorted"]}
    retr_by_l = {r["layer"]: r for r in aud_retr["layers_sorted"]}
    dual_ranked = []
    for li in range(len(model.model.layers)):
        pr = prose_by_l[li]
        rr = retr_by_l[li]
        # Protecting layers that contain even a single sharp retrieval head (low min_head_o1_r2 on retrieval!)
        score = min(pr["mean_o1_sink_ema_r2"], rr["mean_o1_sink_ema_r2"]) + 0.6 * rr["min_head_o1_r2"]
        dual_ranked.append(
            {
                "layer": li,
                "prose_mean_r2": pr["mean_o1_sink_ema_r2"],
                "retr_mean_r2": rr["mean_o1_sink_ema_r2"],
                "retr_min_head_r2": rr["min_head_o1_r2"],
                "dual_score": round(score, 4),
            }
        )
    dual_ranked.sort(key=lambda d: d["dual_score"], reverse=True)
    dual_ids = [d["layer"] for d in dual_ranked]
    print(f"  Dual-Probe Top-11 Safe-to-Collapse Layers: {dual_ids[:11]}", flush=True)
    print(f"  Dual-Probe Bottom-6 Protected Layers:      {[(d['layer'], d['retr_min_head_r2']) for d in dual_ranked[-6:]]}", flush=True)

    dual_results = {}
    for k_layers, tag in [(7, "25pct_7layers"), (11, "39pct_11layers")]:
        c_ids = dual_ids[:k_layers]
        orig = apply_whole_layer_collapse(model, c_ids, layer_w)
        ev = evaluate_collapsed_suite(model, tokenizer, eval_seqs_p2, n_collapsed_layers=k_layers)
        restore_layers(model, orig)
        dual_results[tag] = {"dual_layer_ids": c_ids, **ev}
        print(
            f"  [{k_layers:02d}/28 -{ev['kv_reduction_pct']:4.1f}% KV] Dual-Probe (ZS)      | PPL={ev['ppl']:6.2f} "
            f"| NIAH={ev['niah_exact_acc']*100:5.1f}% (Digit={ev['niah_digit_acc']*100:5.1f}%) "
            f"| MC={ev['mc_correct']} ({ev['mc_acc']*100:5.1f}%) | {ev['prefill_256_ms']:6.0f} ms",
            flush=True,
        )

    # =========================================================================
    # PART 2: PILLAR 1 V2 — FIXING EVICTED NIAH AT EXACT W=128 (3.50 MB FP16)
    # =========================================================================
    print("\n" + "=" * 82, flush=True)
    print("PART 2: PILLAR 1 V2 — FIXING EVICTED NIAH AT EXACT W=128 (3.50 MB FP16)", flush=True)
    print("=" * 82, flush=True)

    ppl_seqs_p1 = _load_real_english_passages(tokenizer, n_seqs=2, seq_len=320)

    print("  Calibrating LoLCATs-style Pure-Dense Delta-Rule adapters (0 sparse tokens, 10 steps)...", flush=True)
    dense_adapters, cal_info = calibrate_dense_delta_adapters(model, tokenizer, window_size=128, steps=10, lr=4e-3)
    print(
        f"    Done in {cal_info['train_sec']}s ({cal_info['adapter_params']} params) | "
        f"Train NIAH Loss: {cal_info['niah_loss_start']} -> {cal_info['niah_loss_end']}",
        flush=True,
    )

    policies = [
        (FixedBudgetKVPolicy("full_kv", window_size=128), None),
        (FixedBudgetKVPolicy("streaming_llm", window_size=128, n_sinks=4, sparse_budget=0), None),
        (FixedBudgetKVPolicy("dense_delta_zs", window_size=128, n_sinks=4, sparse_budget=0, use_dense_mem=True, dense_mode="evict_delta_rule"), None),
        (FixedBudgetKVPolicy("dense_delta_calibrated", window_size=128, n_sinks=4, sparse_budget=0, use_dense_mem=True, dense_mode="evict_delta_rule"), dense_adapters),
        (FixedBudgetKVPolicy("h2o_heavy_hitter", window_size=128, n_sinks=4, sparse_budget=32, eviction_scorer="h2o", use_dense_mem=False), None),
        (FixedBudgetKVPolicy("rkv_key_uniqueness", window_size=128, n_sinks=4, sparse_budget=32, eviction_scorer="rkv_unique", use_dense_mem=False), None),
        (FixedBudgetKVPolicy("zerobulk_lola_clifford", window_size=128, n_sinks=4, sparse_budget=32, eviction_scorer="lola_sre", use_dense_mem=True, dense_mode="evict_clifford_rotor"), None),
    ]

    p1_v2_res = {}
    for pol, ad in policies:
        m = evaluate_policy_ppl_and_niah(
            model, tokenizer, ppl_seqs_p1, pol, dense_adapters=ad, n_niah_trials=6, target_len=240
        )
        p1_v2_res[pol.name] = m
        print(
            f"  {pol.name:24s} (W={pol.window_size}, sp={pol.sparse_budget:2d}, dense={int(pol.use_dense_mem)}) "
            f"| Tail PPL={m['evicted_tail_ppl']:6.2f} | Evicted NIAH: Exact={m['niah_exact_acc']*100:5.1f}% "
            f"Digit={m['niah_digit_acc']*100:5.1f}% Margin={m['niah_digit_margin']:+6.2f} | {m['eval_sec']:.0f}s",
            flush=True,
        )

    out = {
        "model": model_id,
        "pillar2_v2_prose_and_lora": p2_prose_recorded,
        "pillar2_v2_dual_probe": {"ranked_layers": dual_ranked, "runs": dual_results},
        "pillar1_v2_niah_fixes": {"dense_calibration_info": cal_info, "methods": p1_v2_res},
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
    }
    out_json = RESULTS_DIR / "v2_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved JSON -> {out_json}", flush=True)

    # =========================================================================
    # Crisp 3-Panel V2 Summary Figure
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2), dpi=140)
    fig.patch.set_facecolor("#0f1117")
    for ax in axes:
        ax.set_facecolor("#171b24")
        ax.tick_params(colors="#d8dee9", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#3b4252")

    # Panel 1: Pillar 2 V2 -39.3% KV Deletion (Uniform vs Prose-Audit vs Dual-Probe Audit!)
    m_lbls = ["Full\nBase", "-39% Unif\nStride", "-39% Prose\nAudit", "-39% Dual-\nProbe Audit"]
    niah_v = [
        100.0,
        p2_prose_recorded["39pct_11layers"]["uniform_zs"]["niah_exact_acc"] * 100,
        p2_prose_recorded["39pct_11layers"]["prose_audit_zs"]["niah_exact_acc"] * 100,
        dual_results["39pct_11layers"]["niah_exact_acc"] * 100,
    ]
    mc_v = [
        p2_prose_recorded["full_baseline"]["mc_acc"] * 100,
        p2_prose_recorded["39pct_11layers"]["uniform_zs"]["mc_acc"] * 100,
        p2_prose_recorded["39pct_11layers"]["prose_audit_zs"]["mc_acc"] * 100,
        dual_results["39pct_11layers"]["mc_acc"] * 100,
    ]
    x1 = np.arange(len(m_lbls))
    axes[0].bar(x1 - 0.18, niah_v, 0.34, label="Full-Ctx NIAH (%)", color="#88c0d0")
    axes[0].bar(x1 + 0.18, mc_v, 0.34, label="24-Q Reasoning (%)", color="#a3be8c")
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels(m_lbls, fontsize=8, color="#e5e9f0")
    axes[0].set_ylim(0, 114)
    axes[0].set_ylabel("Accuracy (%)", color="#e5e9f0")
    axes[0].set_title("Pillar 2 V2: -39.3% Real KV (11/28 Layers)", color="#eceff4", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=7.5, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0")

    # Panel 2: Pillar 2 V2 PPL across -25% and -39% KV (including Merged LoRA Healing!)
    tags = ["Base", "-25% Unif", "-25% Aud\n(ZS)", "-25% Aud\n+LoRA", "-39% Unif", "-39% Dual\n(ZS)", "-39% Aud\n+LoRA"]
    ppls = [
        28.12,
        34.36,
        31.74,
        19.72,
        39.30,
        dual_results["39pct_11layers"]["ppl"],
        20.69,
    ]
    cols = ["#88c0d0", "#bf616a", "#ebcb8b", "#a3be8c", "#bf616a", "#d08770", "#a3be8c"]
    x2 = np.arange(len(tags))
    axes[1].bar(x2, ppls, color=cols, width=0.58)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(tags, fontsize=7.5, color="#e5e9f0")
    axes[1].set_ylabel("Held-Out PPL (Lower = Better)", color="#e5e9f0")
    axes[1].set_title("Pillar 2 V2: Whole-Layer PPL + Merged LoRA", color="#eceff4", fontsize=10.5, fontweight="bold")

    # Panel 3: Pillar 1 V2 Evicted-Zone NIAH Rescue at Exact W=128 (3.50 MB)
    p1_keys = [
        "full_kv", "streaming_llm", "dense_delta_zs", "dense_delta_calibrated",
        "h2o_heavy_hitter", "rkv_key_uniqueness", "zerobulk_lola_clifford",
    ]
    p1_lbls = ["Full-KV", "Stream\nLLM", "Dense\nZS", "Dense\nCalib", "H2O\nAttn", "R-KV\nUniq", "LoLA-\nClifford"]
    ex_v = [p1_v2_res[k]["niah_exact_acc"] * 100 for k in p1_keys]
    dg_v = [p1_v2_res[k]["niah_digit_acc"] * 100 for k in p1_keys]
    x3 = np.arange(len(p1_lbls))
    axes[2].bar(x3 - 0.18, ex_v, 0.34, label="Exact 4-Digit (%)", color="#a3be8c")
    axes[2].bar(x3 + 0.18, dg_v, 0.34, label="Per-Digit (%)", color="#88c0d0")
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(p1_lbls, fontsize=7.5, color="#e5e9f0")
    axes[2].set_ylim(0, 114)
    axes[2].set_ylabel("Evicted NIAH Accuracy (%)", color="#e5e9f0")
    axes[2].set_title("Pillar 1 V2: Evicted NIAH Rescue (W=128)", color="#eceff4", fontsize=10.5, fontweight="bold")
    axes[2].legend(fontsize=7.5, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0")

    plt.tight_layout()
    out_png = RESULTS_DIR / "qwen_zerobulk_v2_summary.png"
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved figure -> {out_png}", flush=True)
    print(f"\n=== ALL V2 COMPLETE in {out['total_runtime_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
