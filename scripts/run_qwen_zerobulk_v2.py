"""Controlled V2 Pretrained Qwen2.5-1.5B-Instruct Study:
  - Pillar 2 V2: Whole KV-Layer O(1) Symbolic Collapse (-25% & -39% REAL KV-Cache!)
                 + Audit-Guided vs Uniform Stride + KL-Distillation Merged LoRA Healing
                 Evaluated on PPL, Full-Context NIAH, 24-Q MC Reasoning, and Prefill Latency!
  - Pillar 1 V2: Fixing Crashing Evicted NIAH Under IDENTICAL Fixed KV Budget (W=128 = 3.50 MB):
                 Full-KV vs StreamingLLM vs Dense Delta (Zero-Shot & Calibrated)
                 vs H2O Heavy-Hitter vs R-KV Key-Uniqueness vs ZeroBulk LoLA-Clifford (SRE)!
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


def main() -> None:
    torch.set_num_threads(4)
    t0 = time.perf_counter()

    print("=" * 82, flush=True)
    print("QWEN2.5-1.5B-INSTRUCT V2: WHOLE-LAYER O(1) SURGERY + EVICTED NIAH FIXES", flush=True)
    print("=" * 82, flush=True)
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=torch.float32)
    model.eval()
    print(f"Loaded {model_id} in {time.perf_counter() - t0:.1f}s", flush=True)

    results: dict[str, object] = {"model": model_id}

    # =========================================================================
    # PART A — PILLAR 2 V2: WHOLE KV-LAYER O(1) SYMBOLIC COLLAPSE + MERGED LORA
    # =========================================================================
    print("\n" + "=" * 82, flush=True)
    print("PILLAR 2 V2: WHOLE KV-LAYER O(1) COLLAPSE (-25% / -39% REAL KV) + MERGED LORA", flush=True)
    print("=" * 82, flush=True)

    # Disjoint calibration (audit), distillation (LoRA healing), and held-out eval passages!
    calib_seqs = _load_real_english_passages(tokenizer, n_seqs=4, seq_len=128)
    distill_seqs = _load_real_english_passages(tokenizer, n_seqs=8, seq_len=96)[4:8]
    eval_seqs_p2 = _load_real_english_passages(tokenizer, n_seqs=6, seq_len=192)[4:6]

    audit = audit_whole_layers_o1(model, calib_seqs)
    layer_w = audit["layer_weights"]
    sorted_layer_ids = [r["layer"] for r in audit["layers_sorted"]]
    print(f"  Whole-Layer O(1) Sink+EMA Audit Mean R^2 = {audit['mean_o1_r2_all_layers']}", flush=True)
    print(f"  Top-11 Most Positional Layers (Protected L27={ [r['mean_o1_sink_ema_r2'] for r in audit['layers_sorted'] if r['layer']==27][0] }): {sorted_layer_ids[:11]}", flush=True)

    # 1) Full Pretrained Baseline (0 layers collapsed)
    base_eval = evaluate_collapsed_suite(model, tokenizer, eval_seqs_p2, n_collapsed_layers=0)
    print(
        f"  [00/28 -0.0% KV] Full Qwen2.5-1.5B      | PPL={base_eval['ppl']:6.2f} | NIAH={base_eval['niah_exact_acc']*100:5.1f}% "
        f"| MC={base_eval['mc_correct']} ({base_eval['mc_acc']*100:5.1f}%) | 65K KV={base_eval['kv_65k_mb_fp16']:6.1f} MB | {base_eval['prefill_256_ms']:6.0f} ms",
        flush=True,
    )

    p2_runs = {"full_baseline": base_eval}

    # 2) Compare -25% (7/28 layers) and -39.3% (11/28 layers): Uniform Stride vs Audit-Guided ZS vs Audit-Guided + Merged LoRA!
    for k_layers, uniform_ids, tag in [
        (7, [3, 7, 11, 15, 19, 23, 27], "25pct_7layers"),
        (11, [2, 5, 7, 10, 12, 15, 17, 20, 22, 25, 27], "39pct_11layers"),
    ]:
        audit_ids = sorted_layer_ids[:k_layers]

        # (a) Naive Uniform Layer-Stride Zero-Shot
        orig_u = apply_whole_layer_collapse(model, uniform_ids, layer_w)
        ev_u = evaluate_collapsed_suite(model, tokenizer, eval_seqs_p2, n_collapsed_layers=k_layers)
        restore_layers(model, orig_u)
        print(
            f"  [{k_layers:02d}/28 -{ev_u['kv_reduction_pct']:4.1f}% KV] Uniform Stride (ZS)  | PPL={ev_u['ppl']:6.2f} | NIAH={ev_u['niah_exact_acc']*100:5.1f}% "
            f"| MC={ev_u['mc_correct']} ({ev_u['mc_acc']*100:5.1f}%) | 65K KV={ev_u['kv_65k_mb_fp16']:6.1f} MB | {ev_u['prefill_256_ms']:6.0f} ms",
            flush=True,
        )

        # (b) Audit-Guided Zero-Bulk Zero-Shot
        orig_a = apply_whole_layer_collapse(model, audit_ids, layer_w)
        ev_a = evaluate_collapsed_suite(model, tokenizer, eval_seqs_p2, n_collapsed_layers=k_layers)
        restore_layers(model, orig_a)
        print(
            f"  [{k_layers:02d}/28 -{ev_a['kv_reduction_pct']:4.1f}% KV] Audit-Guided (ZS)    | PPL={ev_a['ppl']:6.2f} | NIAH={ev_a['niah_exact_acc']*100:5.1f}% "
            f"| MC={ev_a['mc_correct']} ({ev_a['mc_acc']*100:5.1f}%) | 65K KV={ev_a['kv_65k_mb_fp16']:6.1f} MB | {ev_a['prefill_256_ms']:6.0f} ms",
            flush=True,
        )

        # (c) Audit-Guided Zero-Bulk + Fast KL-Distillation Merged LoRA Healing (0 extra inference params!)
        heal_state = heal_collapsed_model_with_merged_lora(
            model, audit_ids, layer_w, distill_seqs, rank=8, steps=16, lr=1.5e-3
        )
        ev_h = evaluate_collapsed_suite(model, tokenizer, eval_seqs_p2, n_collapsed_layers=k_layers)
        ev_h["heal_sec"] = heal_state["heal_sec"]
        ev_h["lora_trainable_params"] = heal_state["lora_trainable_params"]
        ev_h["extra_inference_params"] = 0
        undo_healed_collapse(model, heal_state)
        print(
            f"  [{k_layers:02d}/28 -{ev_h['kv_reduction_pct']:4.1f}% KV] Audit + Merged LoRA  | PPL={ev_h['ppl']:6.2f} | NIAH={ev_h['niah_exact_acc']*100:5.1f}% "
            f"| MC={ev_h['mc_correct']} ({ev_h['mc_acc']*100:5.1f}%) | heal={ev_h['heal_sec']:.0f}s | {ev_h['prefill_256_ms']:6.0f} ms",
            flush=True,
        )

        p2_runs[tag] = {
            "audit_layer_ids": audit_ids,
            "uniform_layer_ids": uniform_ids,
            "uniform_zs": ev_u,
            "audit_zs": ev_a,
            "audit_healed_merged_lora": ev_h,
        }

    results["pillar2_v2_whole_layer_surgery"] = {
        "mean_o1_r2_all_layers": audit["mean_o1_r2_all_layers"],
        "layers_sorted": audit["layers_sorted"],
        "runs": p2_runs,
    }

    # =========================================================================
    # PART B — PILLAR 1 V2: FIXING CRASHING EVICTED NIAH AT EXACT W=128 (3.50 MB)
    # =========================================================================
    print("\n" + "=" * 82, flush=True)
    print("PILLAR 1 V2: FIXING EVICTED NIAH UNDER IDENTICAL W=128 (3.50 MB FP16) BUDGET", flush=True)
    print("=" * 82, flush=True)

    ppl_seqs_p1 = _load_real_english_passages(tokenizer, n_seqs=2, seq_len=320)

    # First calibrate LoLCATs-style pure-dense Delta-Rule adapters (strictly 0 sparse tokens!)
    print("  Calibrating LoLCATs-style Pure-Dense Delta-Rule adapters (0 sparse tokens, seed=999 train)...", flush=True)
    dense_adapters, cal_info = calibrate_dense_delta_adapters(model, tokenizer, window_size=128, steps=14, lr=4e-3)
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

    results["pillar1_v2_niah_fixes"] = {
        "dense_calibration_info": cal_info,
        "methods": p1_v2_res,
    }
    results["total_runtime_sec"] = round(time.perf_counter() - t0, 1)

    out_json = RESULTS_DIR / "v2_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved JSON -> {out_json}", flush=True)

    # =========================================================================
    # Generate Crisp 3-Panel V2 Summary Figure
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), dpi=140)
    fig.patch.set_facecolor("#0f1117")
    for ax in axes:
        ax.set_facecolor("#171b24")
        ax.tick_params(colors="#d8dee9", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#3b4252")

    # Panel 1: Pillar 2 V2 Whole-Layer Collapse PPL (Uniform vs Audit ZS vs Audit + Merged LoRA)
    tags = ["Base\n(0% KV)", "-25% KV\n(7/28 L)", "-39% KV\n(11/28 L)"]
    x1 = np.arange(len(tags))
    unif_p = [base_eval["ppl"], p2_runs["25pct_7layers"]["uniform_zs"]["ppl"], p2_runs["39pct_11layers"]["uniform_zs"]["ppl"]]
    aud_p = [base_eval["ppl"], p2_runs["25pct_7layers"]["audit_zs"]["ppl"], p2_runs["39pct_11layers"]["audit_zs"]["ppl"]]
    heal_p = [base_eval["ppl"], p2_runs["25pct_7layers"]["audit_healed_merged_lora"]["ppl"], p2_runs["39pct_11layers"]["audit_healed_merged_lora"]["ppl"]]
    axes[0].bar(x1 - 0.25, unif_p, 0.23, label="Uniform Stride (ZS)", color="#bf616a")
    axes[0].bar(x1, aud_p, 0.23, label="Audit-Guided O(1) (ZS)", color="#ebcb8b")
    axes[0].bar(x1 + 0.25, heal_p, 0.23, label="Audit + Merged LoRA", color="#a3be8c")
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels(tags, fontsize=8.5, color="#e5e9f0")
    axes[0].set_ylabel("Held-Out PPL (Lower = Better)", color="#e5e9f0")
    axes[0].set_title("Pillar 2 V2: Whole-Layer Real KV Deletion", color="#eceff4", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=7.5, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0")

    # Panel 2: Pillar 2 V2 Downstream Preservation (NIAH + 24-Q MC Reasoning after -25%/-39% KV!)
    m_lbls = ["Full\nBase", "-25% Unif\n(ZS)", "-25% Aud\n+LoRA", "-39% Unif\n(ZS)", "-39% Aud\n+LoRA"]
    niah_v = [
        base_eval["niah_exact_acc"] * 100,
        p2_runs["25pct_7layers"]["uniform_zs"]["niah_exact_acc"] * 100,
        p2_runs["25pct_7layers"]["audit_healed_merged_lora"]["niah_exact_acc"] * 100,
        p2_runs["39pct_11layers"]["uniform_zs"]["niah_exact_acc"] * 100,
        p2_runs["39pct_11layers"]["audit_healed_merged_lora"]["niah_exact_acc"] * 100,
    ]
    mc_v = [
        base_eval["mc_acc"] * 100,
        p2_runs["25pct_7layers"]["uniform_zs"]["mc_acc"] * 100,
        p2_runs["25pct_7layers"]["audit_healed_merged_lora"]["mc_acc"] * 100,
        p2_runs["39pct_11layers"]["uniform_zs"]["mc_acc"] * 100,
        p2_runs["39pct_11layers"]["audit_healed_merged_lora"]["mc_acc"] * 100,
    ]
    x2 = np.arange(len(m_lbls))
    axes[1].bar(x2 - 0.18, niah_v, 0.34, label="Full-Ctx NIAH (%)", color="#88c0d0")
    axes[1].bar(x2 + 0.18, mc_v, 0.34, label="24-Q Reasoning (%)", color="#a3be8c")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(m_lbls, fontsize=7.5, color="#e5e9f0")
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Accuracy (%)", color="#e5e9f0")
    axes[1].set_title("Pillar 2 V2: NIAH & Reasoning Survival", color="#eceff4", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=7.5, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0")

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
    axes[2].set_ylim(0, 112)
    axes[2].set_ylabel("Evicted NIAH Accuracy (%)", color="#e5e9f0")
    axes[2].set_title("Pillar 1 V2: Evicted NIAH Rescue (W=128)", color="#eceff4", fontsize=10.5, fontweight="bold")
    axes[2].legend(fontsize=7.5, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0")

    plt.tight_layout()
    out_png = RESULTS_DIR / "qwen_zerobulk_v2_summary.png"
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved figure -> {out_png}", flush=True)
    print(f"\n=== ALL V2 STUDIES COMPLETE in {results['total_runtime_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
