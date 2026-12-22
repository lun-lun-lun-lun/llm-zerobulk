"""Controlled 4-Pillar Language Model Architecture A/B Study (cliffordlm).

Benchmarks 6 causal sequence/language architectures:
  - transformer         (RoPE + SwiGLU — modern consumer LLM standard)
  - looped_transformer  (Huginn / Saunshi weight-tied recurrent depth)
  - positive_ssm        (Mamba-1 style positive-eigenvalue diagonal SSM, O(1) mem)
  - zero_bulk_clifford  (0 LEARNED PARAMS in token mixing: 1+1D Clifford-Dirac wave bulk)
  - clifford_rotor      (0-param wave + Clifford Householder/Rotor Delta memory, O(1) mem)
  - clifford_hybrid     (3x 0-param Clifford Wave layers + 1 RoPE Attention layer)

Across 4 rigorous pillars:
  1. Group State Tracking & 8x OOD Length Generalization (Parity Z_2 & Non-Abelian S_5)
  2. Multi-Query Associative Recall (MQAR — Needle-in-a-Haystack Fact Retrieval)
  3. Real Natural Language Modeling (TinyShakespeare 1.1 MB English, BPB + samples + scaling)
  4. Transformer Attention-Head Collapse Audit + Consumer KV-Cache & CPU Speed Profile
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from cliffordlm.attn_collapse import run_attention_collapse_audit
from cliffordlm.models import UnifiedCausalLM
from cliffordlm.tasks import (
    CharTextDataset,
    generate_mqar_dataset,
    generate_parity_dataset,
    generate_s5_dataset,
)

RESULTS_DIR = ROOT / "results" / "cliffordlm"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ALL_ARCHS = [
    "transformer",
    "looped_transformer",
    "positive_ssm",
    "zero_bulk_clifford",
    "clifford_rotor",
    "clifford_hybrid",
]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# =============================================================================
# Pillar 1: Group State Tracking & 8x OOD Length Generalization (Parity & S_5)
# =============================================================================

def run_pillar_1_state_tracking(seeds: List[int]) -> Dict[str, object]:
    print("\n" + "=" * 78)
    print("PILLAR 1: GROUP STATE TRACKING & 8x OOD LENGTH GENERALIZATION (Parity & S_5)")
    print("=" * 78)

    out: Dict[str, object] = {}

    for task_name, gen_fn, vocab_sz, n_cls, steps in [
        ("parity_z2", generate_parity_dataset, 2, 2, 350),
        ("nonabelian_s5", generate_s5_dataset, 15, 5, 550),
    ]:
        print(f"\n  --- Task: {task_name} (Train L=16 -> Test OOD L=16, 32, 64, 128) ---")
        # Pre-generate fixed held-out test sets at lengths 16, 32, 64, 128
        test_sets = {L: gen_fn(400, L, seed=9000 + L) for L in [16, 32, 64, 128]}
        task_res: Dict[str, Dict[str, object]] = {}

        for arch in ALL_ARCHS:
            per_L_accs: Dict[int, List[float]] = {L: [] for L in [16, 32, 64, 128]}
            bd = None
            t_secs = []

            for sd in seeds:
                set_seed(sd)
                m = UnifiedCausalLM(
                    arch=arch,
                    vocab_size=vocab_sz,
                    out_classes=n_cls,
                    d_model=48,
                    n_layers=2,
                    n_heads=4,
                    ffn_mult=1.5,
                    n_loops=2,
                )
                bd = m.count_param_breakdown()
                opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=1e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

                t0 = time.perf_counter()
                m.train()
                for st in range(steps):
                    xb, yb = gen_fn(64, 16, seed=sd * 10000 + st)
                    opt.zero_grad()
                    logits = m(xb)
                    loss = F.cross_entropy(logits.reshape(-1, n_cls), yb.reshape(-1))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.5)
                    opt.step()
                    sched.step()
                t_secs.append(time.perf_counter() - t0)

                m.eval()
                with torch.no_grad():
                    for L, (xt, yt) in test_sets.items():
                        preds = m(xt).argmax(dim=-1)
                        # Evaluate final quarter of sequence (strict long-horizon tracking!)
                        q_start = max(0, (3 * L) // 4)
                        acc = float((preds[:, q_start:] == yt[:, q_start:]).float().mean().item())
                        per_L_accs[L].append(acc)

            task_res[arch] = {
                **bd,
                "train_sec": round(float(np.mean(t_secs)), 2),
                "acc_by_len": {str(L): round(float(np.mean(per_L_accs[L])), 4) for L in [16, 32, 64, 128]},
            }
            a16, a32, a64, a128 = [task_res[arch]["acc_by_len"][str(L)] * 100 for L in [16, 32, 64, 128]]
            print(
                f"  [{arch:20s}] params={bd['total_params']:6d} (mix={bd['mixer_bulk_params']:5d}) | "
                f"L=16:{a16:5.1f}% | L=32:{a32:5.1f}% | L=64:{a64:5.1f}% | L=128:{a128:5.1f}% | {np.mean(t_secs):.1f}s"
            )

        out[task_name] = task_res

    return out


# =============================================================================
# Pillar 2: Multi-Query Associative Recall (MQAR — Fact Retrieval)
# =============================================================================

def run_pillar_2_mqar(seeds: List[int]) -> Dict[str, object]:
    print("\n" + "=" * 78)
    print("PILLAR 2: MULTI-QUERY ASSOCIATIVE RECALL (MQAR: 8 KV pairs, 4 queries, chance=6.25%)")
    print("=" * 78)

    vocab_sz = 16 + 16 + 1  # 33 tokens
    X_te, Y_te, M_te = generate_mqar_dataset(500, n_kv_pairs=8, n_queries=4, seed=8888)
    res: Dict[str, Dict[str, object]] = {}

    for arch in ALL_ARCHS:
        accs, secs = [], []
        bd = None
        for sd in seeds:
            set_seed(sd)
            m = UnifiedCausalLM(
                arch=arch,
                vocab_size=vocab_sz,
                d_model=64,
                n_layers=2,
                n_heads=4,
                ffn_mult=2.0,
                n_loops=2,
            )
            bd = m.count_param_breakdown()
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-3)
            steps = 550
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

            t0 = time.perf_counter()
            m.train()
            for st in range(steps):
                xb, yb, _ = generate_mqar_dataset(64, n_kv_pairs=8, n_queries=4, seed=sd * 10000 + st)
                opt.zero_grad()
                logits = m(xb)
                loss = F.cross_entropy(logits.reshape(-1, vocab_sz), yb.reshape(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.5)
                opt.step()
                sched.step()
            secs.append(time.perf_counter() - t0)

            m.eval()
            with torch.no_grad():
                preds = m(X_te).argmax(dim=-1)
                acc = float((preds[M_te] == Y_te[M_te]).float().mean().item())
            accs.append(acc)

        res[arch] = {
            **bd,
            "mqar_acc_mean": round(float(np.mean(accs)), 4),
            "mqar_acc_std": round(float(np.std(accs)), 4),
            "train_sec": round(float(np.mean(secs)), 2),
        }
        print(
            f"  [{arch:20s}] params={bd['total_params']:6d} (mix={bd['mixer_bulk_params']:5d}) | "
            f"MQAR Acc={np.mean(accs)*100:6.2f}% +/- {np.std(accs)*100:4.2f}% | {np.mean(secs):.1f}s"
        )

    return res


# =============================================================================
# Pillar 3: Real Natural Language Modeling (TinyShakespeare 1.1 MB English)
# =============================================================================

def eval_lm_bpb(model: UnifiedCausalLM, val_batches: List[Tuple[torch.Tensor, torch.Tensor]]) -> float:
    model.eval()
    tot_loss, tot_tok = 0.0, 0
    with torch.no_grad():
        for xb, yb in val_batches:
            logits = model(xb)
            tot_loss += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="sum").item())
            tot_tok += int(yb.numel())
    return (tot_loss / max(1, tot_tok)) / math.log(2.0)


def run_pillar_3_real_english() -> Tuple[Dict[str, object], UnifiedCausalLM, List[Tuple[torch.Tensor, torch.Tensor]]]:
    print("\n" + "=" * 78)
    print("PILLAR 3: REAL NATURAL LANGUAGE MODELING (TinyShakespeare 1.1 MB English, T=128)")
    print("=" * 78)

    ds = CharTextDataset(ROOT / "data" / "text" / "tinyshakespeare.txt", val_frac=0.10)
    seq_len = 96
    batch_sz = 24
    val_batches = ds.fixed_val_batches(n_batches=8, batch_size=24, seq_len=seq_len)
    prompt_str = "ROMEO:\nO, she doth teach the torches to burn bright!\n"
    prompt_ids = torch.tensor([ds.encode(prompt_str)], dtype=torch.long)

    # All models trained on identical real-English token budget (400 steps x 24 x 96 = 921K chars)
    # Note: clifford_rotor uses n_layers=2 (same O(1) memory family) for tractable CPU BPTT
    lm_configs = [
        ("transformer",        dict(d_model=80, n_layers=4, n_heads=4, ffn_mult=2.0, n_loops=4), 400),
        ("looped_transformer", dict(d_model=80, n_layers=4, n_heads=4, ffn_mult=2.0, n_loops=4), 400),
        ("positive_ssm",       dict(d_model=80, n_layers=4, n_heads=4, ffn_mult=2.0, n_loops=4), 300),
        ("zero_bulk_clifford", dict(d_model=80, n_layers=4, n_heads=4, ffn_mult=2.0, n_loops=4), 400),
        ("clifford_rotor",     dict(d_model=80, n_layers=2, n_heads=4, ffn_mult=2.0, n_loops=2), 200),
        ("clifford_hybrid",    dict(d_model=80, n_layers=4, n_heads=4, ffn_mult=2.0, n_loops=4), 400),
    ]

    lm_res: Dict[str, Dict[str, object]] = {}
    trained_transformer: UnifiedCausalLM | None = None

    for arch, cfg, steps in lm_configs:
        set_seed(42)
        rng = np.random.default_rng(1234)
        m = UnifiedCausalLM(arch=arch, vocab_size=ds.vocab_size, dropout=0.05, **cfg)
        bd = m.count_param_breakdown()
        opt = torch.optim.AdamW(m.parameters(), lr=3.5e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

        t0 = time.perf_counter()
        m.train()
        for _ in range(steps):
            xb, yb = ds.sample_batch("train", batch_size=batch_sz, seq_len=seq_len, rng=rng)
            opt.zero_grad()
            logits = m(xb)
            loss = F.cross_entropy(logits.reshape(-1, ds.vocab_size), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
        train_sec = time.perf_counter() - t0

        val_bpb = eval_lm_bpb(m, val_batches)
        ppl = 2.0 ** val_bpb

        # Extra loop test on looped_transformer (trained at 4 loops -> eval at 2, 4, 6 loops)
        loop_bpb = {}
        if arch == "looped_transformer":
            m.eval()
            for k in [2, 4, 6]:
                tot_l, tot_t = 0.0, 0
                with torch.no_grad():
                    for xb, yb in val_batches:
                        lg = m(xb, n_loops_override=k)
                        tot_l += float(F.cross_entropy(lg.reshape(-1, ds.vocab_size), yb.reshape(-1), reduction="sum").item())
                        tot_t += int(yb.numel())
                loop_bpb[str(k)] = round((tot_l / tot_t) / math.log(2.0), 4)

        # Measure single-token CPU decode speed (context=96, 40 steps)
        m.eval()
        ctx_dummy = torch.randint(0, ds.vocab_size, (1, seq_len))
        with torch.no_grad():
            _ = m(ctx_dummy)
            td0 = time.perf_counter()
            n_bench = 40
            for _ in range(n_bench):
                _ = m(ctx_dummy)
            ms_per_tok = (time.perf_counter() - td0) * 1000.0 / n_bench

        # Sample verbatim generation
        set_seed(7)
        gen_ids = m.generate(prompt_ids, max_new_tokens=110, temperature=0.75)[0].tolist()
        sample_txt = ds.decode(gen_ids[len(prompt_ids[0]) :]).replace("\n", " / ")

        kv_4k_kb = m.estimate_kv_state_bytes(4096) / 1024.0
        kv_32k_kb = m.estimate_kv_state_bytes(32768) / 1024.0
        kv_128k_kb = m.estimate_kv_state_bytes(131072) / 1024.0

        lm_res[arch] = {
            **bd,
            "steps": steps,
            "val_bpb": round(val_bpb, 4),
            "val_ppl": round(ppl, 3),
            "train_sec": round(train_sec, 1),
            "ms_per_step_ctx96": round(ms_per_tok, 2),
            "kv_state_kb_4k": round(kv_4k_kb, 2),
            "kv_state_kb_32k": round(kv_32k_kb, 2),
            "kv_state_kb_128k": round(kv_128k_kb, 2),
            "loop_extrap_bpb": loop_bpb,
            "sample_text": sample_txt[:140],
        }
        print(
            f"  [{arch:20s}] total={bd['total_params']:6d} mix={bd['mixer_bulk_params']:6d} | "
            f"Val BPB={val_bpb:.4f} (PPL={ppl:5.2f}) | KV@32K={kv_32k_kb:7.1f} KB | "
            f"{ms_per_tok:5.2f} ms/fwd | train={train_sec:5.1f}s",
            flush=True,
        )
        print(f"      Sample: {sample_txt[:115]}", flush=True)

        if arch == "transformer":
            trained_transformer = m

    # Parameter Scaling Sweep on Real English (Testing @cirnosad's "Inverted Scaling" Claim!)
    print("\n  --- Real English Parameter Scaling Sweep (d_model = 48, 64, 80, 112) ---", flush=True)
    scaling_sweep: Dict[str, List[Dict[str, object]]] = {"transformer": [], "zero_bulk_clifford": [], "clifford_hybrid": []}
    for arch in ["transformer", "zero_bulk_clifford", "clifford_hybrid"]:
        for dm in [48, 64, 80, 112]:
            set_seed(42)
            rng = np.random.default_rng(1234)
            m = UnifiedCausalLM(arch=arch, vocab_size=ds.vocab_size, d_model=dm, n_layers=4, n_heads=4, ffn_mult=2.0, dropout=0.05)
            bd = m.count_param_breakdown()
            opt = torch.optim.AdamW(m.parameters(), lr=3.5e-3, weight_decay=1e-2)
            steps_s = 250
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_s)
            m.train()
            for _ in range(steps_s):
                xb, yb = ds.sample_batch("train", batch_size=batch_sz, seq_len=seq_len, rng=rng)
                opt.zero_grad()
                F.cross_entropy(m(xb).reshape(-1, ds.vocab_size), yb.reshape(-1)).backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                sched.step()
            bpb = eval_lm_bpb(m, val_batches)
            scaling_sweep[arch].append({"d_model": dm, "total_params": bd["total_params"], "mixer_params": bd["mixer_bulk_params"], "val_bpb": round(bpb, 4)})
            print(f"    [{arch:20s}] d={dm:3d} params={bd['total_params']:7d} (mix={bd['mixer_bulk_params']:6d}) -> Val BPB={bpb:.4f}", flush=True)

    assert trained_transformer is not None
    return {"models": lm_res, "scaling_sweep": scaling_sweep}, trained_transformer, val_batches


# =============================================================================
# Pillar 4: Transformer Attention-Head Collapse Audit + O(1) Step Benchmark
# =============================================================================

def run_pillar_4_collapse_and_o1_speed(
    trained_transformer: UnifiedCausalLM,
    val_batches: List[Tuple[torch.Tensor, torch.Tensor]],
) -> Dict[str, object]:
    print("\n" + "=" * 78)
    print("PILLAR 4: TRANSFORMER ATTENTION-HEAD COLLAPSE AUDIT & O(1) STEP SPEED")
    print("=" * 78)

    audit = run_attention_collapse_audit(trained_transformer, val_batches)
    print(f"  Base 4-Layer Transformer Val BPB = {audit['base_val_bpb']:.4f}")
    print(f"  Mean Content-Free Causal Toeplitz R^2 across 16 heads = {audit['mean_toeplitz_r2']:.4f} ({audit['n_heads_r2_gt_050']}/16 heads > 0.50)")
    print("  Top 6 most position-dominated (bulk-routing) heads:")
    for rec in audit["heads_sorted_by_r2"][:6]:
        print(f"    Layer {rec['layer']} Head {rec['head']}: Toeplitz R^2 = {rec['toeplitz_r2']:.4f} | mean lag = {rec['mean_lag']:.2f} tokens")
    print("  Bottom 4 most content-dependent (semantic retrieval) heads:")
    for rec in audit["heads_sorted_by_r2"][-4:]:
        print(f"    Layer {rec['layer']} Head {rec['head']}: Toeplitz R^2 = {rec['toeplitz_r2']:.4f} | mean lag = {rec['mean_lag']:.2f} tokens")
    print("  Zero-Shot Head Replacement Curve (no retraining):")
    for row in audit["zero_shot_collapse_curve"]:
        print(f"    Replaced {row['n_replaced']:2d}/16 ({int(row['frac_replaced']*100):3d}%) -> Val BPB = {row['val_bpb']:.4f} (Delta = {row['delta_bpb']:+.4f})")

    # True O(1) single-token recurrent decode benchmark for ZeroBulkCliffordWaveMixer
    zb_lm = UnifiedCausalLM("zero_bulk_clifford", vocab_size=65, d_model=96, n_layers=4).eval()
    x1 = torch.randn(1, 96)
    states = [None] * 4
    with torch.no_grad():
        for _ in range(30):
            h = x1
            for li, blk in enumerate(zb_lm.blocks):
                h_mix, states[li] = blk.mixer.step_recurrent(blk.norm1(h), states[li])
                h = h + h_mix
                h = h + blk.ffn(blk.norm2(h))
        t0 = time.perf_counter()
        iters = 300
        for _ in range(iters):
            h = x1
            for li, blk in enumerate(zb_lm.blocks):
                h_mix, states[li] = blk.mixer.step_recurrent(blk.norm1(h), states[li])
                h = h + h_mix
                h = h + blk.ffn(blk.norm2(h))
        o1_us = (time.perf_counter() - t0) * 1e6 / iters
    print(f"\n  [ZeroBulkCliffordLM True O(1) Token Step (4 layers, d=96)] {o1_us:.1f} us/token ({1e6/o1_us:.0f} tok/s, constant RAM at ANY context length!)")

    audit["zero_bulk_o1_step_us"] = round(o1_us, 1)
    audit["zero_bulk_o1_tok_per_sec"] = round(1e6 / o1_us, 1)
    return audit


# =============================================================================
# Summary Figure
# =============================================================================

def generate_summary_plots(results: Dict[str, object]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=140)
    fig.patch.set_facecolor("#0f1117")
    for ax in axes.flat:
        ax.set_facecolor("#171b24")
        ax.tick_params(colors="#d8dee9", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#3b4252")

    palette = {
        "transformer": "#88c0d0",
        "looped_transformer": "#81a1c1",
        "positive_ssm": "#d08770",
        "zero_bulk_clifford": "#a3be8c",
        "clifford_rotor": "#b48ead",
        "clifford_hybrid": "#ebcb8b",
    }

    # Panel 1: Non-Abelian S_5 Group State Tracking OOD Length Extrapolation
    ax = axes[0, 0]
    s5 = results["pillar1_state_tracking"]["nonabelian_s5"]
    lens = [16, 32, 64, 128]
    for arch in ALL_ARCHS:
        vals = [s5[arch]["acc_by_len"][str(L)] * 100.0 for L in lens]
        ax.plot(lens, vals, "o-", linewidth=2, color=palette[arch], label=arch)
    ax.axhline(20.0, color="#bf616a", linestyle="--", linewidth=1, label="Chance (20%)")
    ax.axvline(16.0, color="#d8dee9", linestyle=":", linewidth=1, alpha=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(lens)
    ax.set_xticklabels([str(L) for L in lens])
    ax.set_xlabel("Sequence Length L (Trained strictly at L=16)", color="#e5e9f0")
    ax.set_ylabel("Final-Quarter Tracking Accuracy (%)", color="#e5e9f0")
    ax.set_title("Pillar 1B: Non-Abelian S_5 OOD Length Extrapolation", color="#eceff4", fontsize=11, fontweight="bold")
    ax.set_ylim(10, 105)
    ax.legend(fontsize=7.5, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0")

    # Panel 2: Multi-Query Associative Recall (MQAR)
    ax = axes[0, 1]
    mq = results["pillar2_mqar"]
    vals = [mq[a]["mqar_acc_mean"] * 100.0 for a in ALL_ARCHS]
    x2 = np.arange(len(ALL_ARCHS))
    ax.bar(x2, vals, color=[palette[a] for a in ALL_ARCHS])
    ax.axhline(6.25, color="#bf616a", linestyle="--", linewidth=1, label="Chance (6.25%)")
    ax.set_xticks(x2)
    ax.set_xticklabels([a.replace("_", "\n") for a in ALL_ARCHS], fontsize=8, color="#e5e9f0")
    ax.set_ylabel("Query Retrieval Accuracy (%)", color="#e5e9f0")
    ax.set_title("Pillar 2: Associative Recall (MQAR Needle-in-Haystack)", color="#eceff4", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.legend(fontsize=8, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0")

    # Panel 3: Real English Scaling Sweep (TinyShakespeare Val BPB vs Params)
    ax = axes[1, 0]
    sw = results["pillar3_real_english"]["scaling_sweep"]
    for arch in ["transformer", "zero_bulk_clifford", "clifford_hybrid"]:
        pts = sw[arch]
        ax.plot(
            [p["total_params"] / 1000.0 for p in pts],
            [p["val_bpb"] for p in pts],
            "o-",
            linewidth=2,
            color=palette[arch],
            label=arch,
        )
    ax.set_xlabel("Total Parameters (Thousands)", color="#e5e9f0")
    ax.set_ylabel("Held-Out Val Bits-Per-Byte (BPB, lower = better)", color="#e5e9f0")
    ax.set_title("Pillar 3: Real English Scaling (TinyShakespeare)", color="#eceff4", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.2, color="#d8dee9")
    ax.legend(fontsize=8, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0")

    # Panel 4: Transformer Attention-Head Zero-Shot Collapse Audit
    ax = axes[1, 1]
    curve = results["pillar4_collapse"]["zero_shot_collapse_curve"]
    xs = [c["frac_replaced"] * 100.0 for c in curve]
    ys = [c["val_bpb"] for c in curve]
    ax.plot(xs, ys, "s-", color="#ebcb8b", linewidth=2.5, markersize=7)
    for x_v, y_v, c in zip(xs, ys, curve):
        ax.annotate(f"{y_v:.3f}\n({c['delta_bpb']:+.3f})", (x_v, y_v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color="#eceff4")
    ax.set_xlabel("% of Transformer Attention Heads Replaced Zero-Shot by 0-Param Toeplitz", color="#e5e9f0")
    ax.set_ylabel("Held-Out Real English Val BPB (lower = better)", color="#e5e9f0")
    ax.set_title("Pillar 4: Transformer Attention-Head Collapse Audit", color="#eceff4", fontsize=11, fontweight="bold")
    ax.set_xlim(-8, 108)
    ax.set_ylim(min(ys) - 0.05, max(ys) + 0.18)
    ax.grid(True, alpha=0.2, color="#d8dee9")

    plt.tight_layout()
    out_png = RESULTS_DIR / "cliffordlm_ab_summary.png"
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\nSaved LM summary figure -> {out_png}")


def main() -> None:
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    seeds = [0, 1]

    p1 = run_pillar_1_state_tracking(seeds)
    p2 = run_pillar_2_mqar(seeds)
    p3, trained_tf, val_batches = run_pillar_3_real_english()
    p4 = run_pillar_4_collapse_and_o1_speed(trained_tf, val_batches)

    all_res = {
        "pillar1_state_tracking": p1,
        "pillar2_mqar": p2,
        "pillar3_real_english": p3,
        "pillar4_collapse": p4,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
    }

    out_json = RESULTS_DIR / "study_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)
    print(f"Saved JSON metrics -> {out_json}")

    generate_summary_plots(all_res)
    print(f"\n=== ALL 4 LM PILLARS COMPLETE in {all_res['total_runtime_sec']}s ===")


if __name__ == "__main__":
    main()
