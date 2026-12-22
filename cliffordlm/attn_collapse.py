"""Transformer Attention-Head Collapse Audit (Testing @cirnosad's Attention Claim).

Inspects every attention head (layer, head) of a trained Causal Transformer on
held-out real English validation sequences (TinyShakespeare):
  1. Measures exact R^2 variance of each head's attention matrix explained by a
     0-parameter, content-free causal Toeplitz (lag-only) kernel K(t - s).
     - High R^2 -> pure positional/wave bulk routing (no QK^T lookup needed!)
     - Low R^2  -> genuine content-dependent semantic/associative retrieval!
  2. Zero-shot replaces the top 25%, 50%, 75%, and 100% most position-dominated
     heads with their exact 0-parameter causal Toeplitz kernel (ZERO retraining)
     and measures exact validation Bits-Per-Byte (BPB) degradation.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from cliffordlm.models import CausalRoPEAttention, UnifiedCausalLM


def _eval_bpb(model: UnifiedCausalLM, val_batches: List[Tuple[torch.Tensor, torch.Tensor]]) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for xb, yb in val_batches:
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="sum")
            total_loss += float(loss.item())
            total_tokens += int(yb.numel())
    return (total_loss / max(1, total_tokens)) / math.log(2.0)


def _fit_causal_toeplitz(attn_btt: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Fit exact lag-only causal Toeplitz kernel K(t-s) (0 content dependence) to (N, T, T).

    Returns (toeplitz_matrix (T, T), r2_on_lower_triangle).
    """
    N, T, _ = attn_btt.shape
    mean_mat = attn_btt.mean(dim=0)  # (T, T)
    toep = torch.zeros((T, T), dtype=attn_btt.dtype)

    # Average along every causal diagonal lag = t - s >= 0
    for lag in range(T):
        diag_vals = torch.diagonal(mean_mat, offset=-lag)
        val = diag_vals.mean()
        idx_t = torch.arange(lag, T)
        idx_s = torch.arange(0, T - lag)
        toep[idx_t, idx_s] = val

    # Re-normalize each causal row to sum to 1 (valid probability distribution)
    row_sum = toep.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    toep = toep / row_sum

    # Compute exact R^2 across ALL individual sequences (N, T, T) on causal lower triangle
    tril_mask = torch.tril(torch.ones((T, T), dtype=torch.bool))
    actual = attn_btt[:, tril_mask]                  # (N, M)
    pred = toep[tril_mask].unsqueeze(0)              # (1, M)
    ss_res = float(((actual - pred) ** 2).sum().item())
    ss_tot = float(((actual - actual.mean()) ** 2).sum().item()) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    return toep, r2


def run_attention_collapse_audit(
    model: UnifiedCausalLM,
    val_batches: List[Tuple[torch.Tensor, torch.Tensor]],
) -> Dict[str, object]:
    """Audit all attention heads of a trained Transformer and test zero-shot Toeplitz collapse."""
    assert model.arch == "transformer"
    model.eval()

    # Clear any old overrides
    for blk in model.blocks:
        if isinstance(blk.mixer, CausalRoPEAttention):
            blk.mixer.head_override_kernels.clear()
            blk.mixer.capture_attn = True

    base_bpb = _eval_bpb(model, val_batches)

    # Collect attention tensors across validation batches
    per_layer_attns: Dict[int, List[torch.Tensor]] = {li: [] for li in range(len(model.blocks))}
    with torch.no_grad():
        for xb, _ in val_batches[:4]:  # 4 batches * 32 = 128 real English sequences!
            _ = model(xb)
            for li, blk in enumerate(model.blocks):
                if isinstance(blk.mixer, CausalRoPEAttention) and blk.mixer.last_attn_weights is not None:
                    per_layer_attns[li].append(blk.mixer.last_attn_weights)

    for blk in model.blocks:
        if isinstance(blk.mixer, CausalRoPEAttention):
            blk.mixer.capture_attn = False

    head_records = []
    toeplitz_kernels: Dict[Tuple[int, int], torch.Tensor] = {}

    for li, tensors in per_layer_attns.items():
        all_a = torch.cat(tensors, dim=0)  # (N_seq, H, T, T)
        n_heads = all_a.shape[1]
        for hi in range(n_heads):
            toep, r2 = _fit_causal_toeplitz(all_a[:, hi])
            toeplitz_kernels[(li, hi)] = toep
            # Also compute mean attention distance (lag) to characterize local vs long-range heads
            T = all_a.shape[-1]
            t_idx = torch.arange(T).view(T, 1)
            s_idx = torch.arange(T).view(1, T)
            lags = (t_idx - s_idx).clamp(min=0).float()
            mean_lag = float((all_a[:, hi].mean(0) * lags).sum(-1).mean().item())
            head_records.append(
                {
                    "layer": li,
                    "head": hi,
                    "toeplitz_r2": round(r2, 4),
                    "mean_lag": round(mean_lag, 2),
                }
            )

    # Sort heads by descending Toeplitz R^2 (most pure-bulk / position-like first)
    sorted_heads = sorted(head_records, key=lambda d: d["toeplitz_r2"], reverse=True)
    total_heads = len(sorted_heads)

    # Zero-shot replacement sweep: 0%, 25%, 50%, 75%, 100% of heads replaced!
    collapse_curve = [{"frac_replaced": 0.0, "n_replaced": 0, "val_bpb": round(base_bpb, 4), "delta_bpb": 0.0}]
    for frac in [0.25, 0.50, 0.75, 1.00]:
        k_rep = max(1, int(round(frac * total_heads)))
        for blk in model.blocks:
            if isinstance(blk.mixer, CausalRoPEAttention):
                blk.mixer.head_override_kernels.clear()
        for rec in sorted_heads[:k_rep]:
            li, hi = rec["layer"], rec["head"]
            model.blocks[li].mixer.head_override_kernels[hi] = toeplitz_kernels[(li, hi)]
        bpb = _eval_bpb(model, val_batches)
        collapse_curve.append(
            {
                "frac_replaced": frac,
                "n_replaced": k_rep,
                "val_bpb": round(bpb, 4),
                "delta_bpb": round(bpb - base_bpb, 4),
            }
        )

    # Clean up overrides after audit
    for blk in model.blocks:
        if isinstance(blk.mixer, CausalRoPEAttention):
            blk.mixer.head_override_kernels.clear()

    return {
        "base_val_bpb": round(base_bpb, 4),
        "heads_sorted_by_r2": sorted_heads,
        "mean_toeplitz_r2": round(float(np.mean([d["toeplitz_r2"] for d in sorted_heads])), 4),
        "n_heads_r2_gt_050": int(sum(1 for d in sorted_heads if d["toeplitz_r2"] > 0.50)),
        "zero_shot_collapse_curve": collapse_curve,
    }
