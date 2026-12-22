"""Unit tests for Qwen2.5-1.5B V2: Whole-Layer O(1) Collapse, Merged LoRA, and Pillar 1 NIAH Fixes."""

import numpy as np
import torch
import torch.nn as nn

from qwen_zerobulk.kv_niah_fixes import (
    DenseDeltaLayerAdapter,
    FixedBudgetKVPolicy,
    _score_evicted_tokens_query_agnostic,
)
from qwen_zerobulk.layer_surgery import (
    LoRALinearWrapper,
    ZeroBulkO1SinkWaveAttention,
    fit_o1_sink_ema_basis,
)


def test_o1_sink_ema_basis_and_lora_exact_merge():
    # 1) Synthetic pure Sink + Exp-Decay head must fit with R^2 > 0.99
    T = 32
    t_idx = torch.arange(T, dtype=torch.float32).view(T, 1)
    s_idx = torch.arange(T, dtype=torch.float32).view(1, T)
    tril = (s_idx <= t_idx).float()
    mat = 0.6 * torch.eye(T) + 0.4 * (torch.exp(-(t_idx - s_idx).clamp(min=0) / 6.0) * tril)
    mat[:, 0] += 0.8
    mat = mat / mat.sum(-1, keepdim=True)
    w5, r2 = fit_o1_sink_ema_basis(mat.unsqueeze(0).repeat(4, 1, 1))
    assert r2 > 0.99 and abs(float(w5.sum()) - 1.0) < 1e-4

    # 2) LoRA merge must produce exact numeric equivalence with 0 extra parameters!
    lin = nn.Linear(32, 32, bias=False)
    lora = LoRALinearWrapper(lin, rank=4, alpha=8.0)
    with torch.no_grad():
        lora.lora_B.normal_(0, 0.05)
    x = torch.randn(2, 8, 32)
    y_before = lora(x).detach()
    merged = lora.merge_into_base()
    y_after = merged(x).detach()
    torch.testing.assert_close(y_before, y_after, atol=1e-5, rtol=1e-5)


def test_o1_sink_wave_long_vs_short_streaming_equivalence():
    # Verify that the T <= 512 BLAS kernel path matches the T > 512 O(1) recurrent EMA path!
    class DummyCfg:
        num_attention_heads = 4
        num_key_value_heads = 2

    class DummyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = DummyCfg()
            self.head_dim = 8
            self.layer_idx = 0
            self.v_proj = nn.Linear(32, 16, bias=False)
            self.o_proj = nn.Linear(32, 32, bias=False)

    orig = DummyAttn()
    w5 = np.array([[0.5, 0.2, 0.1, 0.1, 0.1]] * 4, dtype=np.float32)
    mod = ZeroBulkO1SinkWaveAttention(orig, w5)
    x = torch.randn(1, 20, 32)
    with torch.no_grad():
        y_ker, _ = mod(x, (None, None))
        # Manually run O(1) recurrence on same V to verify exact equivalence
        v = mod.v_proj(x).view(1, 20, 2, 8).transpose(1, 2).repeat_interleave(2, dim=1)
        out = 0.5 * v[:, :, 0:1, :] + 0.2 * v
        for tau in (1.5, 6.0, 24.0):
            d = float(np.exp(-1.0 / tau))
            h = torch.zeros(1, 4, 8)
            na = 0.0
            seq = torch.empty_like(v)
            for t in range(20):
                h = d * h + v[:, :, t, :]
                na = d * na + 1.0
                seq[:, :, t, :] = h / na
            out = out + 0.1 * seq
        y_rec = mod.o_proj(out.transpose(1, 2).reshape(1, 20, 32))
    torch.testing.assert_close(y_ker, y_rec, atol=1e-5, rtol=1e-5)


def test_lola_sre_scorer_and_dense_adapter():
    B, H, M, D = 1, 2, 16, 32
    k = torch.randn(B, H, M, D)
    v = torch.randn(B, H, M, D)
    S = torch.zeros(B, H, D, D)
    # Inject a strong unique outlier needle at token index 5 (orthogonal to background!)
    k_bg = torch.ones(B, H, M, D) + 0.05 * torch.randn(B, H, M, D)
    k_bg[:, :, 5, :] = -torch.ones(B, H, D) * 2.0
    v_bg = torch.ones(B, H, M, D) * 0.2
    v_bg[:, :, 5, :] = torch.randn(B, H, D) * 3.0
    k_mean = k_bg.mean(dim=2)
    sc = _score_evicted_tokens_query_agnostic("lola_sre", k_bg, v_bg, torch.zeros(B, H, M), S, k_mean)
    # Needle at index 5 must receive the highest SRE score!
    assert int(sc[0, 0].argmax().item()) == 5

    # Dense Delta adapter write/read is finite and differentiable
    ad = DenseDeltaLayerAdapter(head_dim=D, n_q_heads=4, rank=8)
    S_new = ad.write_state(S, k, v)
    q = torch.randn(B, 4, 4, D)
    o_loc = torch.randn(B, 4, 4, D)
    out = ad.read_and_blend(o_loc, q, S_new, n_rep=2)
    assert out.shape == o_loc.shape and torch.isfinite(out).all()
    out.sum().backward()
    assert ad.raw_gate.grad is not None
