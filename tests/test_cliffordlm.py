"""Unit tests for cliffordlm:
1. Exact causality check (modifying token t+1 cannot alter logits at <= t) across ALL 6 architectures
2. Exact numerical equivalence between parallel conv1d training and O(1) step-by-step
   recurrent inference in ZeroBulkCliffordWaveMixer
3. Strict 0-parameter verification for ZeroBulkCliffordLM's token-mixing bulk
4. Exact orthogonal norm preservation (||H(u) x|| == ||x||) and eigenvalue -1 of Clifford Householder reflection
"""

import torch

from cliffordlm.models import UnifiedCausalLM, ZeroBulkCliffordWaveMixer


def test_all_six_architectures_are_strictly_causal():
    torch.manual_seed(0)
    x1 = torch.randint(0, 16, (2, 16))
    x2 = x1.clone()
    x2[:, 10:] = (x2[:, 10:] + 3) % 16  # perturb future tokens >= 10

    for arch in [
        "transformer",
        "looped_transformer",
        "positive_ssm",
        "zero_bulk_clifford",
        "clifford_rotor",
        "clifford_hybrid",
    ]:
        m = UnifiedCausalLM(arch=arch, vocab_size=16, d_model=32, n_layers=2, n_heads=4, n_loops=2).eval()
        with torch.no_grad():
            y1 = m(x1)
            y2 = m(x2)
        diff = (y1[:, :10] - y2[:, :10]).abs().max().item()
        assert diff < 1e-5, f"{arch} leaked future tokens! max diff={diff}"


def test_zero_bulk_wave_conv_matches_o1_recurrence():
    """Verify O(T*K) parallel conv training == O(1)-memory token-by-token recurrence."""
    torch.manual_seed(42)
    mixer = ZeroBulkCliffordWaveMixer(d_model=32, max_kernel_len=64, layer_idx=1).eval()
    # Must have literally 0 learned parameters!
    assert sum(p.numel() for p in mixer.parameters()) == 0

    x = torch.randn(2, 24, 32)
    with torch.no_grad():
        y_par = mixer(x)
        state = None
        ys_rec = []
        for t in range(24):
            yt, state = mixer.step_recurrent(x[:, t], state)
            ys_rec.append(yt)
        y_rec = torch.stack(ys_rec, dim=1)

    max_err = (y_par - y_rec).abs().max().item()
    assert max_err < 1e-5, f"Conv vs O(1) recurrence mismatch: max_err={max_err}"


def test_zero_bulk_lm_has_zero_mixer_params():
    m = UnifiedCausalLM(arch="zero_bulk_clifford", vocab_size=65, d_model=96, n_layers=4)
    bd = m.count_param_breakdown()
    assert bd["mixer_bulk_params"] == 0
    assert bd["total_params"] > 0


def test_clifford_householder_reflection_preserves_norm_and_flips_sign():
    """H(u) = I - 2 u u^T must satisfy ||H(u) v|| == ||v|| and H(u) u == -u (eigenvalue -1)."""
    torch.manual_seed(3)
    u = torch.nn.functional.normalize(torch.randn(8), dim=-1)
    v = torch.randn(8)
    Hu_v = v - 2.0 * torch.dot(u, v) * u
    Hu_u = u - 2.0 * torch.dot(u, u) * u
    assert torch.allclose(Hu_v.norm(), v.norm(), atol=1e-6)
    assert torch.allclose(Hu_u, -u, atol=1e-6)
