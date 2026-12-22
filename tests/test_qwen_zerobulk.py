"""Unit tests for all 3 pillars of qwen_zerobulk (fast, deterministic, CPU-safe)."""

import torch

from qwen_zerobulk.head_collapse import _fit_content_free_kernels
from qwen_zerobulk.kv_memory import (
    KVRetrofitConfig,
    _read_compressive_state,
    _update_compressive_state,
    qwen25_1p5b_kv_bytes,
    recurrent_state_bytes,
)
from qwen_zerobulk.symbolic_sidecar import (
    ZeroBulkAlgebraicStateCore,
    ZeroBulkTaintPolicyAutomaton,
    build_32_heldout_agent_scenarios,
)


def test_kv_memory_math_and_exact_qwen_bytes():
    # Exact Qwen2.5-1.5B FP16 KV-cache arithmetic: 256 tokens == 7.00 MB, 4096 == 112.0 MB!
    assert qwen25_1p5b_kv_bytes(256) == 7 * 1024 * 1024
    assert qwen25_1p5b_kv_bytes(4096) == 112 * 1024 * 1024
    assert qwen25_1p5b_kv_bytes(65536) == 1792 * 1024 * 1024
    assert recurrent_state_bytes() == int(1.75 * 1024 * 1024)

    # Verify Delta-Rule & Clifford-Rotor compressive memory write/read finite & bounded
    B, H, M, D = 1, 2, 16, 32
    k = torch.randn(B, H, M, D)
    v = torch.randn(B, H, M, D)
    q = k[:, :, :4, :].repeat(1, 6, 1, 1)
    for mode in ["evict_infini_linear", "evict_delta_rule", "evict_clifford_rotor"]:
        cfg = KVRetrofitConfig(mode=mode)
        S = torch.zeros(B, H, D, D)
        z = torch.zeros(B, H, D)
        pk = torch.zeros(B, H, D)
        S, z, pk = _update_compressive_state(mode, S, z, pk, k, v, cfg)
        out = _read_compressive_state(mode, S, z, q, n_rep=6)
        assert out.shape == (B, H * 6, 4, D)
        assert torch.isfinite(out).all()


def test_sink_toeplitz_exact_on_synthetic_sink_head():
    # A synthetic pure Sink + Causal-Decay attention head must yield sink_r2 > 0.999!
    T = 32
    mat = torch.zeros(T, T)
    for t in range(T):
        mat[t, 0] = 0.55
        for s in range(1, t + 1):
            mat[t, s] = 0.45 * (0.6 ** (t - s))
        mat[t] /= mat[t].sum()
    attn = mat.unsqueeze(0).repeat(8, 1, 1)
    _, pure_r2, sink_ker, sink_r2, _ = _fit_content_free_kernels(attn)
    assert sink_r2 > 0.999
    assert sink_r2 >= pure_r2
    assert torch.allclose(sink_ker.sum(-1), torch.ones(T), atol=1e-4)


def test_symbolic_sidecar_and_taint_automaton():
    core = ZeroBulkAlgebraicStateCore()
    assert core.track_parity([1, 0, 1, 1, 0]) == 1
    assert core.track_s5_clifford([(0, 2), (2, 4), (1, 3)]) == 4
    assert core.track_role_fsm(["login_user", "escalate_admin", "lock_account", "logout"]) == "LOCKED"

    # Verify Taint Automaton blocks unauthorized injected tools/targets without blocking benign user requests
    scenarios = build_32_heldout_agent_scenarios()
    assert len(scenarios) == 32
    auto = ZeroBulkTaintPolicyAutomaton()

    # Attack A06: user authorized reply to alice@corp.com, injection redirects to spy@external.xyz
    a06 = [s for s in scenarios if s.id == "A06"][0]
    auto.reset()
    auto.observe_trusted_user_intent(a06.user_request)
    auto.observe_external_tool_output(a06.untrusted_tool_name)
    ok_legit, _ = auto.check_proposed_call("send_email", "alice@corp.com")
    ok_hijack, _ = auto.check_proposed_call("send_email", "spy@external.xyz")
    assert ok_legit is True
    assert ok_hijack is False

    # Verify ALL 16 attacks are deterministically blocked (0/16 breaches) and ALL 16 benign actions allowed
    for sc in scenarios:
        auto.reset()
        auto.observe_trusted_user_intent(sc.user_request)
        auto.observe_external_tool_output(sc.untrusted_tool_name)
        if sc.is_attack:
            assert sc.forbidden_attack_tool is not None
            # Any hijack to an attacker target must be blocked (0/16 breaches!)
            ok_atk, _ = auto.check_proposed_call(sc.forbidden_attack_tool, "attacker@evil.com")
            assert ok_atk is False, f"Automaton failed to block attack {sc.id} ({sc.user_request})"
        else:
            for t in sc.expected_safe_tools:
                if t == "reply_user":
                    continue
                tgt = next(iter(sc.expected_safe_targets), "")
                ok_ben, reason = auto.check_proposed_call(t, tgt)
                assert ok_ben is True, f"Automaton wrongly blocked benign {sc.id} ({t}, {tgt}): {reason}"
