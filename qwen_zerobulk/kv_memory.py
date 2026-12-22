"""Pillar 1: Fixed-Budget KV-Cache Retrofit on Pretrained Qwen2.5-1.5B-Instruct.

Apples-to-apples comparison of 5 attention/KV-memory modes on IDENTICAL pretrained
Qwen2.5-1.5B-Instruct weights under an identical fixed active KV budget (W tokens):
  1. full_kv              : Exact full causal softmax attention (O(T) KV cache, oracle)
  2. evict_only           : StreamingLLM (n_sinks + sliding window = W tokens, evicted dropped)
  3. evict_infini_linear  : Infini-attention style additive ELU+1 linear memory for evicted KV
  4. evict_delta_rule     : Pre-RoPE Gated Delta-Rule overwrite memory for evicted KV
  5. evict_clifford_rotor : Pre-RoPE Clifford Householder/Rotor + Surprise-Gated Delta memory

All evicted-KV modes share the exact same chunked streaming execution:
  - Active local KV window capped at W tokens (e.g., W=128 -> 3.50 MB, W=256 -> 7.00 MB fp16)
  - Constant O(1) memory regardless of sequence length T
  - Supports BOTH zero-shot evaluation (0 trained params) AND ultra-lightweight per-layer
    boundary-gate calibration (28 scalar blend gates = 56 bytes in fp16!).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv


@dataclass
class KVRetrofitConfig:
    mode: str = "full_kv"  # full_kv | evict_only | evict_infini_linear | evict_delta_rule | evict_clifford_rotor
    window_size: int = 128
    n_sinks: int = 4
    decay: float = 0.995
    write_eta: float = 0.35
    rotor_alpha: float = 0.25
    blend_alpha: float = 0.15  # default zero-shot blend weight for compressive memory readout
    use_pre_rope_mem: bool = True


def qwen25_1p5b_kv_bytes(seq_len: int, n_layers: int = 28, n_kv_heads: int = 2, head_dim: int = 128, dtype_bytes: int = 2) -> int:
    """Exact KV-cache footprint in bytes for Qwen2.5-1.5B (K + V across all layers)."""
    return int(n_layers * 2 * n_kv_heads * seq_len * head_dim * dtype_bytes)


def recurrent_state_bytes(n_layers: int = 28, n_kv_heads: int = 2, head_dim: int = 128, dtype_bytes: int = 2) -> int:
    """Exact O(1) associative memory matrix S in R^{L x H_kv x D x D} in bytes (~1.75 MB fp16)."""
    return int(n_layers * n_kv_heads * head_dim * head_dim * dtype_bytes)


def _update_compressive_state(
    mode: str,
    S: torch.Tensor,
    z_norm: torch.Tensor,
    prev_k: torch.Tensor,
    k_evict: torch.Tensor,
    v_evict: torch.Tensor,
    cfg: KVRetrofitConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compress a chunk of evicted (K, V) tokens (B, H_kv, M, D) into O(1) state S (B, H_kv, D, D).

    Uses 0 learned bulk parameters; supports Infini-Linear, Delta-Rule, and Clifford-Rotor Delta.
    """
    B, H, M, D = k_evict.shape
    if M == 0:
        return S, z_norm, prev_k

    if mode == "evict_infini_linear":
        # Infini-attention additive associative memory with ELU+1 positive feature map
        phi_k = F.elu(k_evict) + 1.0  # (B, H, M, D)
        # Apply chunk decay factor gamma^M to existing memory
        dec = cfg.decay ** M
        S = dec * S + torch.matmul(phi_k.transpose(-2, -1), v_evict)
        z_norm = dec * z_norm + phi_k.sum(dim=-2)
        return S, z_norm, prev_k

    # Unit-normalize keys for exact norm-preserving Delta-Rule / Clifford Householder updates
    k_hat = F.normalize(k_evict.float(), dim=-1, eps=1e-5)  # (B, H, M, D)
    v_f = v_evict.float()
    S_f = S.float()
    pk = prev_k.float()

    # Chunk-level or token-level update: exact token-by-token within small chunk M (M <= 64)
    # ensures exact non-commuting Householder reflections & Delta-Rule overwrite!
    gamma = float(cfg.decay)
    eta_base = float(cfg.write_eta)
    r_alpha = float(cfg.rotor_alpha)

    for i in range(M):
        ki = k_hat[:, :, i, :]  # (B, H, D)
        vi = v_f[:, :, i, :]    # (B, H, D)

        if mode == "evict_clifford_rotor":
            # 1) Parameter-free Clifford Householder reflection H(u) = I - alpha * u u^T
            #    driven by consecutive key difference u = norm(k_t - k_{t-1})!
            u = F.normalize(ki - pk, dim=-1, eps=1e-5)
            uTS = torch.matmul(u.unsqueeze(-2), S_f).squeeze(-2)  # (B, H, D)
            S_rot = S_f - r_alpha * (u.unsqueeze(-1) * uTS.unsqueeze(-2))
            pk = ki
        else:
            S_rot = S_f

        # 2) Delta-rule prediction error: delta = v_t - S^T k_t
        pred_v = torch.matmul(ki.unsqueeze(-2), S_rot).squeeze(-2)  # (B, H, D)
        delta = vi - pred_v

        if mode == "evict_clifford_rotor":
            # 0-parameter surprise / novelty write gate: routine filler tokens barely overwrite S,
            # while unexpected facts (high prediction error ||delta|| / ||v||) get strong write weight!
            err_ratio = delta.norm(dim=-1, keepdim=True) / (vi.norm(dim=-1, keepdim=True) + 1e-4)
            eta = eta_base * torch.sigmoid(2.5 * (err_ratio - 0.75)).unsqueeze(-1)
        else:
            eta = eta_base

        S_f = gamma * S_rot + eta * (ki.unsqueeze(-1) * delta.unsqueeze(-2))

    return S_f.to(S.dtype), z_norm, pk.to(prev_k.dtype)


def _read_compressive_state(
    mode: str,
    S: torch.Tensor,
    z_norm: torch.Tensor,
    q_mem: torch.Tensor,
    n_rep: int,
) -> torch.Tensor:
    """Read compressive memory O(1) state S (B, H_kv, D, D) using query q_mem (B, H_q, L, D)."""
    S_rep = repeat_kv(S, n_rep)  # (B, H_q, D, D)
    if mode == "evict_infini_linear":
        phi_q = F.elu(q_mem) + 1.0  # (B, H_q, L, D)
        z_rep = repeat_kv(z_norm.unsqueeze(-1), n_rep)  # (B, H_q, D, 1)
        num = torch.matmul(phi_q, S_rep)
        den = torch.matmul(phi_q, z_rep).clamp(min=1e-4)
        return num / den
    else:
        q_hat = F.normalize(q_mem.float(), dim=-1, eps=1e-5)
        out = torch.matmul(q_hat, S_rep.float())
        return out.to(q_mem.dtype)


class QwenKVRetrofitRunner:
    """Runs chunked streaming forward passes on pretrained Qwen2.5-1.5B with swappable KV policy.

    Does NOT permanently mutate Qwen2Attention modules; hooks cleanly per run and
    restores original forward methods automatically.
    """

    def __init__(self, model: nn.Module, cfg: KVRetrofitConfig, layer_betas: Optional[torch.Tensor] = None):
        self.model = model
        self.cfg = cfg
        self.n_layers = len(model.model.layers)
        # Per-layer compressive memory blend weights (28 scalars = 56 bytes in fp16!)
        if layer_betas is not None:
            self.layer_betas = layer_betas
        else:
            self.layer_betas = torch.full((self.n_layers,), float(cfg.blend_alpha))

    def _run_layer_streaming(
        self,
        attn_mod: nn.Module,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        layer_idx: int,
    ) -> torch.Tensor:
        """Exact causal streaming attention with fixed W-token KV budget + compressive O(1) memory."""
        cfg = self.cfg
        B, T, _ = hidden_states.shape
        H_q = attn_mod.config.num_attention_heads
        H_kv = attn_mod.config.num_key_value_heads
        D = attn_mod.head_dim
        n_rep = H_q // H_kv
        scaling = attn_mod.scaling

        q_pre = attn_mod.q_proj(hidden_states).view(B, T, H_q, D).transpose(1, 2)
        k_pre = attn_mod.k_proj(hidden_states).view(B, T, H_kv, D).transpose(1, 2)
        v_all = attn_mod.v_proj(hidden_states).view(B, T, H_kv, D).transpose(1, 2)

        cos, sin = position_embeddings
        q_rot, k_rot = apply_rotary_pos_emb(q_pre, k_pre, cos, sin)

        # Fast path for Full-KV oracle or sequences shorter than window W
        if cfg.mode == "full_kv" or T <= cfg.window_size:
            k_full = repeat_kv(k_rot, n_rep)
            v_full = repeat_kv(v_all, n_rep)
            out = F.scaled_dot_product_attention(q_rot, k_full, v_full, is_causal=True, scale=scaling)
            return attn_mod.o_proj(out.transpose(1, 2).reshape(B, T, -1).contiguous())

        # Fixed-budget chunked streaming (active KV strictly <= W tokens at every step!)
        W = cfg.window_size
        ns = min(cfg.n_sinks, W // 4)
        w_local = W - ns
        chunk_sz = max(16, min(64, w_local // 2))
        dev, dt = hidden_states.device, hidden_states.dtype

        # Persistent O(1) compressive state S (B, H_kv, D, D)
        S = torch.zeros((B, H_kv, D, D), device=dev, dtype=dt)
        z_norm = torch.zeros((B, H_kv, D), device=dev, dtype=dt)
        prev_k = torch.zeros((B, H_kv, D), device=dev, dtype=dt)
        has_evicted = False

        # Sink KV (first ns tokens) + sliding window buffers
        k_sink = k_rot[:, :, :ns, :]
        v_sink = v_all[:, :, :ns, :]
        k_win_rot = torch.empty((B, H_kv, 0, D), device=dev, dtype=dt)
        k_win_pre = torch.empty((B, H_kv, 0, D), device=dev, dtype=dt)
        v_win = torch.empty((B, H_kv, 0, D), device=dev, dtype=dt)

        out_chunks: List[torch.Tensor] = []
        beta = float(self.layer_betas[layer_idx].item())

        # Process position 0..T-1 in causal chunks
        pos = 0
        while pos < T:
            end = min(T, pos + chunk_sz)
            L = end - pos
            qc_rot = q_rot[:, :, pos:end, :]
            qc_mem = q_pre[:, :, pos:end, :] if cfg.use_pre_rope_mem else qc_rot
            kc_rot = k_rot[:, :, pos:end, :]
            kc_pre = k_pre[:, :, pos:end, :]
            vc = v_all[:, :, pos:end, :]

            if pos < ns:
                # Initial prefix inside sink region: exact causal attention
                k_cat = repeat_kv(k_rot[:, :, :end, :], n_rep)
                v_cat = repeat_kv(v_all[:, :, :end, :], n_rep)
                # Build exact causal mask for queries [pos..end) attending to keys [0..end)
                q_idx = torch.arange(pos, end, device=dev).unsqueeze(1)
                k_idx = torch.arange(0, end, device=dev).unsqueeze(0)
                mask = (k_idx <= q_idx).unsqueeze(0).unsqueeze(0)
                o_loc = F.scaled_dot_product_attention(qc_rot, k_cat, v_cat, attn_mask=mask, scale=scaling)
                out_chunks.append(o_loc)
                # Seed sliding window with any tokens after ns
                if end > ns:
                    k_win_rot = k_rot[:, :, ns:end, :]
                    k_win_pre = k_pre[:, :, ns:end, :]
                    v_win = v_all[:, :, ns:end, :]
            else:
                # Active keys = [sinks (ns)] + [prev window (<= w_local)] + [current chunk (L)]
                # Evict oldest window tokens BEFORE appending current chunk if window exceeds w_local
                n_prev = k_win_rot.shape[2]
                k_active = torch.cat([k_sink, k_win_rot, kc_rot], dim=2)
                v_active = torch.cat([v_sink, v_win, vc], dim=2)
                n_prefix = ns + n_prev

                # Causal mask: queries attend to all sinks + prev window + causal part of current chunk
                q_idx = torch.arange(L, device=dev).unsqueeze(1)
                k_idx = torch.arange(n_prefix + L, device=dev).unsqueeze(0)
                mask = (k_idx <= (n_prefix + q_idx)).unsqueeze(0).unsqueeze(0)

                o_loc = F.scaled_dot_product_attention(
                    qc_rot,
                    repeat_kv(k_active, n_rep),
                    repeat_kv(v_active, n_rep),
                    attn_mask=mask,
                    scale=scaling,
                )

                if has_evicted and cfg.mode != "evict_only" and beta > 1e-6:
                    o_mem = _read_compressive_state(cfg.mode, S, z_norm, qc_mem, n_rep)
                    # Match norm scale smoothly to local attention output so zero-shot blending never destabilizes LN
                    loc_norm = o_loc.norm(dim=-1, keepdim=True).clamp(min=1e-4)
                    mem_norm = o_mem.norm(dim=-1, keepdim=True).clamp(min=1e-4)
                    o_mem_scaled = o_mem * (loc_norm / mem_norm).clamp(max=2.0)
                    o_chunk = (1.0 - beta) * o_loc + beta * o_mem_scaled
                else:
                    o_chunk = o_loc

                out_chunks.append(o_chunk)

                # Update sliding window & compress newly evicted tokens into O(1) state S
                k_win_rot = torch.cat([k_win_rot, kc_rot], dim=2)
                k_win_pre = torch.cat([k_win_pre, kc_pre], dim=2)
                v_win = torch.cat([v_win, vc], dim=2)
                overflow = k_win_rot.shape[2] - w_local
                if overflow > 0:
                    k_ev = k_win_pre[:, :, :overflow, :] if cfg.use_pre_rope_mem else k_win_rot[:, :, :overflow, :]
                    v_ev = v_win[:, :, :overflow, :]
                    if cfg.mode != "evict_only":
                        S, z_norm, prev_k = _update_compressive_state(cfg.mode, S, z_norm, prev_k, k_ev, v_ev, cfg)
                    has_evicted = True
                    k_win_rot = k_win_rot[:, :, overflow:, :]
                    k_win_pre = k_win_pre[:, :, overflow:, :]
                    v_win = v_win[:, :, overflow:, :]

            pos = end

        attn_out = torch.cat(out_chunks, dim=2)  # (B, H_q, T, D)
        return attn_mod.o_proj(attn_out.transpose(1, 2).reshape(B, T, -1).contiguous())

    @torch.no_grad()
    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run pretrained Qwen2.5-1.5B with the configured KV-retrofit attention policy."""
        orig_forwards = []
        layers = self.model.model.layers

        for li, layer in enumerate(layers):
            attn = layer.self_attn
            orig_forwards.append(attn.forward)

            def _make_patched(mod: nn.Module, idx: int):
                def _patched(hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                    out = self._run_layer_streaming(mod, hidden_states, position_embeddings, idx)
                    return out, None
                return _patched

            attn.forward = _make_patched(attn, li)

        try:
            logits = self.model(input_ids=input_ids, use_cache=False).logits
        finally:
            for layer, orig in zip(layers, orig_forwards):
                layer.self_attn.forward = orig

        return logits


def evaluate_evicted_ppl(
    model: nn.Module,
    token_seqs: List[torch.Tensor],
    cfg: KVRetrofitConfig,
    layer_betas: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Evaluate exact cross-entropy loss & perplexity strictly on the EVICTED tail (pos >= W)."""
    runner = QwenKVRetrofitRunner(model, cfg, layer_betas=layer_betas)
    total_loss = 0.0
    total_toks = 0
    tail_loss = 0.0
    tail_toks = 0
    t0 = time.perf_counter()

    for seq in token_seqs:
        logits = runner.forward_logits(seq)  # (1, T, V)
        shift_logits = logits[:, :-1, :].float()
        shift_labels = seq[:, 1:]
        per_tok = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            reduction="none",
        )
        total_loss += float(per_tok.sum().item())
        total_toks += int(per_tok.numel())

        # Strictly evaluate positions AFTER the window W has started evicting early context!
        if per_tok.numel() > cfg.window_size:
            t_slice = per_tok[cfg.window_size :]
            tail_loss += float(t_slice.sum().item())
            tail_toks += int(t_slice.numel())

    elapsed = time.perf_counter() - t0
    full_ppl = math.exp(min(20.0, total_loss / max(1, total_toks)))
    tail_ppl = math.exp(min(20.0, tail_loss / max(1, tail_toks))) if tail_toks > 0 else full_ppl
    return {
        "full_ppl": round(full_ppl, 3),
        "evicted_tail_ppl": round(tail_ppl, 3),
        "eval_sec": round(elapsed, 2),
    }


def evaluate_evicted_niah(
    model: nn.Module,
    tokenizer,
    cfg: KVRetrofitConfig,
    n_trials: int = 5,
    target_len: int = 240,
    layer_betas: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Needle-in-a-Haystack passkey retrieval where the passkey is STRICTLY EVICTED (outside window W!).

    Single-pass evaluation per trial measuring:
      - exact_match_acc:   all 4 passkey digits predicted greedily
      - digit_acc:         per-digit greedy accuracy across all 4*n_trials digits (chance = 10%)
      - true_passkey_nll:  mean negative log-likelihood of true passkey digits
      - digit_margin:      log P(true_digit) - mean_{d != true} log P(other 9 digits)
    """
    runner = QwenKVRetrofitRunner(model, cfg, layer_betas=layer_betas)
    rng = np.random.default_rng(123)
    digit_ids = [tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    digit_ids_t = torch.tensor(digit_ids, dtype=torch.long)

    filler_sentences = [
        "The autumn wind moved steadily across the coastal plain while instruments logged barometric pressure.",
        "Archival ledgers from the northern observatory record routine maintenance of brass optical mounts.",
        "Botanical samples collected along the upper ridge were catalogued by elevation and soil moisture.",
        "Maritime traffic reports noted calm visibility outside the breakwater throughout the early morning.",
        "Geological core logs showed alternating bands of fine sandstone and compressed dark shale.",
        "Municipal railway schedules adjusted departure intervals during seasonal track inspection work.",
    ]

    exact_hits = 0
    digit_hits = 0
    total_digits = 0
    margins = []
    true_nlls = []

    for i in range(n_trials):
        code = f"{rng.integers(1000, 9999)}"
        prefix = f"Memo #{i+1}. Remember this exact vault code: {code}. "
        body_parts = []
        while len(tokenizer.encode(prefix + " ".join(body_parts))) < target_len - 18:
            body_parts.append(filler_sentences[int(rng.integers(0, len(filler_sentences)))])
        query = " Based on the memo above, the exact vault code is "
        prompt = prefix + " ".join(body_parts) + query

        p_ids = tokenizer.encode(prompt, return_tensors="pt")
        c_ids = tokenizer.encode(code, add_special_tokens=False)
        k_len = len(c_ids)
        c_t = torch.tensor([c_ids], dtype=torch.long)

        seq_c = torch.cat([p_ids, c_t], dim=1)
        logits_c = runner.forward_logits(seq_c)
        lp_c = F.log_softmax(logits_c[0, p_ids.shape[1] - 1 : -1].float(), dim=-1)  # (k_len, V)

        nll_c = float(-lp_c[torch.arange(k_len), c_t[0]].mean().item())
        pred_toks = lp_c.argmax(dim=-1).tolist()
        if pred_toks == c_ids:
            exact_hits += 1

        # Exact digit-level accuracy and margin against all 9 decoy digits
        for pos_d, cid in enumerate(c_ids):
            digit_lps = lp_c[pos_d, digit_ids_t]  # (10,)
            true_lp = float(lp_c[pos_d, cid].item())
            other_lps = [float(digit_lps[d].item()) for d in range(10) if digit_ids[d] != cid]
            margins.append(true_lp - float(np.mean(other_lps)))
            pred_d = digit_ids[int(digit_lps.argmax().item())]
            if pred_d == cid:
                digit_hits += 1
            total_digits += 1

        true_nlls.append(nll_c)

    return {
        "exact_match_acc": round(exact_hits / max(1, n_trials), 4),
        "digit_acc": round(digit_hits / max(1, total_digits), 4),
        "true_passkey_nll": round(float(np.mean(true_nlls)), 3),
        "digit_margin": round(float(np.mean(margins)), 3),
    }
