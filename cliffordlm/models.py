"""Language Model Architectures for the Clifford-Dirac A/B Study.

Implements 6 strictly causal sequence/language modeling architectures on a
unified CausalLM backbone (RMSNorm + SwiGLU FFN + weight-tied embeddings):
  1. Transformer (RoPE + Multi-Head Softmax Attention) — modern consumer LLM std
  2. LoopedTransformer (Huginn / Saunshi weight-tied recurrent depth)
  3. PositiveSSM (Mamba-1 style diagonal positive-eigenvalue linear recurrence)
  4. ZeroBulkCliffordLM (0 LEARNED PARAMS in sequence mixing: exact 1+1D causal
     Clifford-Dirac wave propagator + parameter-free geometric product mixing!)
  5. CliffordRotorLM (0-param wave bulk + Clifford Householder/Rotor Delta Cell:
     constant O(1) memory, negative eigenvalues / non-abelian reflections + recall)
  6. CliffordHybridLM (3 layers 0-Bulk Clifford Wave + 1 single RoPE Attention layer)

Also includes exact KV-cache / recurrent state memory estimation and an
attention-head extraction/replacement hook for the Transformer Collapse Audit.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Shared Modern LLM Primitives (RMSNorm, SwiGLU, RoPE)
# =============================================================================

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_mult: float = 2.0, dropout: float = 0.0):
        super().__init__()
        hidden = int(round(d_model * hidden_mult))
        self.w_gate_up = nn.Linear(d_model, hidden * 2, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.drop(self.w_down(F.silu(g) * u))


def apply_rope(x: torch.Tensor, offset: int = 0) -> torch.Tensor:
    """Rotary Positional Embeddings (SO(2) Lie-group phase rotation) on (B, H, T, Dh)."""
    B, H, T, Dh = x.shape
    half = Dh // 2
    pos = torch.arange(offset, offset + T, device=x.device, dtype=x.dtype)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=x.dtype) / half))
    angles = torch.outer(pos, inv_freq).view(1, 1, T, half)
    cos_a, sin_a = torch.cos(angles), torch.sin(angles)
    x1, x2 = x[..., :half], x[..., half : 2 * half]
    out = torch.cat([x1 * cos_a - x2 * sin_a, x1 * sin_a + x2 * cos_a], dim=-1)
    if Dh > 2 * half:
        out = torch.cat([out, x[..., 2 * half :]], dim=-1)
    return out


# =============================================================================
# 1. Standard Causal Self-Attention (with Head Collapse Inspection Hook)
# =============================================================================

class CausalRoPEAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        # Optional collapse audit hooks
        self.last_attn_weights: Optional[torch.Tensor] = None
        self.capture_attn: bool = False
        # Dict[head_idx, fixed_causal_matrix (T, T)] for zero-shot head replacement audit
        self.head_override_kernels: Dict[int, torch.Tensor] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each (B, T, H, Dh)
        q = apply_rope(q.transpose(1, 2))  # (B, H, T, Dh)
        k = apply_rope(k.transpose(1, 2))
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)

        if self.capture_attn:
            self.last_attn_weights = attn.detach().cpu()

        if self.head_override_kernels:
            attn = attn.clone()
            for h_idx, ker in self.head_override_kernels.items():
                attn[:, h_idx] = ker[:T, :T].to(x.device, x.dtype).unsqueeze(0)

        out = torch.matmul(self.drop(attn), v)  # (B, H, T, Dh)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out)


# =============================================================================
# 2. ZERO-PARAMETER 1+1D Causal Clifford-Dirac Wave Bulk (O(1) Inference!)
# =============================================================================

class ZeroBulkCliffordWaveMixer(nn.Module):
    """ZERO-LEARNED-PARAMETER 1+1D Causal Clifford-Dirac Wave Token Mixer.

    Pairs channels into Clifford multivectors M = s + b * e12 (e12^2 = -1) across
    a multi-scale bank of fixed physical frequencies omega_k and damping rates gamma_k:

        Recurrent form (O(1) memory per token at inference, ZERO KV-cache!):
            s_t = exp(-gamma_k) * (cos(omega_k)*s_{t-1} - sin(omega_k)*b_{t-1}) + x_t
            b_t = exp(-gamma_k) * (sin(omega_k)*s_{t-1} + cos(omega_k)*b_{t-1}) + y_t

        Exact training form (parallel O(T*K) causal depthwise conv1d, zero Python loop!):
            Impulse response at lag tau >= 0:
                K_cos(tau) = exp(-gamma_k * tau) * cos(omega_k * tau)
                K_sin(tau) = exp(-gamma_k * tau) * sin(omega_k * tau)

        Parameter-Free Clifford Geometric Product Interaction:
            Combines wave-propagated state M_t = (s_t, b_t) with local token X_t = (x_t, y_t):
              - Scalar coherence (symmetric inner product):   s_t * x_t + b_t * y_t
              - Bivector syntax/order (antisymmetric wedge):  s_t * y_t - b_t * x_t
            Normalized via smooth 1/(1+|.|) or tanh-gated scaling with ZERO learned params!

    TOTAL LEARNABLE PARAMETERS IN THIS ENTIRE TOKEN MIXER: 0.
    """

    def __init__(self, d_model: int, max_kernel_len: int = 128, layer_idx: int = 0):
        super().__init__()
        assert d_model % 2 == 0, "d_model must be even for multivector (s, b) pairing"
        self.d_model = d_model
        self.n_pairs = d_model // 2
        self.max_kernel_len = max_kernel_len

        # Fixed logarithmically spaced physical decay rates & Dirac frequencies (0 params!)
        # Spans fast local syntax (1-2 tokens) up to long context (64-128+ tokens)
        taus = np.geomspace(1.2, 64.0, self.n_pairs).astype(np.float32)
        gammas = 1.0 / taus
        # Golden-ratio-spaced frequencies across pairs to avoid aliasing and cover all phases
        idx = np.arange(self.n_pairs, dtype=np.float32)
        omegas = ((idx * 1.61803398875 + 0.37 * layer_idx) % 1.0) * np.pi * 0.85

        decay = np.exp(-gammas).astype(np.float32)
        cos_w = np.cos(omegas).astype(np.float32)
        sin_w = np.sin(omegas).astype(np.float32)

        # Register recurrence constants (for O(1) inference)
        self.register_buffer("decay", torch.from_numpy(decay))
        self.register_buffer("cos_w", torch.from_numpy(cos_w))
        self.register_buffer("sin_w", torch.from_numpy(sin_w))

        # Precompute exact causal convolution kernels (flipped for F.conv1d)
        # Normalize kernel L1 energy so multi-scale bands have balanced variance
        lags = np.arange(max_kernel_len, dtype=np.float32)[None, :]  # (1, K)
        env = np.exp(-gammas[:, None] * lags)
        k_cos = env * np.cos(omegas[:, None] * lags)
        k_sin = env * np.sin(omegas[:, None] * lags)
        norm = (1.0 - decay)[:, None]  # exact analytical steady-state gain normalizer
        k_cos = (k_cos * norm)[:, ::-1].copy()  # flip for causal conv1d
        k_sin = (k_sin * norm)[:, ::-1].copy()

        self.register_buffer("gain_norm", torch.from_numpy(1.0 - decay))
        self.register_buffer("k_cos", torch.from_numpy(k_cos).unsqueeze(1))  # (P, 1, K)
        self.register_buffer("k_sin", torch.from_numpy(k_sin).unsqueeze(1))  # (P, 1, K)

    def _causal_conv(self, u: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """Exact causal depthwise 1D conv on u: (B, P, T) with flipped kernel k: (P, 1, K)."""
        T = u.shape[-1]
        K = min(T, k.shape[-1])
        ker = k[:, :, -K:]
        u_pad = F.pad(u, (K - 1, 0))
        return F.conv1d(u_pad, ker, groups=self.n_pairs)

    def forward_wave(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Parallel exact causal Clifford-Dirac wave propagation. Input x: (B, T, D)."""
        B, T, D = x.shape
        x_even = x[..., 0::2].transpose(1, 2)  # (B, P, T)
        x_odd = x[..., 1::2].transpose(1, 2)   # (B, P, T)

        # Complex/Clifford causal convolution: (K_cos + e12 K_sin) * (x_even + e12 x_odd)
        # s = K_cos * x_even - K_sin * x_odd
        # b = K_sin * x_even + K_cos * x_odd
        s = self._causal_conv(x_even, self.k_cos) - self._causal_conv(x_odd, self.k_sin)
        b = self._causal_conv(x_even, self.k_sin) + self._causal_conv(x_odd, self.k_cos)
        return s.transpose(1, 2), b.transpose(1, 2)  # each (B, T, P)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """0-parameter causal wave bulk + parameter-free Clifford geometric product."""
        s, b = self.forward_wave(x)
        xe = x[..., 0::2]
        xo = x[..., 1::2]
        # Shift wave state by 1 step so geometric product interacts STRICTLY with past context
        s_prev = F.pad(s[:, :-1, :], (0, 0, 1, 0))
        b_prev = F.pad(b[:, :-1, :], (0, 0, 1, 0))
        # Parameter-free Clifford geometric product M_{t-1} * X_t:
        #   scalar (symmetric coherence):       s_{t-1}*xe + b_{t-1}*xo
        #   bivector (antisymmetric order):     s_{t-1}*xo - b_{t-1}*xe
        gp_scalar = torch.tanh(s_prev * xe + b_prev * xo)
        gp_bivec = torch.tanh(s_prev * xo - b_prev * xe)
        # Re-interleave wave propagation + geometric product residual (0 learned params!)
        out_e = 0.5 * (s + gp_scalar)
        out_o = 0.5 * (b + gp_bivec)
        out = torch.empty_like(x)
        out[..., 0::2] = out_e
        out[..., 1::2] = out_o
        return out

    @torch.no_grad()
    def step_recurrent(
        self, x_t: torch.Tensor, state: Optional[Tuple[torch.Tensor, torch.Tensor]]
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """O(1) constant-memory single-token autoregressive step (ZERO KV-cache!).

        Numerically identical to forward() for sequences <= max_kernel_len.
        """
        xe = x_t[..., 0::2]  # (B, P)
        xo = x_t[..., 1::2]
        if state is None:
            s_prev = torch.zeros_like(xe)
            b_prev = torch.zeros_like(xo)
        else:
            s_prev, b_prev = state

        s_rot = self.decay * (self.cos_w * s_prev - self.sin_w * b_prev)
        b_rot = self.decay * (self.sin_w * s_prev + self.cos_w * b_prev)
        s_cur = s_rot + self.gain_norm * xe
        b_cur = b_rot + self.gain_norm * xo

        gp_scalar = torch.tanh(s_prev * xe + b_prev * xo)
        gp_bivec = torch.tanh(s_prev * xo - b_prev * xe)
        out = torch.empty_like(x_t)
        out[..., 0::2] = 0.5 * (s_cur + gp_scalar)
        out[..., 1::2] = 0.5 * (b_cur + gp_bivec)
        return out, (s_cur, b_cur)


# =============================================================================
# 3. Diagonal Positive-Eigenvalue SSM (Mamba-1 Style Baseline — O(1) Memory)
# =============================================================================

class PositiveDiagonalSSMMixer(nn.Module):
    """Selective diagonal SSM restricted to positive eigenvalues lambda_t in (0, 1).

    Demonstrates the classic Grazzi et al. / Mamba-1 state-tracking barrier:
    constant O(1) memory, good smooth language modeling, but unable to track
    parity or non-abelian S_5 permutations reliably across lengths.
    """

    def __init__(self, d_model: int, d_state: int = 16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.in_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.dt_proj = nn.Linear(d_model, d_model, bias=True)
        nn.init.constant_(self.dt_proj.bias, -1.5)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        # Strictly positive decay eigenvalue in (0, 1)!
        a = torch.sigmoid(-F.softplus(self.dt_proj(x)))  # in (0, 0.5..1) -> use sigmoid directly
        lam = torch.sigmoid(self.dt_proj(x) + 1.5)       # strictly in (0, 1)
        h = torch.zeros((B, D), device=x.device, dtype=x.dtype)
        ys = []
        for t in range(T):
            h = lam[:, t] * h + (1.0 - lam[:, t]) * u[:, t]
            ys.append(h)
        y = torch.stack(ys, dim=1) * F.silu(gate)
        return self.out_proj(y)


# =============================================================================
# 4. Clifford Householder/Rotor + Delta Associative Memory Cell (O(1) Memory!)
# =============================================================================

class CliffordRotorDeltaMixer(nn.Module):
    """Clifford Householder/Rotor State Evolution + Delta-Rule Associative Memory.

    Combines TWO physics/algebra mechanisms in O(1) constant memory (zero KV cache):
      1. 0-Param Clifford-Dirac Wave Bulk for fast multi-scale local/global context.
      2. Multi-head Clifford Householder/Rotor Delta State Matrix S_t in R^{H x dk x dv}:
           Each token generates:
             - Reflection normal u_t (unit vector) & reflection strength alpha_t in [0, 2]
               (alpha_t = 2 -> exact Clifford Householder reflection H(u) = I - 2 u u^T
                with eigenvalue -1! Composing reflections generates exact SO(d)/Spin(d)
                non-abelian rotations for S_5 permutation & parity tracking!)
             - Associative key k_t, value v_t, write gate beta_t in [0, 1]
               (Delta-rule overwrite: S_t <- S_rot + beta_t k_t (v_t - S_rot^T k_t)^T
                enabling exact Multi-Query Associative Recall in O(1) memory!)
             - Query q_t reading out y_t = S_t^T q_t.

    Note: State update cost is O(H * dk * dv) per token — linear in sequence length T
    and O(1) constant memory regardless of context length!
    """

    def __init__(self, d_model: int, n_heads: int = 4, layer_idx: int = 0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.dk = d_model // n_heads
        self.dv = d_model // n_heads

        # 0-parameter multi-scale Clifford-Dirac wave preprocessor!
        self.wave_bulk = ZeroBulkCliffordWaveMixer(d_model, max_kernel_len=128, layer_idx=layer_idx)
        # Projections for Householder normal u, key k, value v, query q, and scalar gates (alpha, beta, decay)
        self.proj_ukvq = nn.Linear(d_model, 4 * d_model, bias=False)
        self.proj_gates = nn.Linear(d_model, 3 * n_heads, bias=True)
        # Initialize decay close to 1 (long memory), alpha around 1.0 (can reach 2.0 for reflection!)
        with torch.no_grad():
            self.proj_gates.bias[:n_heads].fill_(0.0)        # alpha ~ 1.0 (range 0..2)
            self.proj_gates.bias[n_heads : 2 * n_heads].fill_(-1.0)  # beta ~ 0.27
            self.proj_gates.bias[2 * n_heads :].fill_(2.5)   # decay ~ 0.92
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.wave_skip_scale = nn.Parameter(torch.tensor(0.25))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, dk, dv = self.n_heads, self.dk, self.dv

        # 0-param causal wave residual enriches local token context before rotor step
        w = self.wave_bulk(x)
        xin = x + self.wave_skip_scale * w

        ukvq = self.proj_ukvq(xin).view(B, T, 4, H, dk)
        u, k, v, q = ukvq.unbind(dim=2)
        # Unit-normalize reflection normal u and associative key k for exact norm preservation!
        u = F.normalize(u, dim=-1, eps=1e-5)
        k = F.normalize(k, dim=-1, eps=1e-5)
        q = F.normalize(q, dim=-1, eps=1e-5)

        gates = self.proj_gates(xin)
        alpha = 2.0 * torch.sigmoid(gates[..., :H]).unsqueeze(-1).unsqueeze(-1)            # [0, 2]
        beta = torch.sigmoid(gates[..., H : 2 * H]).unsqueeze(-1).unsqueeze(-1)            # [0, 1]
        decay = torch.sigmoid(gates[..., 2 * H :]).unsqueeze(-1).unsqueeze(-1)             # [0, 1]

        # Initialize orthogonal identity-like rotor state S_0 (B, H, dk, dv)
        # Starting with small identity diagonal allows pure rotor state tracking from t=0!
        eye = torch.eye(dk, dv, device=x.device, dtype=x.dtype).view(1, 1, dk, dv)
        S = eye.expand(B, H, dk, dv).clone() * 0.5

        ys = []
        for t in range(T):
            ut = u[:, t]  # (B, H, dk)
            kt = k[:, t]  # (B, H, dk)
            vt = v[:, t]  # (B, H, dv)
            qt = q[:, t]  # (B, H, dk)
            at = alpha[:, t]  # (B, H, 1, 1)
            bt = beta[:, t]
            dt = decay[:, t]

            # 1) Clifford Householder Reflection / Rotor step: H(u) S = S - alpha * u (u^T S)
            #    Direct bmm/broadcast avoids einsum parser overhead in inner loop!
            uTS = (ut.unsqueeze(-2) @ S).squeeze(-2)                   # (B, H, dv)
            S_rot = S - at * (ut.unsqueeze(-1) * uTS.unsqueeze(-2))    # (B, H, dk, dv)

            # 2) Delta-rule associative memory write: erase old value at k, write v
            kTS = (kt.unsqueeze(-2) @ S_rot).squeeze(-2)               # (B, H, dv)
            delta = vt - kTS
            S = dt * S_rot + bt * (kt.unsqueeze(-1) * delta.unsqueeze(-2))

            # 3) Readout with query q_t
            yt = (qt.unsqueeze(-2) @ S).squeeze(-2)                    # (B, H, dv)
            ys.append(yt)

        y = torch.stack(ys, dim=1).reshape(B, T, D)
        return self.out_proj(y) + self.wave_skip_scale * w


# =============================================================================
# 5. Unified CausalLM Backbone & Factory for All 6 Architectures
# =============================================================================

class LMBlock(nn.Module):
    def __init__(self, d_model: int, mixer: nn.Module, ffn_mult: float = 2.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = mixer
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, hidden_mult=ffn_mult, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class UnifiedCausalLM(nn.Module):
    """Unified causal sequence/language model supporting all 6 architectures."""

    def __init__(
        self,
        arch: str,
        vocab_size: int,
        out_classes: Optional[int] = None,
        d_model: int = 96,
        n_layers: int = 4,
        n_heads: int = 4,
        ffn_mult: float = 2.0,
        dropout: float = 0.0,
        n_loops: int = 4,
    ):
        super().__init__()
        self.arch = arch
        self.vocab_size = vocab_size
        self.out_classes = out_classes or vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_loops = n_loops

        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList()

        if arch == "transformer":
            for _ in range(n_layers):
                self.blocks.append(LMBlock(d_model, CausalRoPEAttention(d_model, n_heads, dropout), ffn_mult, dropout))
        elif arch == "looped_transformer":
            # Single shared Transformer block looped n_loops times (Huginn / Saunshi style!)
            self.blocks.append(LMBlock(d_model, CausalRoPEAttention(d_model, n_heads, dropout), ffn_mult, dropout))
        elif arch == "positive_ssm":
            for _ in range(n_layers):
                self.blocks.append(LMBlock(d_model, PositiveDiagonalSSMMixer(d_model), ffn_mult, dropout))
        elif arch == "zero_bulk_clifford":
            for li in range(n_layers):
                self.blocks.append(LMBlock(d_model, ZeroBulkCliffordWaveMixer(d_model, max_kernel_len=128, layer_idx=li), ffn_mult, dropout))
        elif arch == "clifford_rotor":
            for li in range(n_layers):
                self.blocks.append(LMBlock(d_model, CliffordRotorDeltaMixer(d_model, n_heads=n_heads, layer_idx=li), ffn_mult, dropout))
        elif arch == "clifford_hybrid":
            # Consumer-LLM Hybrid: (n_layers - 1) 0-Param Clifford Wave layers + 1 Attention layer in the middle/top
            attn_layer = n_layers // 2
            for li in range(n_layers):
                if li == attn_layer:
                    mixer = CausalRoPEAttention(d_model, n_heads, dropout)
                else:
                    mixer = ZeroBulkCliffordWaveMixer(d_model, max_kernel_len=128, layer_idx=li)
                self.blocks.append(LMBlock(d_model, mixer, ffn_mult, dropout))
        else:
            raise ValueError(f"Unknown arch: {arch}")

        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, self.out_classes, bias=False)
        if self.out_classes == vocab_size:
            self.lm_head.weight = self.embed.weight  # weight tying

    def forward(self, idx: torch.Tensor, n_loops_override: Optional[int] = None) -> torch.Tensor:
        x = self.embed(idx)
        if self.arch == "looped_transformer":
            loops = self.n_loops if n_loops_override is None else n_loops_override
            blk = self.blocks[0]
            for _ in range(loops):
                x = blk(x)
        else:
            for blk in self.blocks:
                x = blk(x)
        return self.lm_head(self.final_norm(x))

    def count_param_breakdown(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        mixer_p = sum(
            p.numel()
            for blk in self.blocks
            for p in blk.mixer.parameters()
            if p.requires_grad
        )
        ffn_p = sum(
            p.numel()
            for blk in self.blocks
            for p in blk.ffn.parameters()
            if p.requires_grad
        )
        return {
            "total_params": total,
            "mixer_bulk_params": mixer_p,
            "ffn_params": ffn_p,
            "embed_and_norm_params": total - mixer_p - ffn_p,
        }

    def estimate_kv_state_bytes(self, context_len: int, dtype_bytes: int = 2) -> int:
        """Exact inference KV-cache / recurrent state memory (bytes) for batch=1 at context_len."""
        D = self.d_model
        H = self.n_heads
        dk = D // H
        if self.arch == "transformer":
            # 2 (K, V) * n_layers * context_len * D
            return 2 * self.n_layers * context_len * D * dtype_bytes
        elif self.arch == "looped_transformer":
            # Separate KV cache per loop depth for standard causal decoding
            return 2 * self.n_loops * context_len * D * dtype_bytes
        elif self.arch == "positive_ssm":
            # O(1) vector state per layer: n_layers * D
            return self.n_layers * D * dtype_bytes
        elif self.arch == "zero_bulk_clifford":
            # O(1) multivector state (s, b) per layer: n_layers * D
            return self.n_layers * D * dtype_bytes
        elif self.arch == "clifford_rotor":
            # O(1) matrix rotor state (H * dk * dv) + wave state (D) per layer
            return self.n_layers * (H * dk * dk + D) * dtype_bytes
        elif self.arch == "clifford_hybrid":
            # 1 attention layer KV cache + (n_layers - 1) O(1) wave states
            return (2 * context_len * D + (self.n_layers - 1) * D) * dtype_bytes
        return 0

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int = 120, temperature: float = 0.8) -> torch.Tensor:
        self.eval()
        idx = prompt_ids.clone()
        for _ in range(max_new_tokens):
            ctx = idx[:, -128:]
            logits = self(ctx)[:, -1, :] / max(1e-4, temperature)
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx
