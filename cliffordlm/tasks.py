"""Benchmarks for the Clifford-Dirac Language Model Architecture A/B Study.

1. Parity State Tracking (Z_2 group, OOD length generalization L=16 -> 32, 64, 128)
2. Non-Abelian Group State Tracking (S_5 permutation tracking: track slot of ball 0
   under arbitrary sequence of swaps/3-cycles, OOD length L=16 -> 32, 64, 128)
3. Multi-Query Associative Recall (MQAR: arbitrary key-value fact lookup)
4. Real Natural Language Modeling (TinyShakespeare 1.1 MB English prose, 65-char vocab)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch


# =============================================================================
# 1. Parity State Tracking (Z_2 — tests negative eigenvalue / reflection)
# =============================================================================

def generate_parity_dataset(
    n_samples: int,
    seq_len: int,
    seed: int = 42,
    variable_len: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate binary sequences (tokens in {0, 1}) and running XOR parity targets.

    At every position t, target[t] = (sum_{i<=t} x[i]) mod 2.
    Chance accuracy = 50.0%.
    """
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, size=(n_samples, seq_len), dtype=np.int64)
    Y = np.cumsum(X, axis=1) % 2
    if variable_len:
        # Mask out random prefix lengths only? Better: every step is supervised,
        # which directly teaches causal state tracking across all prefixes 1..seq_len!
        pass
    return torch.from_numpy(X), torch.from_numpy(Y)


# =============================================================================
# 2. Non-Abelian Group State Tracking: S_5 Permutation Tracking
# =============================================================================
# 5 slots {0, 1, 2, 3, 4}. Initial ball position = 0.
# Vocabulary = 15 group generators (all 10 pairwise swaps (i,j) + 5 identity/cycles):
#   0: identity
#   1..10: transpositions (i, j) for 0 <= i < j < 5
#   11: cyclic shift +1 (0->1->2->3->4->0)
#   12: cyclic shift -1 (0->4->3->2->1->0)
#   13: 3-cycle (0->1->2->0)
#   14: 3-cycle (2->3->4->2)
# At every step t, target[t] = current slot (in {0..4}) of the tracked ball!
# S_5 is non-solvable (NC^1-complete), proving a hard theoretical barrier for
# fixed-depth Transformers (TC^0) and diagonal positive SSMs!

def _build_s5_generators() -> List[List[int]]:
    gens: List[List[int]] = [[0, 1, 2, 3, 4]]  # 0: identity
    for i in range(5):
        for j in range(i + 1, 5):
            p = [0, 1, 2, 3, 4]
            p[i], p[j] = p[j], p[i]
            gens.append(p)
    gens.append([1, 2, 3, 4, 0])  # 11: +1 shift
    gens.append([4, 0, 1, 2, 3])  # 12: -1 shift
    gens.append([1, 2, 0, 3, 4])  # 13: 3-cycle (0 1 2)
    gens.append([0, 1, 3, 4, 2])  # 14: 3-cycle (2 3 4)
    return gens


S5_GENERATORS = np.array(_build_s5_generators(), dtype=np.int64)  # (15, 5)


def generate_s5_dataset(
    n_samples: int,
    seq_len: int,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate S_5 non-abelian group state-tracking sequences.

    Inputs: (N, L) generator tokens in {0..14}
    Targets: (N, L) tracked ball slot in {0..4} after applying tokens 0..t.
    Chance accuracy = 20.0%.
    """
    rng = np.random.default_rng(seed)
    X = rng.integers(0, len(S5_GENERATORS), size=(n_samples, seq_len), dtype=np.int64)
    Y = np.zeros((n_samples, seq_len), dtype=np.int64)
    pos = np.zeros(n_samples, dtype=np.int64)  # ball always starts at slot 0
    for t in range(seq_len):
        pos = S5_GENERATORS[X[:, t], pos]
        Y[:, t] = pos
    return torch.from_numpy(X), torch.from_numpy(Y)


# =============================================================================
# 3. Multi-Query Associative Recall (MQAR — Needle-in-a-Haystack Fact Retrieval)
# =============================================================================

def generate_mqar_dataset(
    n_samples: int,
    n_kv_pairs: int = 8,
    n_queries: int = 4,
    n_keys: int = 16,
    n_vals: int = 16,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate Multi-Query Associative Recall (MQAR) sequences.

    Token layout:
      [k_1, v_1, k_2, v_2, ..., k_K, v_K, SEP, q_1, a_1, q_2, a_2, ..., q_Q, a_Q]
    Vocabulary:
      0 .. n_keys-1                      : keys
      n_keys .. n_keys+n_vals-1          : values
      n_keys + n_vals                    : SEP token
    Next-token prediction: evaluate strictly on predicting a_j immediately after q_j!
    Returns:
      X: (N, L) input sequence
      Y: (N, L) next-token target sequence (-100 ignored everywhere except query answers!)
      query_mask: (N, L) bool mask of query answer positions
    Chance accuracy on query positions = 1 / n_vals (6.25%).
    """
    rng = np.random.default_rng(seed)
    sep_tok = n_keys + n_vals
    total_len = 2 * n_kv_pairs + 1 + 2 * n_queries
    seq = np.zeros((n_samples, total_len), dtype=np.int64)

    for i in range(n_samples):
        keys = rng.choice(n_keys, size=n_kv_pairs, replace=False)
        vals = rng.integers(0, n_vals, size=n_kv_pairs) + n_keys
        for p in range(n_kv_pairs):
            seq[i, 2 * p] = keys[p]
            seq[i, 2 * p + 1] = vals[p]
        seq[i, 2 * n_kv_pairs] = sep_tok
        q_idxs = rng.choice(n_kv_pairs, size=n_queries, replace=False)
        base = 2 * n_kv_pairs + 1
        for q_i, idx in enumerate(q_idxs):
            seq[i, base + 2 * q_i] = keys[idx]
            seq[i, base + 2 * q_i + 1] = vals[idx]

    X = seq[:, :-1].copy()
    Y = np.full_like(X, -100)
    mask = np.zeros_like(X, dtype=bool)
    base = 2 * n_kv_pairs + 1
    for q_i in range(n_queries):
        # At input position (base + 2*q_i), input is q_j and next token is a_j!
        pos = base + 2 * q_i
        Y[:, pos] = seq[:, pos + 1]
        mask[:, pos] = True

    return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(mask)


# =============================================================================
# 4. Real Natural Language Modeling: TinyShakespeare (1.1 MB Real English)
# =============================================================================

class CharTextDataset:
    """Character-level real English dataset with strict chronological train/val split."""

    def __init__(self, text_path: Path, val_frac: float = 0.10):
        text = text_path.read_text(encoding="utf-8")
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.stoi: Dict[str, int] = {ch: i for i, ch in enumerate(chars)}
        self.itos: Dict[int, str] = {i: ch for i, ch in enumerate(chars)}
        data = np.array([self.stoi[c] for c in text], dtype=np.int64)
        split = int(len(data) * (1.0 - val_frac))
        self.train_data = torch.from_numpy(data[:split])
        self.val_data = torch.from_numpy(data[split:])

    def encode(self, s: str) -> List[int]:
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids: List[int]) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def sample_batch(
        self, split: str, batch_size: int, seq_len: int, rng: np.random.Generator
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        src = self.train_data if split == "train" else self.val_data
        max_start = len(src) - seq_len - 1
        starts = rng.integers(0, max_start, size=batch_size)
        x = torch.stack([src[s : s + seq_len] for s in starts])
        y = torch.stack([src[s + 1 : s + seq_len + 1] for s in starts])
        return x, y

    def fixed_val_batches(
        self, n_batches: int, batch_size: int, seq_len: int
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Deterministic non-overlapping slices across the held-out val split."""
        batches = []
        stride = seq_len
        max_chunks = (len(self.val_data) - seq_len - 1) // stride
        total_needed = min(n_batches * batch_size, max_chunks)
        xs, ys = [], []
        for k in range(total_needed):
            s = k * stride
            xs.append(self.val_data[s : s + seq_len])
            ys.append(self.val_data[s + 1 : s + seq_len + 1])
            if len(xs) == batch_size:
                batches.append((torch.stack(xs), torch.stack(ys)))
                xs, ys = [], []
        return batches
