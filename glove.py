"""
GloVe (Pennington, Socher, Manning 2014) from scratch.

Step 1: build co-occurrence counts X_ij  with distance weighting 1/d
        (closer context words contribute more).
Step 2: factorize log X_ij  ≈  w_i · w~_j + b_i + b~_j
        weighted by  f(X_ij) = min(1, (X/x_max)^alpha).

Loss:  Σ_ij  f(X_ij) ( w_i · w~_j + b_i + b~_j - log X_ij )^2

Final word vector: w_i + w~_i  (sum of both matrices, as in the paper).
"""

import math
from collections import defaultdict
from typing import List, Tuple

import torch
import torch.nn as nn


def build_cooccurrence(
    tokens: List[int], vocab_size: int, window_size: int = 5
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns three parallel tensors (i_idx, j_idx, x_ij) for the nonzero entries
    of the co-occurrence matrix. Sparse format keeps memory manageable.
    """
    cooc = defaultdict(float)
    n = len(tokens)
    for i in range(n):
        wi = tokens[i]
        lo = max(0, i - window_size)
        for j in range(lo, i):
            wj = tokens[j]
            d = i - j
            cooc[(wi, wj)] += 1.0 / d
            cooc[(wj, wi)] += 1.0 / d   # symmetric

    items = list(cooc.items())
    i_idx = torch.tensor([k[0] for k, _ in items], dtype=torch.long)
    j_idx = torch.tensor([k[1] for k, _ in items], dtype=torch.long)
    x_ij = torch.tensor([v for _, v in items], dtype=torch.float32)
    return i_idx, j_idx, x_ij


class GloVe(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 100, x_max: float = 100.0, alpha: float = 0.75):
        super().__init__()
        self.x_max = x_max
        self.alpha = alpha
        self.w = nn.Embedding(vocab_size, embed_dim)
        self.w_tilde = nn.Embedding(vocab_size, embed_dim)
        self.b = nn.Embedding(vocab_size, 1)
        self.b_tilde = nn.Embedding(vocab_size, 1)

        scale = 0.5 / embed_dim
        nn.init.uniform_(self.w.weight, -scale, scale)
        nn.init.uniform_(self.w_tilde.weight, -scale, scale)
        nn.init.zeros_(self.b.weight)
        nn.init.zeros_(self.b_tilde.weight)

    def weighting(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x / self.x_max).pow(self.alpha), max=1.0)

    def forward(self, i_idx, j_idx, x_ij):
        wi = self.w(i_idx)
        wj = self.w_tilde(j_idx)
        bi = self.b(i_idx).squeeze(1)
        bj = self.b_tilde(j_idx).squeeze(1)

        dot = (wi * wj).sum(dim=1)
        diff = dot + bi + bj - torch.log(x_ij)
        loss = self.weighting(x_ij) * diff.pow(2)
        return loss.mean()

    def embeddings(self) -> torch.Tensor:
        """Final word vectors = w + w~"""
        return self.w.weight.detach() + self.w_tilde.weight.detach()
