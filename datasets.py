"""
Build (center, context) training pairs from token streams.

skip_gram_pairs:  yields (center, context_word) - one example per pair.
cbow_windows:     yields (context_indices_list, center_word) - one example per center.

Both use a *dynamic* window size: for each center word we draw r ~ Uniform(1, window_size),
which gives nearer words higher effective weight, as in the original paper.
"""

import random
from typing import Iterator, List, Tuple

import torch
from torch.utils.data import Dataset


def skip_gram_pairs(
    tokens: List[int], window_size: int = 5, rng: random.Random | None = None
) -> Iterator[Tuple[int, int]]:
    rng = rng or random.Random(0)
    n = len(tokens)
    for i, center in enumerate(tokens):
        r = rng.randint(1, window_size)
        lo, hi = max(0, i - r), min(n, i + r + 1)
        for j in range(lo, hi):
            if j == i:
                continue
            yield center, tokens[j]


def cbow_windows(
    tokens: List[int], window_size: int = 5, rng: random.Random | None = None
) -> Iterator[Tuple[List[int], int]]:
    rng = rng or random.Random(0)
    n = len(tokens)
    for i, center in enumerate(tokens):
        r = rng.randint(1, window_size)
        lo, hi = max(0, i - r), min(n, i + r + 1)
        ctx = [tokens[j] for j in range(lo, hi) if j != i]
        if ctx:
            yield ctx, center


class SkipGramDataset(Dataset):
    """Materialized (center, context) tensor for fast batching."""

    def __init__(self, tokens: List[int], window_size: int = 5, seed: int = 0):
        rng = random.Random(seed)
        pairs = list(skip_gram_pairs(tokens, window_size, rng))
        self.centers = torch.tensor([p[0] for p in pairs], dtype=torch.long)
        self.contexts = torch.tensor([p[1] for p in pairs], dtype=torch.long)

    def __len__(self):
        return self.centers.size(0)

    def __getitem__(self, idx):
        return self.centers[idx], self.contexts[idx]


class CBOWDataset(Dataset):
    """Pads contexts to fixed length 2*window_size for batching;
    uses a mask so padding doesn't contribute to the mean."""

    def __init__(self, tokens: List[int], window_size: int = 5, seed: int = 0):
        rng = random.Random(seed)
        self.window_size = window_size
        max_ctx = 2 * window_size
        windows = list(cbow_windows(tokens, window_size, rng))

        n = len(windows)
        self.contexts = torch.zeros(n, max_ctx, dtype=torch.long)
        self.masks = torch.zeros(n, max_ctx, dtype=torch.float32)
        self.centers = torch.zeros(n, dtype=torch.long)

        for i, (ctx, center) in enumerate(windows):
            L = len(ctx)
            self.contexts[i, :L] = torch.tensor(ctx, dtype=torch.long)
            self.masks[i, :L] = 1.0
            self.centers[i] = center

    def __len__(self):
        return self.centers.size(0)

    def __getitem__(self, idx):
        return self.contexts[idx], self.masks[idx], self.centers[idx]
