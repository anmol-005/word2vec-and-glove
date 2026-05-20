"""
Tokenizer, vocabulary, and one-hot encoding.

Design choices:
- Lowercase + regex tokenization (keeps it simple; swap in spaCy/nltk if needed)
- Subsampling of frequent words a la Mikolov et al. 2013:
    P(discard w) = 1 - sqrt(t / f(w))
- Vocab supports min_count cutoff and <UNK> token
"""

import re
import math
import random
from collections import Counter
from typing import List, Dict, Iterable

import torch


_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


def tokenize(text: str) -> List[str]:
    """Lowercase + regex tokenize. Keeps simple contractions like don't."""
    return _TOKEN_RE.findall(text.lower())


class Vocabulary:
    def __init__(
        self,
        token_stream: Iterable[List[str]],
        min_count: int = 5,
        unk_token: str = "<UNK>",
    ):
        counter: Counter = Counter()
        for tokens in token_stream:
            counter.update(tokens)

        # Filter by min_count, then sort by frequency desc (stable for ties)
        kept = [(w, c) for w, c in counter.items() if c >= min_count]
        kept.sort(key=lambda x: (-x[1], x[0]))

        self.unk_token = unk_token
        self.itos: List[str] = [unk_token] + [w for w, _ in kept]
        self.stoi: Dict[str, int] = {w: i for i, w in enumerate(self.itos)}
        self.freqs: List[int] = [0] + [c for _, c in kept]
        self.total_count = sum(self.freqs)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: List[str]) -> List[int]:
        unk = self.stoi[self.unk_token]
        return [self.stoi.get(t, unk) for t in tokens]

    def freq(self, idx: int) -> float:
        return self.freqs[idx] / max(1, self.total_count)


def subsample(
    encoded: List[int],
    vocab: Vocabulary,
    threshold: float = 1e-4,
    rng: random.Random | None = None,
) -> List[int]:
    """
    Mikolov subsampling. Frequent words like 'the' get probabilistically dropped.
    Keep probability: P_keep(w) = sqrt(t / f(w)) clipped to [0,1].
    """
    rng = rng or random.Random(0)
    out = []
    for idx in encoded:
        f = vocab.freq(idx)
        if f <= 0:
            continue
        keep_prob = min(1.0, math.sqrt(threshold / f))
        if rng.random() < keep_prob:
            out.append(idx)
    return out


def one_hot(idx: int, vocab_size: int) -> torch.Tensor:
    """Reference implementation. NEVER actually use this in training -
    nn.Embedding does the same thing in O(1) memory."""
    v = torch.zeros(vocab_size)
    v[idx] = 1.0
    return v


if __name__ == "__main__":
    sample = "the quick brown fox jumps over the lazy dog the the the"
    tokens = tokenize(sample)
    vocab = Vocabulary([tokens], min_count=1)
    print(f"Vocab size: {len(vocab)}")
    print(f"Encoded: {vocab.encode(tokens)}")
    print(f"One-hot of 'fox': {one_hot(vocab.stoi['fox'], len(vocab))}")
