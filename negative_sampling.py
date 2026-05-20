"""
Negative sampling table.

Mikolov's unigram^0.75 distribution: P(w) ∝ count(w)^0.75
Implemented as an alias-like lookup table for O(1) sampling.
"""

import numpy as np
import torch

from preprocessing import Vocabulary


class NegativeSampler:
    def __init__(self, vocab: Vocabulary, power: float = 0.75, table_size: int = int(1e7)):
        freqs = np.array(vocab.freqs, dtype=np.float64)
        # Don't sample <UNK> as a negative
        freqs[0] = 0.0
        probs = np.power(freqs, power)
        probs /= probs.sum()

        # Discrete sampling table - faster than torch.multinomial in training loop
        counts = np.round(probs * table_size).astype(np.int64)
        table = np.repeat(np.arange(len(vocab)), counts)
        # Shuffle so sequential draws are independent
        rng = np.random.default_rng(0)
        rng.shuffle(table)
        self.table = torch.from_numpy(table)

    def sample(self, n: int, exclude: torch.Tensor | None = None) -> torch.Tensor:
        """Draw n negatives. `exclude` shape (n,) - resample collisions."""
        idx = torch.randint(0, len(self.table), (n,))
        samples = self.table[idx]
        if exclude is not None:
            # Resample any collision with the positive target
            mask = samples == exclude
            tries = 0
            while mask.any() and tries < 10:
                idx2 = torch.randint(0, len(self.table), (mask.sum().item(),))
                samples[mask] = self.table[idx2]
                mask = samples == exclude
                tries += 1
        return samples


if __name__ == "__main__":
    from preprocessing import tokenize, Vocabulary
    text = "the quick brown fox jumps over the lazy dog " * 20
    vocab = Vocabulary([tokenize(text)], min_count=1)
    sampler = NegativeSampler(vocab, table_size=10000)
    print("5 negative samples:", [vocab.itos[i] for i in sampler.sample(5).tolist()])
