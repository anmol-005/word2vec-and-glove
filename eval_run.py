"""Run nearest-neighbor + analogy + t-SNE evaluation on a saved checkpoint."""

import argparse
import torch

from preprocessing import Vocabulary
from evaluation import nearest_neighbors, analogy, plot_tsne


class _V(Vocabulary):
    # Re-hydrate without needing the corpus
    def __init__(self, itos, stoi):
        self.itos = itos
        self.stoi = stoi
        self.unk_token = "<UNK>"
        self.freqs = [0] * len(itos)
        self.total_count = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--tsne_out", default="tsne.png")
    args = ap.parse_args()

    blob = torch.load(args.ckpt, weights_only=False)
    E = blob["embeddings"]
    vocab = _V(blob["itos"], blob["stoi"])
    print(f"Loaded {args.ckpt}: {tuple(E.shape)}, |V|={len(vocab.itos)}\n")

    probe_words = ["king", "queen", "paris", "cat", "dog"]
    for w in probe_words:
        if w in vocab.stoi:
            nn = nearest_neighbors(w, vocab, E, k=5)
            print(f"NN({w:>6}): " + ", ".join(f"{x}({s:.2f})" for x, s in nn))

    print()
    analogies = [
        ("man", "king", "woman"),
        ("paris", "france", "berlin"),
        ("boy", "girl", "man"),
    ]
    for a, b, c in analogies:
        if all(w in vocab.stoi for w in (a, b, c)):
            res = analogy(a, b, c, vocab, E, k=3)
            preds = ", ".join(f"{x}({s:.2f})" for x, s in res)
            print(f"{a}:{b} :: {c}:?  ->  {preds}")

    # t-SNE on words that actually exist in the toy vocab
    words = [w for w in [
        "king", "queen", "prince", "princess", "man", "woman", "boy", "girl",
        "paris", "berlin", "rome", "madrid", "london", "tokyo",
        "france", "germany", "italy", "spain", "england", "japan",
        "cat", "dog", "apple", "orange", "bread", "butter", "coffee", "tea",
        "kingdom", "capital", "city", "field", "room", "chair", "ball",
    ] if w in vocab.stoi]
    plot_tsne(words, vocab, E, args.tsne_out)
    print(f"\nSaved t-SNE plot -> {args.tsne_out}")


if __name__ == "__main__":
    main()
