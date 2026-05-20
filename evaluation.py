"""
Embedding evaluation tools.

- nearest_neighbors(word, k): cosine-similarity top-k
- analogy(a, b, c): solves a:b :: c:?  (e.g. king:man :: queen:?)
                   returns argmax_x cos(x, b - a + c)  excluding {a,b,c}
- plot_tsne: 2-D visualization of selected words
"""

from typing import List, Tuple

import torch
import torch.nn.functional as F

from preprocessing import Vocabulary


def _normalize(E: torch.Tensor) -> torch.Tensor:
    return F.normalize(E, p=2, dim=1)


def nearest_neighbors(
    word: str, vocab: Vocabulary, embeddings: torch.Tensor, k: int = 10
) -> List[Tuple[str, float]]:
    if word not in vocab.stoi:
        raise KeyError(f"{word!r} not in vocab")
    idx = vocab.stoi[word]
    E = _normalize(embeddings)
    sims = E @ E[idx]
    sims[idx] = -float("inf")
    top = torch.topk(sims, k)
    return [(vocab.itos[i], top.values[r].item()) for r, i in enumerate(top.indices.tolist())]


def analogy(
    a: str, b: str, c: str, vocab: Vocabulary, embeddings: torch.Tensor, k: int = 5
) -> List[Tuple[str, float]]:
    """Solve a:b :: c:?  --> returns top-k candidates."""
    for w in (a, b, c):
        if w not in vocab.stoi:
            raise KeyError(f"{w!r} not in vocab")
    E = _normalize(embeddings)
    target = E[vocab.stoi[b]] - E[vocab.stoi[a]] + E[vocab.stoi[c]]
    target = F.normalize(target, p=2, dim=0)
    sims = E @ target
    # exclude input words
    for w in (a, b, c):
        sims[vocab.stoi[w]] = -float("inf")
    top = torch.topk(sims, k)
    return [(vocab.itos[i], top.values[r].item()) for r, i in enumerate(top.indices.tolist())]


def plot_tsne(
    words: List[str], vocab: Vocabulary, embeddings: torch.Tensor, out_path: str,
    perplexity: int = 15, seed: int = 0,
):
    """Project given words to 2D via t-SNE and save a scatter PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    idxs = [vocab.stoi[w] for w in words if w in vocab.stoi]
    kept = [w for w in words if w in vocab.stoi]
    X = embeddings[idxs].cpu().numpy()
    perp = min(perplexity, max(2, len(idxs) - 1))
    proj = TSNE(n_components=2, perplexity=perp, init="pca",
                random_state=seed, learning_rate="auto").fit_transform(X)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(proj[:, 0], proj[:, 1], s=20)
    for i, w in enumerate(kept):
        ax.annotate(w, (proj[i, 0], proj[i, 1]), fontsize=9,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_title("t-SNE of learned word embeddings")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
