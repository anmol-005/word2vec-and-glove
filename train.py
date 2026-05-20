"""
End-to-end training driver.

Usage:
    python train.py --model skipgram --epochs 5
    python train.py --model cbow --epochs 5
    python train.py --model glove --epochs 30

For a real run, replace `load_corpus()` with code that reads text8 or your own corpus.
"""

import argparse
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from preprocessing import tokenize, Vocabulary, subsample
from negative_sampling import NegativeSampler
from datasets import SkipGramDataset, CBOWDataset
from models import SkipGramNS, CBOWNS
from glove import GloVe, build_cooccurrence


def load_corpus(path: str | None = None) -> str:
    """Read corpus file if given, else use a small built-in toy corpus."""
    if path and Path(path).exists():
        return Path(path).read_text(encoding="utf-8", errors="ignore")

    # Tiny toy corpus - just enough to verify the pipeline runs.
    # Replace with text8 / wikitext for real results.
    toy = """
    the king ruled his kingdom with wisdom and a strong army
    the queen ruled her kingdom with grace and a loyal court
    the prince will one day become king of the kingdom
    the princess will one day become queen of the kingdom
    a man walked into the room and sat on the chair
    a woman walked into the room and sat on the chair
    the boy ran across the field chasing the ball
    the girl ran across the field chasing the ball
    paris is the capital of france and a famous city
    berlin is the capital of germany and a famous city
    rome is the capital of italy and a famous city
    madrid is the capital of spain and a famous city
    london is the capital of england and a famous city
    tokyo is the capital of japan and a famous city
    cats and dogs are common pets in many homes
    apples and oranges are common fruits in many kitchens
    the cat sat on the warm sunny windowsill
    the dog sat on the warm sunny windowsill
    bread and butter are common foods on the breakfast table
    coffee and tea are common drinks on the breakfast table
    """
    # Repeat to give the model something to chew on
    return (toy + " ") * 200


def train_skipgram(tokens, vocab, args):
    sampler = NegativeSampler(vocab)
    ds = SkipGramDataset(tokens, window_size=args.window)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True)

    model = SkipGramNS(len(vocab), args.dim).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        t0 = time.time()
        total, n = 0.0, 0
        for centers, contexts in loader:
            centers = centers.to(args.device)
            contexts = contexts.to(args.device)
            negs = sampler.sample(centers.size(0) * args.k, exclude=contexts.repeat_interleave(args.k))
            negs = negs.view(centers.size(0), args.k).to(args.device)
            loss = model(centers, contexts, negs)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * centers.size(0)
            n += centers.size(0)
        print(f"[skipgram] epoch {epoch+1}/{args.epochs}  loss={total/n:.4f}  ({time.time()-t0:.1f}s)")
    return model.in_emb.weight.detach().cpu()


def train_cbow(tokens, vocab, args):
    sampler = NegativeSampler(vocab)
    ds = CBOWDataset(tokens, window_size=args.window)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True)

    model = CBOWNS(len(vocab), args.dim).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        t0 = time.time()
        total, n = 0.0, 0
        for contexts, masks, centers in loader:
            contexts = contexts.to(args.device)
            masks = masks.to(args.device)
            centers = centers.to(args.device)
            negs = sampler.sample(centers.size(0) * args.k, exclude=centers.repeat_interleave(args.k))
            negs = negs.view(centers.size(0), args.k).to(args.device)
            loss = model(contexts, masks, centers, negs)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * centers.size(0)
            n += centers.size(0)
        print(f"[cbow] epoch {epoch+1}/{args.epochs}  loss={total/n:.4f}  ({time.time()-t0:.1f}s)")
    return model.in_emb.weight.detach().cpu()


def train_glove(tokens, vocab, args):
    print("Building co-occurrence matrix...")
    i_idx, j_idx, x_ij = build_cooccurrence(tokens, len(vocab), window_size=args.window)
    print(f"  nnz entries: {len(x_ij)}")
    i_idx, j_idx, x_ij = (t.to(args.device) for t in (i_idx, j_idx, x_ij))

    model = GloVe(len(vocab), args.dim).to(args.device)
    opt = torch.optim.Adagrad(model.parameters(), lr=0.05)  # paper uses AdaGrad

    n = len(x_ij)
    bs = args.batch
    for epoch in range(args.epochs):
        t0 = time.time()
        perm = torch.randperm(n, device=args.device)
        total, count = 0.0, 0
        for s in range(0, n, bs):
            idx = perm[s : s + bs]
            loss = model(i_idx[idx], j_idx[idx], x_ij[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * idx.size(0)
            count += idx.size(0)
        print(f"[glove] epoch {epoch+1}/{args.epochs}  loss={total/count:.4f}  ({time.time()-t0:.1f}s)")
    return model.embeddings().cpu()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["skipgram", "cbow", "glove"], default="skipgram")
    p.add_argument("--corpus", type=str, default=None, help="path to text file; uses toy corpus if omitted")
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--window", type=int, default=4)
    p.add_argument("--min_count", type=int, default=2)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--k", type=int, default=5, help="negatives per positive (w2v only)")
    p.add_argument("--subsample_t", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="embeddings.pt")
    args = p.parse_args()

    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    text = load_corpus(args.corpus)
    raw = tokenize(text)
    vocab = Vocabulary([raw], min_count=args.min_count)
    encoded = vocab.encode(raw)
    encoded = subsample(encoded, vocab, threshold=args.subsample_t, rng=random.Random(args.seed))
    print(f"Vocab size: {len(vocab)}  |  tokens after subsampling: {len(encoded)}  |  device: {args.device}")

    if args.model == "skipgram":
        emb = train_skipgram(encoded, vocab, args)
    elif args.model == "cbow":
        emb = train_cbow(encoded, vocab, args)
    else:
        emb = train_glove(encoded, vocab, args)

    torch.save({"embeddings": emb, "itos": vocab.itos, "stoi": vocab.stoi}, args.out)
    print(f"Saved {args.out}  (shape {tuple(emb.shape)})")


if __name__ == "__main__":
    main()
