# Word2Vec & GloVe from Scratch (PyTorch)

Clean implementations of:

- **Tokenizer** + **Vocabulary** with `<UNK>` and `min_count` cutoff
- **One-hot encoding** (reference only — `nn.Embedding` is the production path)
- **Mikolov subsampling** of frequent words
- **Negative sampling** from the unigram^0.75 distribution
- **Skip-gram with NS**
- **CBOW with NS**
- **GloVe** (co-occurrence + weighted least squares)
- **Evaluation:** cosine nearest neighbors, analogy solver (`king - man + woman ≈ queen`), t-SNE plotting

## Files

| File | Purpose |
|---|---|
| `preprocessing.py` | Tokenizer, `Vocabulary`, subsampling, one-hot |
| `negative_sampling.py` | Unigram^0.75 sampling table |
| `datasets.py` | Skip-gram pair generation + CBOW windowing (dynamic window) |
| `models.py` | `SkipGramNS`, `CBOWNS` (two embedding matrices, NEG loss) |
| `glove.py` | Co-occurrence builder + GloVe model |
| `evaluation.py` | NN search, analogy, t-SNE |
| `train.py` | Training driver — `--model {skipgram,cbow,glove}` |
| `eval_run.py` | Loads a checkpoint and prints NN/analogies/t-SNE |

## Run

```bash
# Train each variant on the built-in toy corpus
python train.py --model skipgram --epochs 8  --out emb_skipgram.pt
python train.py --model cbow     --epochs 8  --out emb_cbow.pt
python train.py --model glove    --epochs 50 --out emb_glove.pt

# Evaluate
python eval_run.py emb_skipgram.pt --tsne_out tsne_skipgram.png
```

## Using a real corpus

Replace the toy text with `text8` (~100MB, ~17M tokens) — that's what Mikolov used:

```bash
wget http://mattmahoney.net/dc/text8.zip && unzip text8.zip
python train.py --model skipgram --corpus text8 --dim 100 --window 5 \
    --epochs 5 --batch 4096 --min_count 5
```

On text8 expect `man : king :: woman : queen` and `paris : france :: berlin : germany` to land in top-1.

## Key math (skip-gram NS)

For one (center `c`, context `w`) pair with K sampled negatives `n_1..n_K`:

```
L = -log σ(v_c · v_w) - Σ_k log σ(-v_c · v_{n_k})
```

Two embedding matrices: `v_c` from `in_emb`, `v_w` and `v_{n_k}` from `out_emb`. After training, the **input** matrix is what you ship — that's the convention.

## Key math (GloVe)

```
L = Σ_{i,j: X_ij > 0}  f(X_ij) · (w_i · w̃_j + b_i + b̃_j - log X_ij)^2
f(x) = min(1, (x / x_max)^α)         x_max=100, α=0.75
```

Final word vector = `w_i + w̃_i`.

## Design notes

- **Dynamic window:** for each center, draw `r ~ Uniform(1, window_size)` — gives nearer words higher effective weight (matches the original C code).
- **Subsampling threshold** `t=1e-3` to `1e-5` typical; drop probability is `1 - sqrt(t/f)`.
- **NS init:** input embeddings uniform in `[-0.5/D, 0.5/D]`, output embeddings zeroed.
  Important — random output embeddings make early gradients unstable.
- **CBOW padding:** padded to `2*window_size` with mask, so the mean over context is computed correctly.
- **GloVe optimizer:** AdaGrad per the paper. Adam works fine too, but AdaGrad is well-suited to the very sparse parameter updates here.

## Extensions you can add

- **Hierarchical softmax** as an alternative to NS — build a Huffman tree over the vocabulary; the loss becomes Π σ(±v_c · v_n) along the path. Useful for very large vocabs.
- **Word-similarity benchmarks:** WordSim-353, SimLex-999 — load the pair-rating files and report Spearman correlation between cosine sim and human judgments.
- **Analogy benchmarks:** Google's `questions-words.txt` (capitals, currencies, gender, verb tenses, etc.) — compute top-1 accuracy.
- **fastText-style subword embeddings:** sum character n-gram embeddings into each word vector — handles OOVs.
- **Phrase detection** with PMI thresholding before training (`new_york` → one token).
