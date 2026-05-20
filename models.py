"""
Word2Vec models with negative sampling.

Two embedding matrices:
  in_emb  : "input" / center embeddings (the ones you typically use afterwards)
  out_emb : "output" / context embeddings

Loss (per Mikolov 2013, NEG):
  L = -log σ(v_c · v_w)  -  Σ_k log σ(-v_c · v_{n_k})

For skip-gram, v_c = in_emb(center), v_w = out_emb(context).
For CBOW,      v_c = mean(in_emb(context_words)), v_w = out_emb(center).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SkipGramNS(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 100):
        super().__init__()
        self.in_emb = nn.Embedding(vocab_size, embed_dim)
        self.out_emb = nn.Embedding(vocab_size, embed_dim)

        # Mikolov-style init
        nn.init.uniform_(self.in_emb.weight, -0.5 / embed_dim, 0.5 / embed_dim)
        nn.init.zeros_(self.out_emb.weight)

    def forward(self, centers, contexts, negatives):
        """
        centers:   (B,)
        contexts:  (B,)
        negatives: (B, K)
        returns scalar loss
        """
        v_c = self.in_emb(centers)             # (B, D)
        v_w = self.out_emb(contexts)           # (B, D)
        v_n = self.out_emb(negatives)          # (B, K, D)

        pos_score = (v_c * v_w).sum(dim=1)                          # (B,)
        neg_score = torch.bmm(v_n, v_c.unsqueeze(2)).squeeze(2)     # (B, K)

        pos_loss = F.logsigmoid(pos_score)
        neg_loss = F.logsigmoid(-neg_score).sum(dim=1)
        return -(pos_loss + neg_loss).mean()


class CBOWNS(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 100):
        super().__init__()
        self.in_emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.out_emb = nn.Embedding(vocab_size, embed_dim)

        nn.init.uniform_(self.in_emb.weight, -0.5 / embed_dim, 0.5 / embed_dim)
        nn.init.zeros_(self.out_emb.weight)
        with torch.no_grad():
            self.in_emb.weight[0].zero_()  # padding row

    def forward(self, contexts, masks, centers, negatives):
        """
        contexts:  (B, C)        long
        masks:     (B, C)        float (1 = real token, 0 = padding)
        centers:   (B,)
        negatives: (B, K)
        """
        v_ctx = self.in_emb(contexts)                                # (B, C, D)
        v_ctx = v_ctx * masks.unsqueeze(2)
        denom = masks.sum(dim=1, keepdim=True).clamp(min=1.0)
        v_c = v_ctx.sum(dim=1) / denom                               # (B, D)

        v_w = self.out_emb(centers)                                  # (B, D)
        v_n = self.out_emb(negatives)                                # (B, K, D)

        pos_score = (v_c * v_w).sum(dim=1)
        neg_score = torch.bmm(v_n, v_c.unsqueeze(2)).squeeze(2)

        pos_loss = F.logsigmoid(pos_score)
        neg_loss = F.logsigmoid(-neg_score).sum(dim=1)
        return -(pos_loss + neg_loss).mean()
