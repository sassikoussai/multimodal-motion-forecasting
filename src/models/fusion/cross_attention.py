"""
Fusion par cross-attention (architecture retenue en Tâche 3).
Chaque modalité interroge les autres via Q-K-V multi-tête.
Entrée : dict {modal: (B, embed_dim)}
Sortie : (B, out_dim)
"""
import torch
import torch.nn as nn
from typing import Dict


class CrossAttentionFusion(nn.Module):
    """
    Cross-attention entre deux modalités A et B :
      - Q provient de A, K/V proviennent de B → contexte de B vu par A
      - Q provient de B, K/V proviennent de A → contexte de A vu par B
    Les deux représentations enrichies sont concaténées puis projetées.
    """

    def __init__(self, embed_dim: int = 256, num_heads: int = 4,
                 dropout: float = 0.1, out_dim: int = 256):
        super().__init__()
        self.attn_a2b = nn.MultiheadAttention(embed_dim, num_heads,
                                               dropout=dropout, batch_first=True)
        self.attn_b2a = nn.MultiheadAttention(embed_dim, num_heads,
                                               dropout=dropout, batch_first=True)
        self.norm_a = nn.LayerNorm(embed_dim)
        self.norm_b = nn.LayerNorm(embed_dim)
        self.proj = nn.Sequential(
            nn.Linear(embed_dim * 2, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, embeddings: Dict[str, torch.Tensor], mask: Dict[str, bool]) -> torch.Tensor:
        keys = list(embeddings.keys())
        # Reshape to (B, 1, D) for MultiheadAttention
        embs = {m: embeddings[m].unsqueeze(1) for m in keys}

        a_key, b_key = keys[0], keys[1]
        a, b = embs[a_key], embs[b_key]

        # A attends to B
        ca, _ = self.attn_a2b(query=a, key=b, value=b)
        a_out = self.norm_a((a + ca).squeeze(1))

        # B attends to A
        cb, _ = self.attn_b2a(query=b, key=a, value=a)
        b_out = self.norm_b((b + cb).squeeze(1))

        return self.proj(torch.cat([a_out, b_out], dim=-1))
