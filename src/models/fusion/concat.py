"""
Fusion simple par concaténation des représentations.
Entrée : dict {modal: (B, embed_dim)}
Sortie : (B, n_modalities * embed_dim)
"""
import torch
import torch.nn as nn
from typing import Dict


class ConcatFusion(nn.Module):
    """Concatène les embeddings de toutes les modalités présentes."""

    def __init__(self, embed_dim: int = 128, n_modalities: int = 2, out_dim: int = 256):
        super().__init__()
        self.proj = nn.Linear(embed_dim * n_modalities, out_dim)

    def forward(self, embeddings: Dict[str, torch.Tensor], mask: Dict[str, bool]) -> torch.Tensor:
        def _present(v):
            return bool(v.all().item()) if isinstance(v, torch.Tensor) else bool(v)
        vecs = [emb for m, emb in embeddings.items() if _present(mask.get(m, True))]
        x = torch.cat(vecs, dim=-1)
        return self.proj(x)
