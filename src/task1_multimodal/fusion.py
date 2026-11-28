import torch
import torch.nn as nn
import torch.nn.functional as F


class MultimodalItemEncoder(nn.Module):
    def __init__(
        self,
        img_dim: int = 1024,
        txt_dim: int = 768,
        num_tags: int = 10000,
        num_levels: int = 32,
        hidden_dim: int = 256,
        out_dim: int = 128,
        dropout: float = 0.2,
    ):
        super().__init__()

        # 1. Projections unimodales (Image CLIP & Texte BERT)
        self.img_proj = nn.Sequential(
            nn.Linear(img_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.txt_proj = nn.Sequential(
            nn.Linear(txt_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 2. Encodage des attributs tabulaires (tags, likes, vues)
        self.tag_emb = nn.Embedding(num_tags, 32, padding_idx=0)
        self.likes_emb = nn.Embedding(num_levels, 16)
        self.views_emb = nn.Embedding(num_levels, 16)

        # 3. Porte de fusion multimodale (Gated Multimodal Unit)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )

        # 4. Tête de projection finale vers 128-d
        fusion_in_dim = hidden_dim + 32 + 16 + 16
        self.head = nn.Sequential(
            nn.Linear(fusion_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, img_emb, txt_emb, tags, likes_level, views_level):
        h_img = self.img_proj(img_emb)
        h_txt = self.txt_proj(txt_emb)

        # Fusion pondérée entre vision et texte
        z = self.gate(torch.cat([h_img, h_txt], dim=-1))
        h_mm = z * h_img + (1.0 - z) * h_txt

        # Agrégation des tags (moyenne sur les tags non nuls)
        tag_mask = (tags != 0).unsqueeze(-1).float()
        h_tags = (self.tag_emb(tags) * tag_mask).sum(dim=1) / tag_mask.sum(dim=1).clamp(min=1.0)

        h_likes = self.likes_emb(likes_level.clamp(0, self.likes_emb.num_embeddings - 1))
        h_views = self.views_emb(views_level.clamp(0, self.views_emb.num_embeddings - 1))

        # Concaténation + projection 128-d + normalisation L2
        combined = torch.cat([h_mm, h_tags, h_likes, h_views], dim=-1)
        out = self.head(combined)
        return F.normalize(out, p=2, dim=-1)