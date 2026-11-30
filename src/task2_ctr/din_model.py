import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalActivationUnit(nn.Module):
    """Module d'attention ciblée (DIN) mesurant l'affinité entre la vidéo candidate et chaque vidéo de l'historique."""

    def __init__(self, embed_dim: int, hidden_units=(128, 64), dropout: float = 0.1):
        super().__init__()
        # Entrée : [hist, target, hist - target, hist * target] -> 4 * embed_dim
        in_dim = embed_dim * 4
        layers = []
        for h in hidden_units:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.PReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, target_emb: torch.Tensor, hist_emb: torch.Tensor, hist_mask: torch.Tensor) -> torch.Tensor:
        """
        target_emb : (B, D)
        hist_emb   : (B, L, D)
        hist_mask  : (B, L) booléen (True si item valide, False si padding 0)
        """
        seq_len = hist_emb.size(1)
        target_expanded = target_emb.unsqueeze(1).expand(-1, seq_len, -1)  # (B, L, D)

        att_input = torch.cat(
            [
                hist_emb,
                target_expanded,
                hist_emb - target_expanded,
                hist_emb * target_expanded,
            ],
            dim=-1,
        )  # (B, L, 4D)

        scores = self.mlp(att_input).squeeze(-1)  # (B, L)
        scores = scores.masked_fill(~hist_mask, -1e4)  # Compatible FP16/AMP

        att_weights = F.softmax(scores, dim=-1) * hist_mask.float()  # (B, L)
        user_interest = torch.bmm(att_weights.unsqueeze(1), hist_emb).squeeze(1)  # (B, D)
        return user_interest


class DINCTRPredictor(nn.Module):
    """Modèle de prédiction CTR exploitant les embeddings multimodaux figés (128-d) + tags + user_id."""

    def __init__(
        self,
        pretrained_item_embs: torch.Tensor,
        item_tags_table: torch.Tensor,
        num_users: int,
        num_tags: int,
        user_dim: int = 32,
        tag_dim: int = 32,
        mlp_dims=(256, 128),
        dropout: float = 0.25,
    ):
        super().__init__()
        item_dim = pretrained_item_embs.size(1)  # 128

        # 1. Table figée des représentations multimodales issues de la Task 1
        self.item_emb = nn.Embedding.from_pretrained(
            pretrained_item_embs,
            freeze=True,
            padding_idx=0,
        )

        # 2. Table des tags par item (enregistrée comme buffer GPU) + embedding entraînable des tags
        self.register_buffer("item_tags_table", item_tags_table)
        self.tag_emb = nn.Embedding(num_tags, tag_dim, padding_idx=0)

        # 3. Embedding collaboratif des utilisateurs (indice 0 = utilisateur inconnu / padding)
        self.user_emb = nn.Embedding(num_users, user_dim, padding_idx=0)
        self.user_dropout = nn.Dropout(dropout)

        # Dimension complète d'une vidéo : 128 (multimodal) + 32 (tags) = 160
        full_item_dim = item_dim + tag_dim
        self.item_norm = nn.LayerNorm(full_item_dim)

        # 4. Attention ciblée DIN sur la séquence historique
        self.attention = LocalActivationUnit(embed_dim=full_item_dim, hidden_units=(128, 64), dropout=0.1)

        # 5. MLP final de classification binaire
        # Concaténation : [user_emb, target, interest, target * interest, target - interest]
        mlp_in_dim = user_dim + full_item_dim * 4
        mlp_layers = []
        in_d = mlp_in_dim
        for h_dim in mlp_dims:
            mlp_layers.extend(
                [
                    nn.Linear(in_d, h_dim),
                    nn.BatchNorm1d(h_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                ]
            )
            in_d = h_dim
        mlp_layers.append(nn.Linear(in_d, 1))
        self.classifier = nn.Sequential(*mlp_layers)

    def _encode_items(self, item_ids: torch.Tensor) -> torch.Tensor:
        """Construit le vecteur complet (multimodal 128-d + moyenne des tags 32-d) pour des IDs quelconques."""
        mm_vec = self.item_emb(item_ids)  # (..., 128)

        tags = self.item_tags_table[item_ids]  # (..., 5)
        tag_vecs = self.tag_emb(tags)  # (..., 5, 32)
        tag_mask = (tags != 0).unsqueeze(-1).float()  # (..., 5, 1)
        pooled_tags = (tag_vecs * tag_mask).sum(dim=-2) / tag_mask.sum(dim=-2).clamp(min=1.0)

        item_vec = torch.cat([mm_vec, pooled_tags], dim=-1)
        return self.item_norm(item_vec)

    def forward(self, user_ids: torch.Tensor, target_ids: torch.Tensor, hist_ids: torch.Tensor) -> torch.Tensor:
        # Gestion sécurisée des utilisateurs absents du train (remappés vers 0)
        safe_user_ids = torch.where(
            (user_ids >= 0) & (user_ids < self.user_emb.num_embeddings),
            user_ids,
            torch.zeros_like(user_ids),
        )
        u_vec = self.user_dropout(self.user_emb(safe_user_ids))  # (B, 32)

        target_vec = self._encode_items(target_ids)  # (B, 160)
        hist_vec = self._encode_items(hist_ids)  # (B, 50, 160)
        hist_mask = hist_ids != 0  # (B, 50)

        interest_vec = self.attention(target_vec, hist_vec, hist_mask)  # (B, 160)

        features = torch.cat(
            [
                u_vec,
                target_vec,
                interest_vec,
                target_vec * interest_vec,
                target_vec - interest_vec,
            ],
            dim=-1,
        )  # (B, 672)

        logits = self.classifier(features).squeeze(-1)  # (B,)
        return logits