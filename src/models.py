"""
Definisi arsitektur model Unimodal (S1, S2, S3) dan Multimodal (S4, S5, S6)
sesuai rancangan Gambar 3.2 dan Subbab 3.4 Proposal:
- Visual Encoder : Swin Transformer (`swin_tiny_patch4_window7_224`) dengan partial fine-tuning
- Text Encoder 1 : IndoBERT (`indobenchmark/indobert-base-p1`)
- Text Encoder 2 : BiLSTM + Word2Vec (CBOW 200d)
- Projection     : Linear -> LayerNorm -> GELU -> Dropout (d in {256, 512})
- Fusion         : Concatenation atau Bidirectional Multi-Head Cross-Modal Attention (token-level)
- Classifier     : Dense -> ReLU -> Dropout -> Linear(2)
"""

from __future__ import annotations

from typing import Literal, Optional, Tuple

import timm
import torch
import torch.nn as nn
from transformers import AutoModel

from configs.config import INDOBERT_MODEL_NAME, SWIN_MODEL_NAME, W2V_VECTOR_SIZE


class ProjectionBlock(nn.Module):
    """Blok proyeksi bersama: Linear -> LayerNorm -> GELU -> Dropout."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ClassificationHead(nn.Module):
    """Classification head: Dense -> ReLU -> Dropout -> Linear(2)."""

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.3, num_classes: int = 2) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class SwinVisualEncoder(nn.Module):
    """
    Encoder Visual berbasis Swin-Tiny (`swin_tiny_patch4_window7_224`).
    Mendukung partial fine-tuning dengan membekukan patch_embed dan `freeze_stages` tahap awal.
    Mengembalikan:
      - pooled: (B, 768) via global average pooling
      - tokens: (B, 49, 768) spatial patch tokens (aman lintas versi timm NHWC/NCHW)
    """

    def __init__(
        self,
        model_name: str = SWIN_MODEL_NAME,
        pretrained: bool = True,
        freeze_stages: int = 2,
    ) -> None:
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.out_dim = int(self.backbone.num_features)
        self.freeze_stages = int(freeze_stages)
        self._apply_partial_freeze(self.freeze_stages)

    def _apply_partial_freeze(self, freeze_stages: int) -> None:
        if freeze_stages <= 0:
            return
        if hasattr(self.backbone, "patch_embed"):
            for p in self.backbone.patch_embed.parameters():
                p.requires_grad = False
        if hasattr(self.backbone, "layers"):
            n_freeze = min(freeze_stages, len(self.backbone.layers))
            for idx in range(n_freeze):
                for p in self.backbone.layers[idx].parameters():
                    p.requires_grad = False

    def forward(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone.forward_features(pixel_values)
        if feat.ndim == 4:
            if feat.shape[-1] == self.out_dim:
                # NHWC: (B, 7, 7, 768) -> (B, 49, 768)
                tokens = feat.reshape(feat.shape[0], -1, self.out_dim)
            else:
                # NCHW: (B, 768, 7, 7) -> (B, 49, 768)
                tokens = feat.flatten(2).transpose(1, 2)
        elif feat.ndim == 3:
            tokens = feat
        else:
            raise RuntimeError(f"Bentuk fitur Swin tidak terduga: {feat.shape}")

        pooled = tokens.mean(dim=1)
        return pooled, tokens


class IndoBERTEncoder(nn.Module):
    """
    Encoder Teks Varian 1 berbasis `indobenchmark/indobert-base-p1`.
    Mengembalikan:
      - cls_out : (B, 768) vektor representasi [CLS]
      - seq_out : (B, L, 768) seluruh hidden states urutan token
    """

    def __init__(self, model_name: str = INDOBERT_MODEL_NAME) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        self.out_dim = int(self.backbone.config.hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        seq_out = outputs.last_hidden_state
        cls_out = seq_out[:, 0, :]
        return cls_out, seq_out


class BiLSTMEncoder(nn.Module):
    """
    Encoder Teks Varian 2 berbasis BiLSTM + Word2Vec CBOW 200d (dilatih per fold).
    Mengembalikan:
      - pooled  : (B, 2 * hidden_dim) melalui masked max-pooling (aman AMP FP16)
      - seq_out : (B, L, 2 * hidden_dim) seluruh hidden states urutan token
    """

    def __init__(
        self,
        embedding_matrix: Optional[torch.Tensor] = None,
        vocab_size: Optional[int] = None,
        embedding_dim: int = W2V_VECTOR_SIZE,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if embedding_matrix is not None:
            self.embedding = nn.Embedding.from_pretrained(
                embedding_matrix.clone().detach().float(),
                freeze=False,
                padding_idx=0,
            )
            emb_dim = int(embedding_matrix.shape[1])
        else:
            if vocab_size is None:
                raise ValueError("embedding_matrix atau vocab_size harus diisi.")
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
            emb_dim = int(embedding_dim)

        self.emb_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_dim = int(hidden_dim * 2)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = input_ids.size(1)
        embedded = self.emb_dropout(self.embedding(input_ids))

        lengths = attention_mask.sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        seq_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=seq_len
        )

        # Masked max-pooling yang aman untuk AMP FP16 (hindari -1e9 overflow pada float16)
        pad_mask = attention_mask == 0
        neg_inf = -1e4 if seq_out.dtype == torch.float16 else -1e9
        masked_seq = seq_out.masked_fill(pad_mask.unsqueeze(-1), neg_inf)
        pooled = masked_seq.max(dim=1).values
        return pooled, seq_out


class UnimodalTextModel(nn.Module):
    """Model Unimodal Teks untuk S1 (IndoBERT) dan S2 (BiLSTM + Word2Vec)."""

    def __init__(
        self,
        text_encoder: nn.Module,
        proj_dim: int = 256,
        text_dropout: float = 0.2,
        head_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.text_encoder = text_encoder
        self.text_proj = ProjectionBlock(text_encoder.out_dim, proj_dim, dropout=text_dropout)
        self.classifier = ClassificationHead(
            in_dim=proj_dim,
            hidden_dim=max(proj_dim // 2, 64),
            dropout=head_dropout,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        pooled, _ = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        z = self.text_proj(pooled)
        return self.classifier(z)


class UnimodalVisualModel(nn.Module):
    """Model Unimodal Visual untuk S3 (Swin-Tiny)."""

    def __init__(
        self,
        visual_encoder: SwinVisualEncoder,
        proj_dim: int = 256,
        visual_dropout: float = 0.2,
        head_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.visual_encoder = visual_encoder
        self.visual_proj = ProjectionBlock(visual_encoder.out_dim, proj_dim, dropout=visual_dropout)
        self.classifier = ClassificationHead(
            in_dim=proj_dim,
            hidden_dim=max(proj_dim // 2, 64),
            dropout=head_dropout,
        )

    def forward(self, pixel_values: torch.Tensor, **kwargs) -> torch.Tensor:
        pooled, _ = self.visual_encoder(pixel_values)
        z = self.visual_proj(pooled)
        return self.classifier(z)


class BidirectionalCrossModalAttention(nn.Module):
    """
    Fusi Cross-Modal Attention dua arah pada level token (Subbab 3.4 & Gambar 3.2):
    - Visual patch tokens (B, 49, d) melakukan cross-attention ke text tokens (B, L, d)
    - Text tokens (B, L, d) melakukan cross-attention ke visual patch tokens (B, 49, d)
    Dilanjutkan residual + LayerNorm, masked mean pooling, dan penggabungan (B, 2d).
    """

    def __init__(self, embed_dim: int = 256, num_heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.v2t_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.t2v_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm_v = nn.LayerNorm(embed_dim)
        self.norm_t = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        v_tokens: torch.Tensor,
        t_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        text_key_padding_mask = attention_mask == 0  # True = padding (diabaikan)

        v_att, _ = self.v2t_attn(
            query=v_tokens,
            key=t_tokens,
            value=t_tokens,
            key_padding_mask=text_key_padding_mask,
            need_weights=False,
        )
        v_refined = self.norm_v(v_tokens + self.dropout(v_att))

        t_att, _ = self.t2v_attn(
            query=t_tokens,
            key=v_tokens,
            value=v_tokens,
            need_weights=False,
        )
        t_refined = self.norm_t(t_tokens + self.dropout(t_att))

        v_pool = v_refined.mean(dim=1)
        mask_f = attention_mask.unsqueeze(-1).to(t_refined.dtype)
        t_pool = (t_refined * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

        return torch.cat([v_pool, t_pool], dim=-1)


class MultimodalHoaxModel(nn.Module):
    """
    Model Multimodal (S4, S5, S6) yang menggabungkan Swin Transformer dengan
    IndoBERT atau BiLSTM melalui fusi Concatenation atau Cross-Modal Attention.
    """

    def __init__(
        self,
        visual_encoder: SwinVisualEncoder,
        text_encoder: nn.Module,
        fusion_type: Literal["concatenation", "cross_attention"] = "concatenation",
        proj_dim: int = 256,
        visual_dropout: float = 0.2,
        text_dropout: float = 0.2,
        cross_attn_heads: int = 4,
        head_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.visual_encoder = visual_encoder
        self.text_encoder = text_encoder
        self.fusion_type = fusion_type

        self.visual_proj = ProjectionBlock(visual_encoder.out_dim, proj_dim, dropout=visual_dropout)
        self.text_proj = ProjectionBlock(text_encoder.out_dim, proj_dim, dropout=text_dropout)

        if fusion_type == "cross_attention":
            self.cross_attn = BidirectionalCrossModalAttention(
                embed_dim=proj_dim,
                num_heads=cross_attn_heads,
                dropout=max(visual_dropout, text_dropout),
            )
        elif fusion_type == "concatenation":
            self.cross_attn = None
        else:
            raise ValueError(f"fusion_type tidak dikenal: {fusion_type}")

        self.classifier = ClassificationHead(
            in_dim=proj_dim * 2,
            hidden_dim=proj_dim,
            dropout=head_dropout,
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        v_pool, v_tokens = self.visual_encoder(pixel_values)
        t_pool, t_tokens = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)

        if self.fusion_type == "concatenation":
            v_z = self.visual_proj(v_pool)
            t_z = self.text_proj(t_pool)
            fused = torch.cat([v_z, t_z], dim=-1)
        else:
            v_seq = self.visual_proj(v_tokens)
            t_seq = self.text_proj(t_tokens)
            fused = self.cross_attn(v_seq, t_seq, attention_mask)

        return self.classifier(fused)


def build_model(
    mode: Literal["unimodal_indobert", "unimodal_bilstm", "unimodal_swin", "multimodal_indobert", "multimodal_bilstm"],
    hparams: dict,
    fusion_type: Literal["none", "concatenation", "cross_attention"] = "none",
    embedding_matrix: Optional[torch.Tensor] = None,
    vocab_size: Optional[int] = None,
    pretrained_visual: bool = True,
) -> nn.Module:
    """Factory terpadu untuk membangun seluruh varian model S1 sampai S6."""
    proj_dim = int(hparams.get("proj_dim", 256))
    visual_dropout = float(hparams.get("visual_dropout", 0.2))
    text_dropout = float(hparams.get("text_dropout", 0.2))
    head_dropout = float(hparams.get("head_dropout", 0.3))

    if mode == "unimodal_indobert":
        text_enc = IndoBERTEncoder(INDOBERT_MODEL_NAME)
        return UnimodalTextModel(
            text_encoder=text_enc,
            proj_dim=proj_dim,
            text_dropout=text_dropout,
            head_dropout=head_dropout,
        )

    if mode == "unimodal_bilstm":
        text_enc = BiLSTMEncoder(
            embedding_matrix=embedding_matrix,
            vocab_size=vocab_size,
            hidden_dim=int(hparams.get("bilstm_hidden_dim", 128)),
            num_layers=int(hparams.get("bilstm_num_layers", 2)),
            dropout=float(hparams.get("bilstm_dropout", 0.3)),
        )
        return UnimodalTextModel(
            text_encoder=text_enc,
            proj_dim=proj_dim,
            text_dropout=float(hparams.get("bilstm_dropout", 0.3)),
            head_dropout=head_dropout,
        )

    if mode == "unimodal_swin":
        vis_enc = SwinVisualEncoder(
            model_name=SWIN_MODEL_NAME,
            pretrained=pretrained_visual,
            freeze_stages=int(hparams.get("swin_freeze_stages", 2)),
        )
        return UnimodalVisualModel(
            visual_encoder=vis_enc,
            proj_dim=proj_dim,
            visual_dropout=visual_dropout,
            head_dropout=head_dropout,
        )

    if mode in ("multimodal_indobert", "multimodal_bilstm"):
        vis_enc = SwinVisualEncoder(
            model_name=SWIN_MODEL_NAME,
            pretrained=pretrained_visual,
            freeze_stages=int(hparams.get("swin_freeze_stages", 2)),
        )
        if mode == "multimodal_indobert":
            text_enc = IndoBERTEncoder(INDOBERT_MODEL_NAME)
            t_drop = text_dropout
        else:
            text_enc = BiLSTMEncoder(
                embedding_matrix=embedding_matrix,
                vocab_size=vocab_size,
                hidden_dim=int(hparams.get("bilstm_hidden_dim", 128)),
                num_layers=int(hparams.get("bilstm_num_layers", 2)),
                dropout=float(hparams.get("bilstm_dropout", 0.3)),
            )
            t_drop = float(hparams.get("bilstm_dropout", 0.3))

        return MultimodalHoaxModel(
            visual_encoder=vis_enc,
            text_encoder=text_enc,
            fusion_type=fusion_type,
            proj_dim=proj_dim,
            visual_dropout=visual_dropout,
            text_dropout=t_drop,
            cross_attn_heads=int(hparams.get("cross_attn_heads", 4)),
            head_dropout=head_dropout,
        )

    raise ValueError(f"Mode model tidak dikenal: {mode}")
