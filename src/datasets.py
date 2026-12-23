"""
PyTorch Dataset dan transformasi citra untuk seluruh skenario (S1 - S9).
Augmentasi citra hanya diterapkan pada data latih (is_train=True) sesuai Subbab 3.5.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Literal, Optional

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from configs.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from src.w2v_vocab import encode_bilstm_text


def get_image_transforms(is_train: bool) -> transforms.Compose:
    """
    Transformasi visual:
    - Train: Resize 224x224 + RandomAffine (<=10 deg) + ColorJitter moderat
      + RandomHorizontalFlip + Normalize ImageNet.
    - Val/Test: Resize 224x224 + Normalize ImageNet (tanpa augmentasi).
    """
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.RandomAffine(
                    degrees=10,
                    translate=(0.05, 0.05),
                    scale=(0.95, 1.05),
                ),
                transforms.ColorJitter(
                    brightness=0.15,
                    contrast=0.15,
                    saturation=0.15,
                    hue=0.02,
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class HoaxDataset(Dataset):
    """
    Dataset fleksibel untuk:
    - Unimodal teks (use_image=False, text_mode='indobert' atau 'bilstm')
    - Unimodal visual (use_image=True, text_mode='none')
    - Multimodal (use_image=True, text_mode='indobert' atau 'bilstm')
    """

    def __init__(
        self,
        df: pd.DataFrame,
        dataset_root: Optional[Path] = None,
        use_image: bool = True,
        text_mode: Literal["none", "indobert", "bilstm"] = "indobert",
        is_train: bool = False,
        hf_tokenizer: Any = None,
        w2v_word2idx: Optional[Dict[str, int]] = None,
        max_len: int = 128,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.dataset_root = Path(dataset_root) if dataset_root is not None else None
        self.use_image = use_image
        self.text_mode = text_mode
        self.is_train = is_train
        self.hf_tokenizer = hf_tokenizer
        self.w2v_word2idx = w2v_word2idx
        self.max_len = int(max_len)
        self.transform = get_image_transforms(is_train=is_train) if use_image else None

        if self.use_image and self.dataset_root is None:
            raise ValueError("dataset_root wajib diisi jika use_image=True.")
        if self.text_mode == "indobert" and self.hf_tokenizer is None:
            raise ValueError("hf_tokenizer wajib diisi jika text_mode='indobert'.")
        if self.text_mode == "bilstm" and self.w2v_word2idx is None:
            raise ValueError("w2v_word2idx wajib diisi jika text_mode='bilstm'.")

        # Pre-cache array teks & label agar overhead __getitem__ minimal
        self.sample_ids = self.df["sample_id"].astype(str).tolist()
        self.rel_paths = self.df["rel_path"].astype(str).tolist()
        self.labels = self.df["label_id"].astype(int).tolist()

        if self.text_mode == "indobert":
            self.texts = self.df["ocr_text_indobert"].fillna("").astype(str).tolist()
        elif self.text_mode == "bilstm":
            self.texts = self.df["ocr_text_bilstm"].fillna("").astype(str).tolist()
        else:
            self.texts = []

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item: Dict[str, Any] = {
            "sample_id": self.sample_ids[idx],
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }

        if self.use_image:
            img_path = self.dataset_root / self.rel_paths[idx]
            with Image.open(img_path) as img:
                img_rgb = img.convert("RGB")
                item["pixel_values"] = self.transform(img_rgb)

        if self.text_mode == "indobert":
            encoded = self.hf_tokenizer(
                self.texts[idx],
                truncation=True,
                padding="max_length",
                max_length=self.max_len,
                return_tensors="pt",
            )
            item["input_ids"] = encoded["input_ids"].squeeze(0)
            item["attention_mask"] = encoded["attention_mask"].squeeze(0)
        elif self.text_mode == "bilstm":
            ids, mask = encode_bilstm_text(
                self.texts[idx],
                word2idx=self.w2v_word2idx,
                max_len=self.max_len,
            )
            item["input_ids"] = torch.tensor(ids, dtype=torch.long)
            item["attention_mask"] = torch.tensor(mask, dtype=torch.long)

        return item
