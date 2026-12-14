"""Neural network models for the three modalities and the multimodal fusion head."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from . import config


# --------------------------------------------------------------------- image
class ImageBranch(nn.Module):
    """MobileNetV3-Small based image encoder producing a 1280-D lesion embedding."""

    def __init__(self, pretrained: bool = True, out_dim: int = config.EMB_IMAGE_DIM) -> None:
        super().__init__()
        import torchvision.models as tvm

        weights = tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = tvm.mobilenet_v3_small(weights=weights)
        self.out_dim = out_dim
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(out_dim, config.NUM_CLASSES)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the pooled feature embedding of shape (B, out_dim)."""
        h = self.backbone.features(x)
        h = self.avgpool(h)
        return torch.flatten(h, 1)

    def classify(self, emb: torch.Tensor) -> torch.Tensor:
        return self.head(emb)


# --------------------------------------------------------------------- tabular
class TabularEncoder(nn.Module):
    """Small neural encoder: tabular feature vector -> fixed-dim embedding + classifier."""

    def __init__(self, input_dim: int, emb_dim: int = config.EMB_TAB_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, emb_dim),
        )
        self.emb_dim = emb_dim
        self.head = nn.Linear(emb_dim, config.NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def classify(self, emb: torch.Tensor) -> torch.Tensor:
        return self.head(emb)


# --------------------------------------------------------------------- text
class TextEncoder(nn.Module):
    """Trainable text encoder: dense TF-IDF vector -> fixed-dim embedding + classifier."""

    def __init__(self, vocab_dim: int, emb_dim: int = config.EMB_TXT_DIM) -> None:
        super().__init__()
        self.proj = nn.Linear(vocab_dim, emb_dim)
        self.emb_dim = emb_dim
        self.head = nn.Linear(emb_dim, config.NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)

    def classify(self, emb: torch.Tensor) -> torch.Tensor:
        return self.head(emb)


# --------------------------------------------------------------------- fusion
class FusionModel(nn.Module):
    """Multimodal fusion: concatenation of modality embeddings -> trainable head."""

    def __init__(self, specs: List[Tuple[str, int]], num_classes: int = config.NUM_CLASSES) -> None:
        super().__init__()
        self.specs = list(specs)  # e.g. [("image", 1280), ("tabular", 64)]
        self.modality_names: List[str] = [m for m, _ in self.specs]
        self.input_dim = int(sum(d for _, d in self.specs))
        self.head = nn.Sequential(
            nn.Dropout(config.DROPOUT),
            nn.Linear(self.input_dim, num_classes),
        )

    def forward(self, embs: Dict[str, torch.Tensor]) -> torch.Tensor:
        xs = [embs[m] for m in self.modality_names]
        x = torch.cat(xs, dim=1)
        return self.head(x)


def image_model() -> ImageBranch:
    return ImageBranch(pretrained=True)


def tabular_model(input_dim: int) -> TabularEncoder:
    return TabularEncoder(input_dim=input_dim, emb_dim=config.EMB_TAB_DIM)
