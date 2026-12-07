"""Fashion-MNIST loading (no torchvision) and the word -> class vocabulary."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import torch

DATA = Path(__file__).resolve().parent / "data" / "fashion"
HERE = Path(__file__).resolve().parent

CLASSES = ["t-shirt", "trouser", "pullover", "dress", "coat",
           "sandal", "shirt", "sneaker", "bag", "boot"]
ALIASES = {"tshirt": 0, "tee": 0, "top": 0, "trousers": 1, "pants": 1, "jumper": 2,
           "sweater": 2, "jacket": 4, "trainer": 7, "trainers": 7, "shoe": 7,
           "handbag": 8, "ankle-boot": 9, "boots": 9}


def word_to_class(word: str) -> int:
    """The 'text encoder': a single word mapped to one of ten labels. Rejects unknown words."""
    w = word.strip().lower()
    if w in CLASSES:
        return CLASSES.index(w)
    if w in ALIASES:
        return ALIASES[w]
    raise ValueError(f"unknown prompt {word!r}; try one of: {', '.join(CLASSES)}")


def _read(name: str, offset: int) -> np.ndarray:
    with gzip.open(DATA / f"{name}.gz", "rb") as f:
        return np.frombuffer(f.read(), np.uint8, offset=offset)


def load(split: str = "train") -> tuple[torch.Tensor, torch.Tensor]:
    """Images scaled to [-1, 1], shape (N, 1, 28, 28), and integer labels."""
    prefix = "train" if split == "train" else "t10k"
    x = _read(f"{prefix}-images-idx3-ubyte", 16).reshape(-1, 1, 28, 28)
    y = _read(f"{prefix}-labels-idx1-ubyte", 8)
    x = torch.from_numpy(x.copy()).float() / 127.5 - 1.0
    return x, torch.from_numpy(y.copy()).long()


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
