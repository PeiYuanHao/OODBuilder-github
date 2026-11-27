"""PyTorch dataset wrapper and `.npz` benchmark bundle loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class ArrayImageDataset(Dataset):
    """In-memory uint8 RGB NumPy array dataset for fast MPS/CUDA training & eval."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, augment: bool = False):
        self.images = images
        self.labels = labels.astype(np.int64)
        sz = int(images.shape[1])
        ops: list[Any] = []
        if augment:
            ops.append(transforms.RandomCrop(sz, padding=3))
            ops.append(transforms.RandomHorizontalFlip())
        ops.append(transforms.ToTensor())
        ops.append(transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
        self.transform = transforms.Compose(ops)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img = Image.fromarray(self.images[idx], mode="RGB")
        return self.transform(img), int(self.labels[idx])


def load_benchmark_bundle(name: str, cfg: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load a pre-built benchmark `.npz` and `.meta.json` pair."""
    proc_dir = Path(cfg["paths"]["data_dir"]) / "processed"
    npz_path = proc_dir / f"{name}.npz"
    meta_path = proc_dir / f"{name}.meta.json"
    if not npz_path.exists():
        raise FileNotFoundError(f"Benchmark bundle not found: {npz_path}. Run `build-data` first.")
    with np.load(npz_path) as data:
        arrays = {k: data[k] for k in data.files}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return arrays, meta
