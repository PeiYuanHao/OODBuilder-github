"""Multi-seed trainer for paired Shortcut-Exposed and Normal Clean-Trained classifiers."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from ood_harness.benchmarks.dataset import ArrayImageDataset, load_benchmark_bundle
from ood_harness.models.architectures import build_classifier


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        preds = model(x).argmax(dim=1)
        correct += int((preds == y).sum().item())
        total += int(y.size(0))
    return (correct / total) * 100.0 if total > 0 else 0.0


@torch.no_grad()
def evaluate_array(
    model: nn.Module,
    images: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> float:
    ds = ArrayImageDataset(images, labels, augment=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    return evaluate_loader(model, loader, device)


def load_checkpoint(
    ckpt_path: Path,
    num_classes: int,
    device: torch.device,
    arch: str = "small_cnn",
) -> nn.Module:
    model = build_classifier(arch, num_classes).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def train_single_model(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    val_images: np.ndarray,
    val_labels: np.ndarray,
    num_classes: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    device: torch.device,
    arch: str = "small_cnn",
    augment: bool = False,
) -> tuple[dict[str, torch.Tensor], float, float]:
    t0 = time.monotonic()
    set_seed(seed)
    tr_loader = DataLoader(ArrayImageDataset(train_images, train_labels, augment=augment), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(ArrayImageDataset(val_images, val_labels, augment=False), batch_size=256, shuffle=False)

    model = build_classifier(arch, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = -1.0
    best_state: dict[str, torch.Tensor] = {}
    for _ in range(epochs):
        model.train()
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        val_acc = evaluate_loader(model, va_loader, device)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return best_state, best_val, time.monotonic() - t0


def train_benchmark_models(
    benchmark_name: str,
    cfg: dict[str, Any],
    arch: str = "small_cnn",
    force: bool = False,
) -> dict[str, Any]:
    """Train paired 5-seed Shortcut-Exposed and Normal Clean-Trained models for one benchmark."""
    bcfg = cfg["benchmarks"][benchmark_name]
    if bcfg.get("cue_type") == "none":
        raise ValueError("clean_control is a negative-control dataset; train models on shortcut benchmarks.")

    arrays, meta = load_benchmark_bundle(benchmark_name, cfg)
    seeds: list[int] = [int(s) for s in cfg["project"]["model_seeds"]]
    device = get_device()
    ckpt_root = Path(cfg["paths"]["results_dir"]) / "checkpoints" / benchmark_name / arch
    num_classes = int(meta["num_classes"])
    augment = benchmark_name == "frame_cifar100"

    summary: dict[str, Any] = {
        "benchmark": benchmark_name,
        "arch": arch,
        "device": str(device),
        "epochs": int(bcfg["epochs"]),
        "batch_size": int(bcfg["batch_size"]),
        "lr": float(bcfg["lr"]),
        "weight_decay": float(bcfg["weight_decay"]),
        "augment": augment,
        "variants": {},
    }

    for variant in ("shortcut", "normal"):
        v_dir = ckpt_root / variant
        v_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        tr_x = arrays[f"train_{variant}_images"]
        tr_y = arrays[f"train_{variant}_labels"]
        va_x = arrays[f"val_{variant}_images"]
        va_y = arrays[f"val_{variant}_labels"]
        tid_x = arrays["test_id_images"]
        tid_y = arrays["test_id_labels"]

        for seed in seeds:
            ckpt_path = v_dir / f"seed{seed}.pt"
            if ckpt_path.exists() and not force:
                model = load_checkpoint(ckpt_path, num_classes, device, arch=arch)
                val_acc = evaluate_array(model, va_x, va_y, device)
                id_acc = evaluate_array(model, tid_x, tid_y, device)
                dt = 0.0
                reused = True
            else:
                state, val_acc, dt = train_single_model(
                    tr_x, tr_y, va_x, va_y,
                    num_classes=num_classes,
                    epochs=int(bcfg["epochs"]),
                    batch_size=int(bcfg["batch_size"]),
                    lr=float(bcfg["lr"]),
                    weight_decay=float(bcfg["weight_decay"]),
                    seed=seed,
                    device=device,
                    arch=arch,
                    augment=augment,
                )
                torch.save(state, ckpt_path)
                model = load_checkpoint(ckpt_path, num_classes, device, arch=arch)
                id_acc = evaluate_array(model, tid_x, tid_y, device)
                reused = False

            rows.append({
                "seed": seed,
                "val_acc_pct": round(val_acc, 4),
                "test_id_acc_pct": round(id_acc, 4),
                "runtime_s": round(dt, 2),
                "reused": reused,
                "checkpoint": str(ckpt_path),
            })
            print(
                f"[{benchmark_name} | {arch} | {variant:8s} | seed={seed}] "
                f"Val={val_acc:.2f}% | TestID={id_acc:.2f}% ({'cached' if reused else f'{dt:.1f}s'})",
                flush=True,
            )

        summary["variants"][variant] = {
            "mean_val_acc_pct": float(np.mean([r["val_acc_pct"] for r in rows])),
            "mean_test_id_acc_pct": float(np.mean([r["test_id_acc_pct"] for r in rows])),
            "seeds": rows,
        }

    out_json = ckpt_root / "training_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
