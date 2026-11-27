"""Model contrast verifier comparing Shortcut-Exposed vs. Normal Clean-Trained models."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from ood_harness.models.trainer import evaluate_array, get_device, load_checkpoint


def exact_signflip_p(diffs: np.ndarray) -> float:
    """Exact two-sided paired sign-flip permutation p-value (2^n exact sign assignments)."""
    diffs = np.asarray(diffs, dtype=np.float64)
    n = len(diffs)
    if n == 0:
        return 1.0
    obs = abs(float(np.mean(diffs)))
    extreme = 0
    total = 1 << n
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        if abs(float(np.mean(diffs * np.asarray(signs)))) >= obs - 1e-12:
            extreme += 1
    return float(extreme / total)


def summarize_vec(vals: list[float] | np.ndarray) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    half = t_crit * sd / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(mean, 4),
        "sd": round(sd, 4),
        "ci95_low": round(mean - half, 4),
        "ci95_high": round(mean + half, 4),
    }


def verify_models_on_ood(
    benchmark_name: str,
    test_id_images: np.ndarray,
    test_id_labels: np.ndarray,
    ood_images: np.ndarray,
    ood_labels: np.ndarray,
    num_classes: int,
    cfg: dict[str, Any],
    arch: str = "small_cnn",
) -> dict[str, Any]:
    """Evaluate all paired Shortcut-Exposed and Normal Control checkpoints on ID vs. OOD.

    Computes:
      - Shortcut model ID/OOD accuracy and drop (`Delta_short`)
      - Normal clean-trained model ID/OOD accuracy and false drop (`Delta_norm`)
      - Diagnostic Selectivity (`Selectivity = Delta_short - Delta_norm`)
    """
    device = get_device()
    seeds = [int(s) for s in cfg["project"]["model_seeds"]]
    ckpt_root = Path(cfg["paths"]["results_dir"]) / "checkpoints" / benchmark_name / arch

    per_seed = []
    for seed in seeds:
        sc_ckpt = ckpt_root / "shortcut" / f"seed{seed}.pt"
        nm_ckpt = ckpt_root / "normal" / f"seed{seed}.pt"
        if not sc_ckpt.exists() or not nm_ckpt.exists():
            raise FileNotFoundError(
                f"Missing trained checkpoints for {benchmark_name} seed={seed}. Run `train-models` first."
            )
        sc_model = load_checkpoint(sc_ckpt, num_classes, device, arch=arch)
        nm_model = load_checkpoint(nm_ckpt, num_classes, device, arch=arch)

        sc_id = evaluate_array(sc_model, test_id_images, test_id_labels, device)
        sc_ood = evaluate_array(sc_model, ood_images, ood_labels, device)
        nm_id = evaluate_array(nm_model, test_id_images, test_id_labels, device)
        nm_ood = evaluate_array(nm_model, ood_images, ood_labels, device)

        sc_drop = sc_id - sc_ood
        nm_drop = nm_id - nm_ood
        sel = sc_drop - nm_drop
        per_seed.append({
            "seed": seed,
            "shortcut_id_acc": round(sc_id, 4),
            "shortcut_ood_acc": round(sc_ood, 4),
            "shortcut_drop_pp": round(sc_drop, 4),
            "normal_id_acc": round(nm_id, 4),
            "normal_ood_acc": round(nm_ood, 4),
            "normal_drop_pp": round(nm_drop, 4),
            "selectivity_pp": round(sel, 4),
        })

    sc_drops = np.asarray([r["shortcut_drop_pp"] for r in per_seed])
    nm_drops = np.asarray([r["normal_drop_pp"] for r in per_seed])
    sels = np.asarray([r["selectivity_pp"] for r in per_seed])

    return {
        "benchmark": benchmark_name,
        "arch": arch,
        "n_seeds": len(seeds),
        "shortcut_id_acc": summarize_vec([r["shortcut_id_acc"] for r in per_seed]),
        "shortcut_ood_acc": summarize_vec([r["shortcut_ood_acc"] for r in per_seed]),
        "shortcut_drop_pp": {**summarize_vec(sc_drops), "p_signflip": round(exact_signflip_p(sc_drops), 5)},
        "normal_id_acc": summarize_vec([r["normal_id_acc"] for r in per_seed]),
        "normal_ood_acc": summarize_vec([r["normal_ood_acc"] for r in per_seed]),
        "normal_drop_pp": {**summarize_vec(nm_drops), "p_signflip": round(exact_signflip_p(nm_drops), 5)},
        "selectivity_pp": {**summarize_vec(sels), "p_signflip": round(exact_signflip_p(sels), 5)},
        "per_seed": per_seed,
    }
