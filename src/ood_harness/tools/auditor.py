"""Closed-loop OOD split quality auditor (statistical breaking + foreground preservation)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def compute_cramers_v(labels: np.ndarray, cues: np.ndarray) -> float:
    """Compute Cramer's V between discrete class labels and discrete cue states."""
    labels = np.asarray(labels, dtype=np.int64)
    cues = np.asarray(cues, dtype=np.int64)
    if len(labels) == 0:
        return 0.0
    uniq_y, y_inv = np.unique(labels, return_inverse=True)
    uniq_s, s_inv = np.unique(cues, return_inverse=True)
    r, c = len(uniq_y), len(uniq_s)
    if r < 2 or c < 2:
        return 0.0
    table = np.zeros((r, c), dtype=np.float64)
    np.add.at(table, (y_inv, s_inv), 1.0)
    n = table.sum()
    expected = table.sum(axis=1, keepdims=True) @ table.sum(axis=0, keepdims=True) / n
    mask = expected > 0
    chi2 = float((((table - expected) ** 2) / np.where(mask, expected, 1.0))[mask].sum())
    denom = n * min(r - 1, c - 1)
    return float(math.sqrt(max(0.0, chi2 / denom))) if denom > 0 else 0.0


def compute_alignment(labels: np.ndarray, cues: np.ndarray, expected_map: dict[int, int] | None = None) -> tuple[float, dict[int, int]]:
    """Compute modal or expected-mapping cue-label alignment rate in `[0, 1]`."""
    labels = np.asarray(labels, dtype=np.int64)
    cues = np.asarray(cues, dtype=np.int64)
    if expected_map is None:
        expected_map = {}
        for y in np.unique(labels):
            vals, counts = np.unique(cues[labels == y], return_counts=True)
            expected_map[int(y)] = int(vals[int(np.argmax(counts))])
    matches = sum(int(s == expected_map.get(int(y), -1)) for y, s in zip(labels, cues))
    return float(matches / max(1, len(labels))), expected_map


def compute_foreground_fidelity(
    orig_images: np.ndarray,
    ood_images: np.ndarray,
    fg_masks: np.ndarray,
) -> dict[str, float]:
    """Measure pixel-level foreground preservation (PSNR in dB, mean L1, exact match ratio)."""
    mask3 = np.broadcast_to(fg_masks[..., None], orig_images.shape)
    orig_fg = orig_images[mask3].astype(np.float64)
    ood_fg = ood_images[mask3].astype(np.float64)
    diff = np.abs(orig_fg - ood_fg)
    mse = float(np.mean(diff ** 2))
    l1 = float(np.mean(diff))
    exact_ratio = float(np.mean(diff <= 1.0))
    psnr = float("inf") if mse < 1e-12 else float(10.0 * math.log10((255.0 ** 2) / mse))
    return {
        "fg_psnr_db": 99.0 if math.isinf(psnr) else round(psnr, 3),
        "fg_lossless": bool(math.isinf(psnr)),
        "fg_mean_l1": round(l1, 4),
        "fg_exact_ratio": round(exact_ratio, 4),
    }


def audit_ood_split(
    orig_images: np.ndarray,
    ood_images: np.ndarray,
    fg_masks: np.ndarray,
    labels: np.ndarray,
    ood_cues: np.ndarray | None,
    expected_map: dict[int, int],
    regime: str,
    num_cue_states: int,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """Closed-loop Audit Gate verifying both shortcut removal and foreground preservation.

    Checks:
      1. Foreground preservation: `fg_psnr_db >= min_foreground_psnr_db` and
         `fg_exact_ratio >= min_foreground_exact_ratio`.
      2. Shortcut-breaking regime validity:
         - `ablated`: cue removed (`ood_cues is None` or single constant state -> V == 0).
         - `random`: `V <= ood_random_v_max`.
         - `conflict`: `alignment <= ood_conflict_align_max` and `|V - 1/(K-1)| <= tol`.
    """
    fidelity = compute_foreground_fidelity(orig_images, ood_images, fg_masks)
    reasons: list[str] = []

    min_psnr = float(thresholds.get("min_foreground_psnr_db", 35.0))
    min_exact = float(thresholds.get("min_foreground_exact_ratio", 0.95))
    fg_ok = (fidelity["fg_psnr_db"] >= min_psnr) and (fidelity["fg_exact_ratio"] >= min_exact)
    if not fg_ok:
        reasons.append(
            f"Foreground corruption detected: PSNR={fidelity['fg_psnr_db']:.2f} dB (< {min_psnr}), "
            f"exact_ratio={fidelity['fg_exact_ratio']:.3f} (< {min_exact})."
        )

    alignment: float | None = None
    cramers_v = 0.0
    theory_v: float | None = 0.0
    stat_ok = True

    if regime == "ablated":
        cramers_v = 0.0 if ood_cues is None else compute_cramers_v(labels, ood_cues)
        theory_v = 0.0
        stat_ok = cramers_v <= float(thresholds.get("ood_random_v_max", 0.10))
        if not stat_ok:
            reasons.append(f"Ablated OOD still exhibits residual cue dependence V={cramers_v:.4f}.")
    elif regime == "random":
        if ood_cues is None:
            stat_ok = False
            reasons.append("Random OOD requires measurable cue assignments.")
        else:
            alignment, _ = compute_alignment(labels, ood_cues, expected_map=expected_map)
            cramers_v = compute_cramers_v(labels, ood_cues)
            theory_v = 0.0
            v_max = float(thresholds.get("ood_random_v_max", 0.10))
            stat_ok = cramers_v <= v_max
            if not stat_ok:
                reasons.append(f"Random OOD residual dependence V={cramers_v:.4f} exceeds {v_max}.")
    elif regime == "conflict":
        if ood_cues is None:
            stat_ok = False
            reasons.append("Conflict OOD requires measurable cue assignments.")
        else:
            alignment, _ = compute_alignment(labels, ood_cues, expected_map=expected_map)
            cramers_v = compute_cramers_v(labels, ood_cues)
            theory_v = 1.0 / max(1, num_cue_states - 1)
            a_max = float(thresholds.get("ood_conflict_align_max", 0.02))
            v_tol = float(thresholds.get("ood_conflict_v_tolerance", 0.06))
            stat_ok = (alignment <= a_max) and (abs(cramers_v - theory_v) <= v_tol)
            if not stat_ok:
                reasons.append(
                    f"Conflict OOD failed audit: alignment={alignment:.4f} (max {a_max}), "
                    f"V={cramers_v:.4f} vs theoretical 1/(K-1)={theory_v:.4f}."
                )
    else:
        stat_ok = False
        reasons.append(f"Unknown OOD regime '{regime}'. Expected one of ablated, random, conflict.")

    passed = fg_ok and stat_ok
    return {
        "passed": passed,
        "regime": regime,
        "alignment": None if alignment is None else round(alignment, 4),
        "cramers_v": round(cramers_v, 4),
        "theoretical_v": None if theory_v is None else round(theory_v, 4),
        "fg_ok": fg_ok,
        "stat_ok": stat_ok,
        **fidelity,
        "failure_reasons": reasons,
    }
