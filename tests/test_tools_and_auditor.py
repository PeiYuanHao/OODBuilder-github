"""Unit tests for cue inspectors, OpenCV OOD builders, and closed-loop Audit Gate."""

from __future__ import annotations

import numpy as np

from ood_harness.benchmarks.builders import (
    assign_cue_states,
    render_color_fmnist_image,
    render_frame_image,
    render_texture_bg_image,
)
from ood_harness.tools.auditor import audit_ood_split, compute_cramers_v
from ood_harness.tools.inspectors import inspect_dataset_cues
from ood_harness.tools.ood_builders import (
    build_bg_texture_ood,
    build_border_ood,
    build_color_ood,
    build_naive_perturb_ood,
)


DEFAULT_THRESHOLDS = {
    "ood_random_v_max": 0.12,
    "ood_conflict_align_max": 0.02,
    "ood_conflict_v_tolerance": 0.08,
    "min_foreground_psnr_db": 35.0,
    "min_foreground_exact_ratio": 0.95,
}


def _make_synthetic_color_batch(n: int = 200, aligned: bool = True):
    rng = np.random.default_rng(7)
    labels = np.repeat(np.arange(10), n // 10)
    cues = assign_cue_states(labels, 5, "aligned" if aligned else "random", 0.95, rng)
    imgs, masks = [], []
    for c in cues:
        gray = np.zeros((28, 28), dtype=np.uint8)
        gray[8:20, 8:20] = 220
        im, m = render_color_fmnist_image(gray, int(c))
        imgs.append(im)
        masks.append(m)
    return np.stack(imgs), np.stack(masks), labels, cues


def test_color_inspector_and_lossless_ood_audit():
    imgs, masks, labels, _ = _make_synthetic_color_batch(n=200, aligned=True)
    insp = inspect_dataset_cues(imgs, labels)
    assert insp["dominant_cue"] == "color"
    assert insp["dominant_cramers_v"] > 0.80

    exp_map = {y: y % 5 for y in range(10)}
    # Label-preserving conflict OOD should pass audit and match V_conf = 1/(5-1) = 0.25
    ood_imgs, ood_cues, _ = build_color_ood(imgs, labels, regime="conflict", preserve_foreground=True, seed=42)
    audit = audit_ood_split(imgs, ood_imgs, masks, labels, ood_cues, exp_map, "conflict", 5, DEFAULT_THRESHOLDS)
    assert audit["passed"], f"Expected conflict audit pass, got: {audit}"
    assert audit["fg_lossless"] is True
    assert abs(audit["cramers_v"] - 0.25) < 0.08

    # Non-label-preserving lossy tint must be rejected by the Audit Gate
    bad_imgs, bad_cues, _ = build_color_ood(imgs, labels, regime="conflict", preserve_foreground=False, seed=42)
    bad_audit = audit_ood_split(imgs, bad_imgs, masks, labels, bad_cues, exp_map, "conflict", 5, DEFAULT_THRESHOLDS)
    assert bad_audit["passed"] is False
    assert bad_audit["fg_ok"] is False


def test_clean_control_triggers_no_cue():
    imgs, _, labels, _ = _make_synthetic_color_batch(n=200, aligned=False)
    insp = inspect_dataset_cues(imgs, labels)
    assert insp["dominant_cue"] == "none"


def test_border_frame_inspector_and_inpaint_ood():
    rng = np.random.default_rng(11)
    n = 160
    labels = np.repeat(np.arange(4), n // 4)
    cues = assign_cue_states(labels, 4, "aligned", 0.95, rng)
    imgs, masks = [], []
    for c in cues:
        base = rng.integers(30, 180, size=(32, 32, 3), dtype=np.uint8)
        im, m = render_frame_image(base, int(c), frame_width=3)
        imgs.append(im)
        masks.append(m)
    imgs_arr, masks_arr = np.stack(imgs), np.stack(masks)

    insp = inspect_dataset_cues(imgs_arr, labels)
    assert insp["dominant_cue"] == "border_frame"

    ood_abl, ood_cues, _ = build_border_ood(imgs_arr, labels, regime="ablated", frame_width=3, ablate_method="inpaint")
    audit = audit_ood_split(imgs_arr, ood_abl, masks_arr, labels, ood_cues, {i: i for i in range(4)}, "ablated", 4, DEFAULT_THRESHOLDS)
    assert audit["passed"] is True
    assert audit["fg_lossless"] is True


def test_bg_texture_inspector_and_ood():
    rng = np.random.default_rng(19)
    n = 160
    labels = np.repeat(np.arange(4), n // 4)
    cues = assign_cue_states(labels, 4, "aligned", 0.95, rng)
    imgs, masks = [], []
    for c in cues:
        gray = np.zeros((28, 28), dtype=np.uint8)
        gray[8:20, 8:20] = 210
        im, m = render_texture_bg_image(gray, int(c), size=32)
        imgs.append(im)
        masks.append(m)
    imgs_arr, masks_arr = np.stack(imgs), np.stack(masks)

    insp = inspect_dataset_cues(imgs_arr, labels)
    assert insp["dominant_cue"] == "bg_texture"

    ood_conf, ood_cues, _ = build_bg_texture_ood(imgs_arr, labels, regime="conflict", fg_masks=None, seed=42)
    audit = audit_ood_split(imgs_arr, ood_conf, masks_arr, labels, ood_cues, {i: i for i in range(4)}, "conflict", 4, DEFAULT_THRESHOLDS)
    assert audit["passed"] is True
    assert abs(audit["cramers_v"] - (1.0 / 3.0)) < 0.08


def test_naive_perturb_corrupts_foreground():
    imgs, masks, _, _ = _make_synthetic_color_batch(n=60, aligned=True)
    p_imgs, _ = build_naive_perturb_ood(imgs, method="gaussian_noise", seed=1)
    assert p_imgs.shape == imgs.shape
    assert compute_cramers_v(np.array([0, 1, 0, 1]), np.array([0, 1, 0, 1])) == 1.0
    # Foreground pixels should be significantly altered by Gaussian noise
    assert float(np.mean(np.abs(imgs[masks].astype(float) - p_imgs[masks].astype(float)))) > 10.0
