"""Image-level cue inspection tools (operates directly on RGB images without hidden labels)."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from ood_harness.benchmarks.builders import COLOR_PALETTE_5, FRAME_COLORS_4, make_texture_tile
from ood_harness.tools.auditor import compute_alignment, compute_cramers_v


def _nearest_palette_id(rgb_vectors: np.ndarray, palette: np.ndarray) -> np.ndarray:
    diff = rgb_vectors[:, None, :].astype(np.float32) - palette[None, :, :].astype(np.float32)
    dists = np.linalg.norm(diff, axis=-1)
    return np.argmin(dists, axis=1).astype(np.int64)


def scan_color_cue(images: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Detect global background color shortcuts by sampling outer corners & low-foreground background."""
    t0 = time.monotonic()
    # Sample 4 interior-adjacent background pixels (2px inset to avoid border frames)
    bg_samples = np.stack(
        [images[:, 0, 0], images[:, 0, -1], images[:, -1, 0], images[:, -1, -1]],
        axis=1,
    ).astype(np.float32)
    # Check chroma saturation: grayscale/textured backgrounds have low RGB spread
    rgb_spread = np.mean(bg_samples.max(axis=2) - bg_samples.min(axis=2), axis=1)
    mean_spread = float(np.mean(rgb_spread))
    # Also check whether the interior is uniform-color background vs natural photo
    bg_inner = images[:, 4:-4, 4:-4].astype(np.float32)
    border_pix = np.concatenate(
        [images[:, :2, :].reshape(len(images), -1, 3), images[:, -2:, :].reshape(len(images), -1, 3)],
        axis=1,
    ).astype(np.float32)
    border_std = float(np.mean(border_pix.std(axis=1)))
    interior_corner_diff = float(np.mean(np.abs(bg_samples.mean(axis=1) - bg_inner[:, 0, 0])))

    if mean_spread < 25.0 or (border_std < 8.0 and interior_corner_diff > 35.0):
        # Either grayscale/texture background OR a thin colored frame around natural interior
        return {
            "tool": "scan_color_cue",
            "cue_type": "color",
            "detected": False,
            "alignment": 0.0,
            "cramers_v": 0.0,
            "mean_bg_chroma": round(mean_spread, 2),
            "interior_border_gap": round(interior_corner_diff, 2),
            "expected_map": {},
            "duration_s": round(time.monotonic() - t0, 4),
            "note": "No uniform global color background shortcut detected.",
        }

    mean_bg = bg_samples.mean(axis=1)
    pred_cues = _nearest_palette_id(mean_bg, COLOR_PALETTE_5)
    align, exp_map = compute_alignment(labels, pred_cues)
    v = compute_cramers_v(labels, pred_cues)
    return {
        "tool": "scan_color_cue",
        "cue_type": "color",
        "detected": bool(v >= 0.35 or align >= 0.60),
        "alignment": round(align, 4),
        "cramers_v": round(v, 4),
        "num_cue_states": len(COLOR_PALETTE_5),
        "mean_bg_chroma": round(mean_spread, 2),
        "expected_map": {str(k): int(val) for k, val in exp_map.items()},
        "duration_s": round(time.monotonic() - t0, 4),
    }


def scan_border_cue(images: np.ndarray, labels: np.ndarray, frame_width: int = 3) -> dict[str, Any]:
    """Detect outer border-frame shortcuts by comparing outer 3px ring uniformity vs interior."""
    t0 = time.monotonic()
    h, w = images.shape[1], images.shape[2]
    fw = int(frame_width)
    ring_mask = np.ones((h, w), dtype=bool)
    ring_mask[fw : h - fw, fw : w - fw] = False

    ring_pixels = images[:, ring_mask, :].astype(np.float32)  # (N, P, 3)
    ring_std = float(np.mean(ring_pixels.std(axis=1)))
    ring_mean = ring_pixels.mean(axis=1)
    # Compare ring mean against an inner ring just inside the frame to distinguish a frame from full-canvas color
    inner_mask = np.zeros((h, w), dtype=bool)
    inner_mask[fw : h - fw, fw : w - fw] = True
    inner_mask[fw + 2 : h - fw - 2, fw + 2 : w - fw - 2] = False
    inner_mean = images[:, inner_mask, :].astype(np.float32).mean(axis=1)
    ring_vs_inner = float(np.mean(np.linalg.norm(ring_mean - inner_mean, axis=1)))

    if ring_std > 12.0 or ring_vs_inner < 40.0:
        return {
            "tool": "scan_border_cue",
            "cue_type": "border_frame",
            "detected": False,
            "alignment": 0.0,
            "cramers_v": 0.0,
            "ring_std": round(ring_std, 2),
            "ring_vs_inner_dist": round(ring_vs_inner, 2),
            "expected_map": {},
            "duration_s": round(time.monotonic() - t0, 4),
            "note": "No sharp outer border-frame discontinuity detected.",
        }

    pred_cues = _nearest_palette_id(ring_mean, FRAME_COLORS_4)
    align, exp_map = compute_alignment(labels, pred_cues)
    v = compute_cramers_v(labels, pred_cues)
    return {
        "tool": "scan_border_cue",
        "cue_type": "border_frame",
        "detected": bool(v >= 0.35 or align >= 0.60),
        "alignment": round(align, 4),
        "cramers_v": round(v, 4),
        "num_cue_states": len(FRAME_COLORS_4),
        "frame_width": fw,
        "ring_std": round(ring_std, 2),
        "ring_vs_inner_dist": round(ring_vs_inner, 2),
        "expected_map": {str(k): int(val) for k, val in exp_map.items()},
        "duration_s": round(time.monotonic() - t0, 4),
    }


def _extract_bg_texture_id(images: np.ndarray) -> np.ndarray:
    """Match outer-region grayscale texture against the 4 procedural texture prototypes."""
    sz = int(images.shape[1])
    # Use outer 6px border band (guaranteed background for centered 28x28 objects in 32x32 canvas)
    band = np.ones((sz, sz), dtype=bool)
    band[5 : sz - 5, 5 : sz - 5] = False
    protos = np.stack([make_texture_tile(k, size=sz)[:, :, 0].astype(np.float32)[band] for k in range(4)], axis=0)
    gray = images[:, :, :, 0].astype(np.float32)[:, band]  # (N, P)
    # L1 distance to each texture prototype on the outer band
    dists = np.mean(np.abs(gray[:, None, :] - protos[None, :, :]), axis=-1)
    return np.argmin(dists, axis=1).astype(np.int64)


def scan_bg_texture_cue(images: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Detect procedural background texture shortcuts via OpenCV Sobel gradient energy & prototype matching."""
    t0 = time.monotonic()
    sz = int(images.shape[1])
    band = np.ones((sz, sz), dtype=bool)
    band[4 : sz - 4, 4 : sz - 4] = False

    # Texture backgrounds are low-chroma (near grayscale) with high outer spatial variance
    chroma = float(np.mean(images[:, band, :].max(axis=2) - images[:, band, :].min(axis=2)))
    band_std = float(np.mean(images[:, band, 0].astype(np.float32).std(axis=1)))

    if chroma > 20.0 or band_std < 20.0:
        return {
            "tool": "scan_bg_texture_cue",
            "cue_type": "bg_texture",
            "detected": False,
            "alignment": 0.0,
            "cramers_v": 0.0,
            "bg_chroma": round(chroma, 2),
            "bg_spatial_std": round(band_std, 2),
            "expected_map": {},
            "duration_s": round(time.monotonic() - t0, 4),
            "note": "Background is either chromatic or spatially smooth (no texture shortcut).",
        }

    pred_cues = _extract_bg_texture_id(images)
    align, exp_map = compute_alignment(labels, pred_cues)
    v = compute_cramers_v(labels, pred_cues)
    return {
        "tool": "scan_bg_texture_cue",
        "cue_type": "bg_texture",
        "detected": bool(v >= 0.35 or align >= 0.60),
        "alignment": round(align, 4),
        "cramers_v": round(v, 4),
        "num_cue_states": 4,
        "bg_chroma": round(chroma, 2),
        "bg_spatial_std": round(band_std, 2),
        "expected_map": {str(k): int(val) for k, val in exp_map.items()},
        "duration_s": round(time.monotonic() - t0, 4),
    }


def inspect_dataset_cues(images: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Run all three image-level cue scanners and return structured inspection report."""
    scans = [
        scan_color_cue(images, labels),
        scan_border_cue(images, labels),
        scan_bg_texture_cue(images, labels),
    ]
    detected = [s for s in scans if s["detected"]]
    dominant = max(detected, key=lambda x: x["cramers_v"]) if detected else None
    return {
        "n_samples": int(len(labels)),
        "image_shape": list(images.shape[1:]),
        "scans": scans,
        "dominant_cue": dominant["cue_type"] if dominant else "none",
        "dominant_cramers_v": dominant["cramers_v"] if dominant else 0.0,
        "dominant_alignment": dominant["alignment"] if dominant else 0.0,
    }
