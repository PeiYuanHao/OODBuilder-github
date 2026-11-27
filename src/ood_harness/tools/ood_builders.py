"""Registered OpenCV/NumPy label-preserving OOD construction tools and naive baselines."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from ood_harness.benchmarks.builders import (
    COLOR_PALETTE_5,
    FRAME_COLORS_4,
    assign_cue_states,
    make_texture_tile,
)


def _infer_color_fg_mask(img: np.ndarray) -> np.ndarray:
    """Estimate foreground pixels from RGB distance to corner background color (no hidden mask)."""
    corners = np.stack([img[0, 0], img[0, -1], img[-1, 0], img[-1, -1]], axis=0).astype(np.float32)
    bg = np.median(corners, axis=0)
    dist = np.linalg.norm(img.astype(np.float32) - bg[None, None, :], axis=-1)
    return dist > 12.0


def build_color_ood(
    id_images: np.ndarray,
    labels: np.ndarray,
    regime: str,
    preserve_foreground: bool = True,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """OpenCV/NumPy color-cue OOD constructor supporting ablated, random, and conflict regimes."""
    t0 = time.monotonic()
    rng = np.random.default_rng(seed)
    k = len(COLOR_PALETTE_5)
    n = len(labels)

    if regime == "ablated":
        ood_cues: np.ndarray | None = None
    elif regime in ("random", "conflict"):
        ood_cues = assign_cue_states(labels, k, regime, align_prob=0.95, rng=rng)
    else:
        raise ValueError(f"Unsupported color OOD regime: {regime}")

    out = np.empty_like(id_images)
    for i in range(n):
        im = id_images[i]
        target_bg = (
            np.array([128, 128, 128], dtype=np.uint8)
            if ood_cues is None
            else COLOR_PALETTE_5[int(ood_cues[i])]
        )
        if preserve_foreground:
            fg = _infer_color_fg_mask(im)
            canvas = np.empty_like(im)
            canvas[:, :] = target_bg
            canvas[fg] = im[fg]
            out[i] = canvas
        else:
            # Non-label-preserving lossy tint (triggers Audit Gate failure)
            blended = 0.65 * im.astype(np.float32) + 0.35 * target_bg.astype(np.float32)
            out[i] = np.clip(blended, 0, 255).astype(np.uint8)

    info = {
        "tool": "build_color_ood",
        "regime": regime,
        "preserve_foreground": preserve_foreground,
        "n_images": n,
        "duration_s": round(time.monotonic() - t0, 4),
    }
    return out, ood_cues, info


def build_border_ood(
    id_images: np.ndarray,
    labels: np.ndarray,
    regime: str,
    frame_width: int = 3,
    ablate_method: str = "inpaint",
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """OpenCV spatial border-frame OOD constructor (Telea inpainting or frame color swap)."""
    t0 = time.monotonic()
    rng = np.random.default_rng(seed)
    k = len(FRAME_COLORS_4)
    n, h, w, _ = id_images.shape
    fw = int(frame_width)

    if regime == "ablated":
        ood_cues: np.ndarray | None = None
    elif regime in ("random", "conflict"):
        ood_cues = assign_cue_states(labels, k, regime, align_prob=0.95, rng=rng)
    else:
        raise ValueError(f"Unsupported border OOD regime: {regime}")

    border_mask = np.ones((h, w), dtype=np.uint8) * 255
    border_mask[fw : h - fw, fw : w - fw] = 0
    interior = border_mask == 0

    out = np.empty_like(id_images)
    for i in range(n):
        im = id_images[i].copy()
        if ood_cues is None:
            if ablate_method == "inpaint":
                bgr = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
                inpainted = cv2.inpaint(bgr, border_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
                rgb = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)
                # Guarantee interior pixels remain bit-exact
                rgb[interior] = im[interior]
                out[i] = rgb
            else:
                im[~interior] = 128
                out[i] = im
        else:
            im[~interior] = FRAME_COLORS_4[int(ood_cues[i])]
            out[i] = im

    info = {
        "tool": "build_border_ood",
        "regime": regime,
        "frame_width": fw,
        "ablate_method": ablate_method,
        "n_images": n,
        "duration_s": round(time.monotonic() - t0, 4),
    }
    return out, ood_cues, info


def build_bg_texture_ood(
    id_images: np.ndarray,
    labels: np.ndarray,
    regime: str,
    fg_masks: np.ndarray | None = None,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Mask-guided background texture OOD constructor (neutral remove, random swap, conflict swap)."""
    t0 = time.monotonic()
    rng = np.random.default_rng(seed)
    k = 4
    n, sz, _, _ = id_images.shape

    if regime == "ablated":
        ood_cues: np.ndarray | None = None
    elif regime in ("random", "conflict"):
        ood_cues = assign_cue_states(labels, k, regime, align_prob=0.95, rng=rng)
    else:
        raise ValueError(f"Unsupported bg_texture OOD regime: {regime}")

    tiles = [make_texture_tile(c, size=sz) for c in range(k)]
    out = np.empty_like(id_images)
    for i in range(n):
        im = id_images[i]
        if fg_masks is not None:
            fg = fg_masks[i].astype(bool)
        else:
            # Unsupervised OpenCV luminance thresholding cleanly separates [142,255] FG from [40,128] BG
            gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
            _, thresh = cv2.threshold(gray, 135, 255, cv2.THRESH_BINARY)
            fg = thresh > 0

        canvas = np.full_like(im, 84) if ood_cues is None else tiles[int(ood_cues[i])].copy()
        canvas[fg] = im[fg]
        out[i] = canvas

    info = {
        "tool": "build_bg_texture_ood",
        "regime": regime,
        "n_images": n,
        "duration_s": round(time.monotonic() - t0, 4),
    }
    return out, ood_cues, info


def build_naive_perturb_ood(
    id_images: np.ndarray,
    method: str = "color_jitter",
    seed: int = 123,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Static non-agent generic perturbation baseline (corrupts both cue and foreground)."""
    t0 = time.monotonic()
    rng = np.random.default_rng(seed)
    n, h, w, _ = id_images.shape
    out = np.empty_like(id_images)

    if method == "color_jitter":
        for i in range(n):
            shift = rng.uniform(-55.0, 55.0, size=(1, 1, 3))
            scale = rng.uniform(0.65, 1.35, size=(1, 1, 3))
            arr = id_images[i].astype(np.float32) * scale + shift
            out[i] = np.clip(arr, 0, 255).astype(np.uint8)
    elif method == "gaussian_noise":
        noise = rng.normal(0.0, 45.0, size=id_images.shape)
        out = np.clip(id_images.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    elif method == "center_cutout":
        cs = max(8, h // 3)
        y0, x0 = (h - cs) // 2, (w - cs) // 2
        out = id_images.copy()
        out[:, y0 : y0 + cs, x0 : x0 + cs, :] = 128
    else:
        raise ValueError(f"Unknown naive perturbation method: {method}")

    return out, {"tool": "build_naive_perturb_ood", "method": method, "duration_s": round(time.monotonic() - t0, 4)}
