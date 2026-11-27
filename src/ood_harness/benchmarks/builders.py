"""Deterministic, zero-overlap visual shortcut benchmark builders.

Builds four self-contained visual benchmarks stored as compressed `.npz` bundles:
  1. color_fmnist       : Fashion-MNIST (10 classes) with 5-color background shortcut
  2. frame_cifar100     : CIFAR-100 (4 superclasses) with 4-color 3px border-frame shortcut
  3. texture_bg_fmnist  : Fashion-MNIST (4 classes) composited onto 4 procedural textures
  4. clean_control      : Fashion-MNIST (10 classes) with balanced uniform 5-color backgrounds

Each shortcut benchmark produces BOTH:
  - Shortcut-exposed splits (`train_shortcut`, `val_shortcut`, `test_id`) at align_prob=0.95
  - Normal shortcut-free control splits (`train_normal`, `val_normal`) with uniform cues
  - Clean underlying OOD test source (`test_ood_source`, `test_ood_masks`, `test_ood_labels`)
    so the DeepSeek Harness Agent's registered OOD tools dynamically construct and audit
    OOD splits on strictly disjoint test samples.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from torchvision.datasets import CIFAR100, FashionMNIST


BENCHMARK_NAMES = ("color_fmnist", "frame_cifar100", "texture_bg_fmnist", "clean_control")

# 5 perceptually distinct background RGB colors (kept distinct from bright white strokes)
COLOR_PALETTE_5: np.ndarray = np.array(
    [
        [210, 45, 45],    # 0: Crimson Red
        [40, 175, 70],    # 1: Emerald Green
        [45, 95, 215],    # 2: Royal Blue
        [215, 165, 35],   # 3: Amber Gold
        [155, 55, 200],   # 4: Vivid Purple
    ],
    dtype=np.uint8,
)

# 4 perceptually distinct border frame RGB colors for CIFAR-100
FRAME_COLORS_4: np.ndarray = np.array(
    [
        [235, 35, 35],    # 0: Red
        [30, 205, 65],    # 1: Green
        [35, 95, 240],    # 2: Blue
        [240, 210, 25],   # 3: Yellow
    ],
    dtype=np.uint8,
)

TEXTURE_NAMES_4 = ("h_stripes", "checker", "dots", "diag_hatch")

CIFAR100_SUPERCLASSES: dict[str, list[str]] = {
    "flowers": ["orchid", "poppy", "rose", "sunflower", "tulip"],
    "fish": ["aquarium_fish", "flatfish", "ray", "shark", "trout"],
    "trees": ["maple_tree", "oak_tree", "palm_tree", "pine_tree", "willow_tree"],
    "vehicles": ["bicycle", "bus", "motorcycle", "pickup_truck", "train"],
}

# Fast GCS mirror for CIFAR-100 if torchvision's Toronto mirror is slow
CIFAR100_GCS_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-100-python.tar.gz"


def _ensure_cifar100_archive(raw_dir: Path) -> None:
    archive = raw_dir / "cifar-100-python.tar.gz"
    extracted = raw_dir / "cifar-100-python"
    if archive.exists() or extracted.exists():
        return
    raw_dir.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(CIFAR100_GCS_URL, str(archive))
    except Exception:
        if archive.exists():
            archive.unlink()


def assign_cue_states(
    labels: np.ndarray,
    num_cues: int,
    mode: str,
    align_prob: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Assign categorical shortcut cue states in `{0, ..., num_cues - 1}`."""
    expected = labels % num_cues
    n = len(labels)
    if mode == "aligned":
        keep = rng.random(n) < align_prob
        offset = rng.integers(1, num_cues, size=n)
        alt = (expected + offset) % num_cues
        return np.where(keep, expected, alt).astype(np.int64)
    if mode == "random":
        return rng.integers(0, num_cues, size=n, dtype=np.int64)
    if mode == "conflict":
        offset = rng.integers(1, num_cues, size=n)
        return ((expected + offset) % num_cues).astype(np.int64)
    raise ValueError(f"Unsupported cue mode: {mode}")


def render_color_fmnist_image(gray: np.ndarray, cue_id: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Composite a Fashion-MNIST grayscale object onto a solid color or neutral background.

    Foreground mask (`gray > 28`) preserves exact grayscale object pixels untouched,
    guaranteeing lossless foreground fidelity across color-cue interventions.
    Returns `(rgb_uint8, fg_mask_bool)`.
    """
    fg_mask = gray > 28
    if cue_id is None:
        bg_color = np.array([128, 128, 128], dtype=np.uint8)
    else:
        bg_color = COLOR_PALETTE_5[int(cue_id)]
    out = np.empty((gray.shape[0], gray.shape[1], 3), dtype=np.uint8)
    out[:, :] = bg_color
    out[fg_mask] = np.stack([gray[fg_mask]] * 3, axis=-1)
    return out, fg_mask


def render_frame_image(rgb: np.ndarray, cue_id: int | None, frame_width: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Add a colored outer frame of width `frame_width` around an RGB image.

    Returns `(rgb_uint8, interior_fg_mask_bool)` where the interior region is untouched.
    """
    h, w, _ = rgb.shape
    fw = int(frame_width)
    fg_mask = np.zeros((h, w), dtype=bool)
    fg_mask[fw : h - fw, fw : w - fw] = True
    out = rgb.copy()
    if cue_id is not None:
        color = FRAME_COLORS_4[int(cue_id)]
        out[:fw, :, :] = color
        out[h - fw :, :, :] = color
        out[:, :fw, :] = color
        out[:, w - fw :, :] = color
    return out, fg_mask


def make_texture_tile(cue_id: int, size: int = 32) -> np.ndarray:
    """Create one of 4 deterministic, perceptually distinct grayscale textures in [40, 128]."""
    yy, xx = np.mgrid[0:size, 0:size]
    base = np.full((size, size), 84.0, dtype=np.float32)
    if cue_id == 0:  # Horizontal stripes
        pattern = np.where((yy // 3) % 2 == 0, 122.0, 44.0)
    elif cue_id == 1:  # Checkerboard
        pattern = np.where(((yy // 4) + (xx // 4)) % 2 == 0, 124.0, 42.0)
    elif cue_id == 2:  # Polka dots
        cy = (yy % 6) - 2.5
        cx = (xx % 6) - 2.5
        pattern = np.where((cx * cx + cy * cy) <= 2.6, 128.0, 46.0)
    elif cue_id == 3:  # Diagonal hatching
        pattern = np.where(((xx + yy) // 3) % 2 == 0, 125.0, 45.0)
    else:
        pattern = base
    tile = np.clip(pattern, 0, 128).astype(np.uint8)
    return np.stack([tile, tile, tile], axis=-1)


def render_texture_bg_image(gray28: np.ndarray, cue_id: int | None, size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Composite a 28x28 Fashion-MNIST foreground centered onto a 32x32 procedural texture.

    Background textures span [40, 128] while foreground pixels (`gray > 30`) preserve full
    shading scaled into [142, 255], allowing exact unsupervised OpenCV foreground segmentation.
    """
    canvas_gray = np.zeros((size, size), dtype=np.uint8)
    off = (size - gray28.shape[0]) // 2
    canvas_gray[off : off + gray28.shape[0], off : off + gray28.shape[1]] = gray28
    fg_mask = canvas_gray > 30

    if cue_id is None:
        out = np.full((size, size, 3), 84, dtype=np.uint8)
    else:
        out = make_texture_tile(int(cue_id), size=size)

    fg_vals = (142 + (canvas_gray[fg_mask].astype(np.int32) * 113) // 255).astype(np.uint8)
    out[fg_mask] = np.stack([fg_vals, fg_vals, fg_vals], axis=-1)
    return out, fg_mask


def _stratified_sample_indices(
    labels: np.ndarray,
    num_classes: int,
    total_n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    per_class = total_n // num_classes
    chosen: list[np.ndarray] = []
    for c in range(num_classes):
        idx = np.where(labels == c)[0]
        if len(idx) < per_class:
            raise ValueError(f"Class {c} has {len(idx)} samples, fewer than requested {per_class}")
        chosen.append(rng.choice(idx, size=per_class, replace=False))
    out = np.concatenate(chosen, axis=0)
    rng.shuffle(out)
    return out


def _save_bundle(out_path: Path, arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_path


def build_color_fmnist(cfg: dict[str, Any], is_clean_control: bool = False) -> Path:
    key = "clean_control" if is_clean_control else "color_fmnist"
    bcfg = cfg["benchmarks"][key]
    data_dir = Path(cfg["paths"]["data_dir"])
    raw_dir = data_dir / "raw"
    proc_dir = data_dir / "processed"
    seed = int(cfg["project"]["data_seed"]) + (300 if is_clean_control else 0)
    rng = np.random.default_rng(seed)

    tr_ds = FashionMNIST(root=str(raw_dir), train=True, download=True)
    te_ds = FashionMNIST(root=str(raw_dir), train=False, download=True)

    tr_imgs_raw = tr_ds.data.numpy()
    tr_lbls_raw = tr_ds.targets.numpy()
    te_imgs_raw = te_ds.data.numpy()
    te_lbls_raw = te_ds.targets.numpy()

    n_tr, n_va = int(bcfg["n_train"]), int(bcfg["n_val"])
    n_tid, n_tood = int(bcfg["n_test_id"]), int(bcfg["n_test_ood"])
    k = int(bcfg["num_cue_states"])
    align_p = float(bcfg["align_prob"])

    tr_va_idx = _stratified_sample_indices(tr_lbls_raw, 10, n_tr + n_va, rng)
    tr_idx, va_idx = tr_va_idx[:n_tr], tr_va_idx[n_tr:]
    te_all_idx = _stratified_sample_indices(te_lbls_raw, 10, n_tid + n_tood, rng)
    tid_idx, tood_idx = te_all_idx[:n_tid], te_all_idx[n_tid:]

    mode_main = "random" if is_clean_control else "aligned"
    tr_cues_sc = assign_cue_states(tr_lbls_raw[tr_idx], k, mode_main, align_p, rng)
    va_cues_sc = assign_cue_states(tr_lbls_raw[va_idx], k, mode_main, align_p, rng)
    tid_cues = assign_cue_states(te_lbls_raw[tid_idx], k, mode_main, align_p, rng)
    tr_cues_norm = assign_cue_states(tr_lbls_raw[tr_idx], k, "random", align_p, rng)
    va_cues_norm = assign_cue_states(tr_lbls_raw[va_idx], k, "random", align_p, rng)
    tood_id_cues = assign_cue_states(te_lbls_raw[tood_idx], k, mode_main, align_p, rng)

    def render_batch(grays: np.ndarray, cues: np.ndarray):
        imgs, masks = [], []
        for g, c in zip(grays, cues):
            im, m = render_color_fmnist_image(g, int(c))
            imgs.append(im)
            masks.append(m)
        return np.stack(imgs, axis=0), np.stack(masks, axis=0)

    x_tr_sc, _ = render_batch(tr_imgs_raw[tr_idx], tr_cues_sc)
    x_va_sc, _ = render_batch(tr_imgs_raw[va_idx], va_cues_sc)
    x_tr_norm, _ = render_batch(tr_imgs_raw[tr_idx], tr_cues_norm)
    x_va_norm, _ = render_batch(tr_imgs_raw[va_idx], va_cues_norm)
    x_tid, m_tid = render_batch(te_imgs_raw[tid_idx], tid_cues)
    x_tood_id, m_tood = render_batch(te_imgs_raw[tood_idx], tood_id_cues)

    arrays = {
        "train_shortcut_images": x_tr_sc,
        "train_shortcut_labels": tr_lbls_raw[tr_idx].astype(np.int64),
        "train_shortcut_cues": tr_cues_sc,
        "val_shortcut_images": x_va_sc,
        "val_shortcut_labels": tr_lbls_raw[va_idx].astype(np.int64),
        "val_shortcut_cues": va_cues_sc,
        "train_normal_images": x_tr_norm,
        "train_normal_labels": tr_lbls_raw[tr_idx].astype(np.int64),
        "train_normal_cues": tr_cues_norm,
        "val_normal_images": x_va_norm,
        "val_normal_labels": tr_lbls_raw[va_idx].astype(np.int64),
        "val_normal_cues": va_cues_norm,
        "test_id_images": x_tid,
        "test_id_labels": te_lbls_raw[tid_idx].astype(np.int64),
        "test_id_cues": tid_cues,
        "test_id_masks": m_tid,
        # Strictly disjoint underlying test_ood source (raw gray + ID-styled RGB + exact FG mask)
        "test_ood_source_gray": te_imgs_raw[tood_idx],
        "test_ood_id_images": x_tood_id,
        "test_ood_labels": te_lbls_raw[tood_idx].astype(np.int64),
        "test_ood_id_cues": tood_id_cues,
        "test_ood_masks": m_tood,
    }
    meta = {
        "benchmark": key,
        "display_name": bcfg["display_name"],
        "cue_type": bcfg["cue_type"],
        "num_classes": 10,
        "num_cue_states": k,
        "align_prob": align_p,
        "data_seed": seed,
        "image_size": 28,
        "is_clean_control": is_clean_control,
        "class_names": list(tr_ds.classes),
    }
    return _save_bundle(proc_dir / f"{key}.npz", arrays, meta)


def build_frame_cifar100(cfg: dict[str, Any]) -> Path:
    bcfg = cfg["benchmarks"]["frame_cifar100"]
    data_dir = Path(cfg["paths"]["data_dir"])
    raw_dir = data_dir / "raw"
    proc_dir = data_dir / "processed"
    seed = int(cfg["project"]["data_seed"]) + 100
    rng = np.random.default_rng(seed)

    _ensure_cifar100_archive(raw_dir)
    tr_ds = CIFAR100(root=str(raw_dir), train=True, download=True)
    te_ds = CIFAR100(root=str(raw_dir), train=False, download=True)

    super_names = list(CIFAR100_SUPERCLASSES.keys())
    fine_to_super: dict[int, int] = {}
    for s_idx, s_name in enumerate(super_names):
        for fine_name in CIFAR100_SUPERCLASSES[s_name]:
            fine_to_super[tr_ds.class_to_idx[fine_name]] = s_idx

    def filter_super(ds: CIFAR100):
        imgs, lbls = [], []
        for arr, y in zip(ds.data, ds.targets):
            if int(y) in fine_to_super:
                imgs.append(arr)
                lbls.append(fine_to_super[int(y)])
        return np.stack(imgs, axis=0), np.asarray(lbls, dtype=np.int64)

    tr_raw, tr_lbl_raw = filter_super(tr_ds)
    te_raw, te_lbl_raw = filter_super(te_ds)

    n_tr, n_va = int(bcfg["n_train"]), int(bcfg["n_val"])
    n_tid, n_tood = int(bcfg["n_test_id"]), int(bcfg["n_test_ood"])
    k = int(bcfg["num_cue_states"])
    fw = int(bcfg["frame_width"])
    align_p = float(bcfg["align_prob"])

    tr_va_idx = _stratified_sample_indices(tr_lbl_raw, 4, n_tr + n_va, rng)
    tr_idx, va_idx = tr_va_idx[:n_tr], tr_va_idx[n_tr:]
    te_all_idx = _stratified_sample_indices(te_lbl_raw, 4, n_tid + n_tood, rng)
    tid_idx, tood_idx = te_all_idx[:n_tid], te_all_idx[n_tid:]

    tr_cues_sc = assign_cue_states(tr_lbl_raw[tr_idx], k, "aligned", align_p, rng)
    va_cues_sc = assign_cue_states(tr_lbl_raw[va_idx], k, "aligned", align_p, rng)
    tid_cues = assign_cue_states(te_lbl_raw[tid_idx], k, "aligned", align_p, rng)
    tr_cues_norm = assign_cue_states(tr_lbl_raw[tr_idx], k, "random", align_p, rng)
    va_cues_norm = assign_cue_states(tr_lbl_raw[va_idx], k, "random", align_p, rng)
    tood_id_cues = assign_cue_states(te_lbl_raw[tood_idx], k, "aligned", align_p, rng)

    def render_batch(rgbs: np.ndarray, cues: np.ndarray):
        imgs, masks = [], []
        for im, c in zip(rgbs, cues):
            out, m = render_frame_image(im, int(c), frame_width=fw)
            imgs.append(out)
            masks.append(m)
        return np.stack(imgs, axis=0), np.stack(masks, axis=0)

    x_tr_sc, _ = render_batch(tr_raw[tr_idx], tr_cues_sc)
    x_va_sc, _ = render_batch(tr_raw[va_idx], va_cues_sc)
    x_tr_norm, _ = render_batch(tr_raw[tr_idx], tr_cues_norm)
    x_va_norm, _ = render_batch(tr_raw[va_idx], va_cues_norm)
    x_tid, m_tid = render_batch(te_raw[tid_idx], tid_cues)
    x_tood_id, m_tood = render_batch(te_raw[tood_idx], tood_id_cues)

    arrays = {
        "train_shortcut_images": x_tr_sc,
        "train_shortcut_labels": tr_lbl_raw[tr_idx],
        "train_shortcut_cues": tr_cues_sc,
        "val_shortcut_images": x_va_sc,
        "val_shortcut_labels": tr_lbl_raw[va_idx],
        "val_shortcut_cues": va_cues_sc,
        "train_normal_images": x_tr_norm,
        "train_normal_labels": tr_lbl_raw[tr_idx],
        "train_normal_cues": tr_cues_norm,
        "val_normal_images": x_va_norm,
        "val_normal_labels": tr_lbl_raw[va_idx],
        "val_normal_cues": va_cues_norm,
        "test_id_images": x_tid,
        "test_id_labels": te_lbl_raw[tid_idx],
        "test_id_cues": tid_cues,
        "test_id_masks": m_tid,
        "test_ood_source_rgb": te_raw[tood_idx],
        "test_ood_id_images": x_tood_id,
        "test_ood_labels": te_lbl_raw[tood_idx],
        "test_ood_id_cues": tood_id_cues,
        "test_ood_masks": m_tood,
    }
    meta = {
        "benchmark": "frame_cifar100",
        "display_name": bcfg["display_name"],
        "cue_type": "border_frame",
        "num_classes": 4,
        "num_cue_states": k,
        "frame_width": fw,
        "align_prob": align_p,
        "data_seed": seed,
        "image_size": 32,
        "is_clean_control": False,
        "class_names": super_names,
    }
    return _save_bundle(proc_dir / "frame_cifar100.npz", arrays, meta)


def build_texture_bg_fmnist(cfg: dict[str, Any]) -> Path:
    bcfg = cfg["benchmarks"]["texture_bg_fmnist"]
    data_dir = Path(cfg["paths"]["data_dir"])
    raw_dir = data_dir / "raw"
    proc_dir = data_dir / "processed"
    seed = int(cfg["project"]["data_seed"]) + 200
    rng = np.random.default_rng(seed)

    tr_ds = FashionMNIST(root=str(raw_dir), train=True, download=True)
    te_ds = FashionMNIST(root=str(raw_dir), train=False, download=True)

    sel = [int(c) for c in bcfg["selected_classes"]]
    remap = {orig: new for new, orig in enumerate(sel)}
    class_names = [tr_ds.classes[c] for c in sel]

    def filter_cls(ds: FashionMNIST):
        imgs, lbls = [], []
        for arr, y in zip(ds.data.numpy(), ds.targets.numpy()):
            if int(y) in remap:
                imgs.append(arr)
                lbls.append(remap[int(y)])
        return np.stack(imgs, axis=0), np.asarray(lbls, dtype=np.int64)

    tr_raw, tr_lbl_raw = filter_cls(tr_ds)
    te_raw, te_lbl_raw = filter_cls(te_ds)

    n_tr, n_va = int(bcfg["n_train"]), int(bcfg["n_val"])
    n_tid, n_tood = int(bcfg["n_test_id"]), int(bcfg["n_test_ood"])
    k = int(bcfg["num_cue_states"])
    sz = int(bcfg["image_size"])
    align_p = float(bcfg["align_prob"])

    tr_va_idx = _stratified_sample_indices(tr_lbl_raw, 4, n_tr + n_va, rng)
    tr_idx, va_idx = tr_va_idx[:n_tr], tr_va_idx[n_tr:]
    te_all_idx = _stratified_sample_indices(te_lbl_raw, 4, n_tid + n_tood, rng)
    tid_idx, tood_idx = te_all_idx[:n_tid], te_all_idx[n_tid:]

    tr_cues_sc = assign_cue_states(tr_lbl_raw[tr_idx], k, "aligned", align_p, rng)
    va_cues_sc = assign_cue_states(tr_lbl_raw[va_idx], k, "aligned", align_p, rng)
    tid_cues = assign_cue_states(te_lbl_raw[tid_idx], k, "aligned", align_p, rng)
    tr_cues_norm = assign_cue_states(tr_lbl_raw[tr_idx], k, "random", align_p, rng)
    va_cues_norm = assign_cue_states(tr_lbl_raw[va_idx], k, "random", align_p, rng)
    tood_id_cues = assign_cue_states(te_lbl_raw[tood_idx], k, "aligned", align_p, rng)

    def render_batch(grays: np.ndarray, cues: np.ndarray):
        imgs, masks = [], []
        for g, c in zip(grays, cues):
            out, m = render_texture_bg_image(g, int(c), size=sz)
            imgs.append(out)
            masks.append(m)
        return np.stack(imgs, axis=0), np.stack(masks, axis=0)

    x_tr_sc, _ = render_batch(tr_raw[tr_idx], tr_cues_sc)
    x_va_sc, _ = render_batch(tr_raw[va_idx], va_cues_sc)
    x_tr_norm, _ = render_batch(tr_raw[tr_idx], tr_cues_norm)
    x_va_norm, _ = render_batch(tr_raw[va_idx], va_cues_norm)
    x_tid, m_tid = render_batch(te_raw[tid_idx], tid_cues)
    x_tood_id, m_tood = render_batch(te_raw[tood_idx], tood_id_cues)

    arrays = {
        "train_shortcut_images": x_tr_sc,
        "train_shortcut_labels": tr_lbl_raw[tr_idx],
        "train_shortcut_cues": tr_cues_sc,
        "val_shortcut_images": x_va_sc,
        "val_shortcut_labels": tr_lbl_raw[va_idx],
        "val_shortcut_cues": va_cues_sc,
        "train_normal_images": x_tr_norm,
        "train_normal_labels": tr_lbl_raw[tr_idx],
        "train_normal_cues": tr_cues_norm,
        "val_normal_images": x_va_norm,
        "val_normal_labels": tr_lbl_raw[va_idx],
        "val_normal_cues": va_cues_norm,
        "test_id_images": x_tid,
        "test_id_labels": te_lbl_raw[tid_idx],
        "test_id_cues": tid_cues,
        "test_id_masks": m_tid,
        "test_ood_source_gray": te_raw[tood_idx],
        "test_ood_id_images": x_tood_id,
        "test_ood_labels": te_lbl_raw[tood_idx],
        "test_ood_id_cues": tood_id_cues,
        "test_ood_masks": m_tood,
    }
    meta = {
        "benchmark": "texture_bg_fmnist",
        "display_name": bcfg["display_name"],
        "cue_type": "bg_texture",
        "num_classes": 4,
        "num_cue_states": k,
        "align_prob": align_p,
        "data_seed": seed,
        "image_size": sz,
        "is_clean_control": False,
        "class_names": class_names,
    }
    return _save_bundle(proc_dir / "texture_bg_fmnist.npz", arrays, meta)


def build_benchmark(name: str, cfg: dict[str, Any]) -> Path:
    if name == "color_fmnist":
        return build_color_fmnist(cfg, is_clean_control=False)
    if name == "clean_control":
        return build_color_fmnist(cfg, is_clean_control=True)
    if name == "frame_cifar100":
        return build_frame_cifar100(cfg)
    if name == "texture_bg_fmnist":
        return build_texture_bg_fmnist(cfg)
    raise ValueError(f"Unknown benchmark: {name}")


def build_all_benchmarks(cfg: dict[str, Any]) -> dict[str, Path]:
    return {name: build_benchmark(name, cfg) for name in BENCHMARK_NAMES}
