"""Registered visual inspection, OOD construction, auditing, and verification tools."""

from .auditor import audit_ood_split, compute_alignment, compute_cramers_v, compute_foreground_fidelity
from .inspectors import inspect_dataset_cues, scan_bg_texture_cue, scan_border_cue, scan_color_cue
from .ood_builders import (
    build_bg_texture_ood,
    build_border_ood,
    build_color_ood,
    build_naive_perturb_ood,
)
from .verifier import verify_models_on_ood

__all__ = [
    "audit_ood_split",
    "build_bg_texture_ood",
    "build_border_ood",
    "build_color_ood",
    "build_naive_perturb_ood",
    "compute_alignment",
    "compute_cramers_v",
    "compute_foreground_fidelity",
    "inspect_dataset_cues",
    "scan_bg_texture_cue",
    "scan_border_cue",
    "scan_color_cue",
    "verify_models_on_ood",
]
