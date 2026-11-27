"""JSON-schema tool registry and stateful session executor for OOD-Harness."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ood_harness.tools.auditor import audit_ood_split
from ood_harness.tools.inspectors import scan_bg_texture_cue, scan_border_cue, scan_color_cue
from ood_harness.tools.ood_builders import build_bg_texture_ood, build_border_ood, build_color_ood
from ood_harness.tools.verifier import verify_models_on_ood


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "scan_color_cue",
            "description": "Inspect training RGB images for a global background color shortcut and return alignment and Cramer's V.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scan_border_cue",
            "description": "Inspect training RGB images for an outer colored border-frame shortcut and return alignment and Cramer's V.",
            "parameters": {
                "type": "object",
                "properties": {
                    "frame_width": {"type": "integer", "description": "Outer border width in pixels (default 3).", "default": 3}
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scan_bg_texture_cue",
            "description": "Inspect training images for a procedural background texture shortcut and return alignment and Cramer's V.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "build_color_ood",
            "description": "Construct a label-preserving color-cue OOD test split (ablated, random, or conflict) using foreground-preserving background recoloring.",
            "parameters": {
                "type": "object",
                "properties": {
                    "regime": {"type": "string", "enum": ["ablated", "random", "conflict"]},
                    "preserve_foreground": {"type": "boolean", "default": True},
                },
                "required": ["regime"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "build_border_ood",
            "description": "Construct a label-preserving border-frame OOD test split using OpenCV Telea inpainting (ablated) or frame recoloring (random/conflict).",
            "parameters": {
                "type": "object",
                "properties": {
                    "regime": {"type": "string", "enum": ["ablated", "random", "conflict"]},
                    "frame_width": {"type": "integer", "default": 3},
                    "ablate_method": {"type": "string", "enum": ["inpaint", "gray"], "default": "inpaint"},
                },
                "required": ["regime"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "build_bg_texture_ood",
            "description": "Construct a label-preserving background-texture OOD test split (ablated, random, or conflict) preserving foreground pixels.",
            "parameters": {
                "type": "object",
                "properties": {
                    "regime": {"type": "string", "enum": ["ablated", "random", "conflict"]},
                },
                "required": ["regime"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_models_on_ood",
            "description": "Evaluate paired 5-seed Shortcut-Exposed and Normal Clean-Trained models on ID vs. the constructed OOD split for a given regime.",
            "parameters": {
                "type": "object",
                "properties": {
                    "regime": {"type": "string", "enum": ["ablated", "random", "conflict"]},
                },
                "required": ["regime"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish_session",
            "description": "Conclude the audit session with the detected cue type, final status, and concise diagnosis.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["verified", "no_shortcut_detected", "failed"]},
                    "detected_cue": {"type": "string", "enum": ["color", "border_frame", "bg_texture", "none"]},
                    "summary": {"type": "string"},
                },
                "required": ["status", "detected_cue", "summary"],
            },
        },
    },
]


class ToolSession:
    """Stateful execution environment bound to one benchmark dataset and its checkpoints."""

    def __init__(
        self,
        benchmark_name: str,
        arrays: dict[str, np.ndarray],
        meta: dict[str, Any],
        cfg: dict[str, Any],
        enable_audit_gate: bool = True,
        trial_seed: int = 123,
        arch: str = "small_cnn",
    ):
        self.benchmark_name = benchmark_name
        self.arrays = arrays
        self.meta = meta
        self.cfg = cfg
        self.enable_audit_gate = enable_audit_gate
        self.trial_seed = trial_seed
        self.arch = arch

        self.expected_maps: dict[str, dict[int, int]] = {}
        self.built_ood: dict[str, dict[str, Any]] = {}
        self.audit_records: list[dict[str, Any]] = []
        self.verifications: dict[str, dict[str, Any]] = {}
        self.finished: dict[str, Any] | None = None

    def dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute a registered tool by name and return JSON-serializable output."""
        t0 = time.monotonic()
        try:
            if name == "scan_color_cue":
                res = scan_color_cue(self.arrays["train_shortcut_images"], self.arrays["train_shortcut_labels"])
                if res["expected_map"]:
                    self.expected_maps["color"] = {int(k): int(v) for k, v in res["expected_map"].items()}
                return res

            if name == "scan_border_cue":
                fw = int(arguments.get("frame_width", 3))
                res = scan_border_cue(self.arrays["train_shortcut_images"], self.arrays["train_shortcut_labels"], frame_width=fw)
                if res["expected_map"]:
                    self.expected_maps["border_frame"] = {int(k): int(v) for k, v in res["expected_map"].items()}
                return res

            if name == "scan_bg_texture_cue":
                res = scan_bg_texture_cue(self.arrays["train_shortcut_images"], self.arrays["train_shortcut_labels"])
                if res["expected_map"]:
                    self.expected_maps["bg_texture"] = {int(k): int(v) for k, v in res["expected_map"].items()}
                return res

            if name in ("build_color_ood", "build_border_ood", "build_bg_texture_ood"):
                return self._run_ood_builder(name, arguments)

            if name == "verify_models_on_ood":
                regime = str(arguments["regime"])
                if self.meta.get("is_clean_control", False):
                    return {"error": "Cannot verify shortcut models on clean_control negative-control dataset."}
                if regime not in self.built_ood:
                    return {"error": f"No constructed OOD split found for regime '{regime}'. Call a build_*_ood tool first."}
                entry = self.built_ood[regime]
                if self.enable_audit_gate and not entry["audit"]["passed"]:
                    return {
                        "error": f"Audit Gate blocked verification for regime '{regime}': {entry['audit']['failure_reasons']}. "
                        "Repair the OOD construction parameters and rebuild before verifying."
                    }
                ver = verify_models_on_ood(
                    benchmark_name=self.benchmark_name,
                    test_id_images=self.arrays["test_id_images"],
                    test_id_labels=self.arrays["test_id_labels"],
                    ood_images=entry["images"],
                    ood_labels=self.arrays["test_ood_labels"],
                    num_classes=int(self.meta["num_classes"]),
                    cfg=self.cfg,
                    arch=self.arch,
                )
                self.verifications[regime] = ver
                return {
                    "tool": "verify_models_on_ood",
                    "regime": regime,
                    "shortcut_id_acc_mean": ver["shortcut_id_acc"]["mean"],
                    "shortcut_ood_acc_mean": ver["shortcut_ood_acc"]["mean"],
                    "shortcut_drop_pp": ver["shortcut_drop_pp"],
                    "normal_drop_pp": ver["normal_drop_pp"],
                    "selectivity_pp": ver["selectivity_pp"],
                    "duration_s": round(time.monotonic() - t0, 3),
                }

            if name == "finish_session":
                self.finished = {
                    "status": str(arguments["status"]),
                    "detected_cue": str(arguments["detected_cue"]),
                    "summary": str(arguments["summary"]),
                }
                return {"accepted": True, **self.finished}

            return {"error": f"Unknown tool: {name}"}
        except Exception as exc:
            return {"error": f"Tool '{name}' execution error: {exc}"}

    def _run_ood_builder(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        regime = str(arguments["regime"])
        id_imgs = self.arrays["test_ood_id_images"]
        labels = self.arrays["test_ood_labels"]
        fg_masks = self.arrays["test_ood_masks"]

        if name == "build_color_ood":
            cue_key = "color"
            k = 5
            preserve_fg = bool(arguments.get("preserve_foreground", True))
            ood_imgs, ood_cues, info = build_color_ood(
                id_imgs, labels, regime=regime, preserve_foreground=preserve_fg, seed=self.trial_seed
            )
        elif name == "build_border_ood":
            cue_key = "border_frame"
            k = 4
            fw = int(arguments.get("frame_width", 3))
            ablate_method = str(arguments.get("ablate_method", "inpaint"))
            ood_imgs, ood_cues, info = build_border_ood(
                id_imgs, labels, regime=regime, frame_width=fw, ablate_method=ablate_method, seed=self.trial_seed
            )
        else:
            cue_key = "bg_texture"
            k = 4
            ood_imgs, ood_cues, info = build_bg_texture_ood(
                id_imgs, labels, regime=regime, fg_masks=None, seed=self.trial_seed
            )

        exp_map = self.expected_maps.get(cue_key) or {int(y): int(y % k) for y in np.unique(labels)}
        audit = audit_ood_split(
            orig_images=id_imgs,
            ood_images=ood_imgs,
            fg_masks=fg_masks,
            labels=labels,
            ood_cues=ood_cues,
            expected_map=exp_map,
            regime=regime,
            num_cue_states=k,
            thresholds=self.cfg["audit_thresholds"],
        )
        self.audit_records.append({"tool": name, "arguments": arguments, "audit": audit})
        self.built_ood[regime] = {"images": ood_imgs, "cues": ood_cues, "info": info, "audit": audit}

        if self.enable_audit_gate:
            return {**info, "audit_gate_enabled": True, "audit": audit}
        return {**info, "audit_gate_enabled": False, "note": "Audit gate disabled; split stored without verification."}
