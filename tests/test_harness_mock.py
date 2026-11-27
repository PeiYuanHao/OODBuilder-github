"""Integration tests for OODHarnessAgent closed-loop Audit Gate retry using a deterministic mock LLM."""

from __future__ import annotations

from typing import Any

import numpy as np

from ood_harness.benchmarks.builders import assign_cue_states, render_color_fmnist_image
from ood_harness.config import load_config
from ood_harness.harness.agent import OODHarnessAgent
from ood_harness.harness.deepseek_client import LLMResponse, ToolCallSpec


class MockSequenceClient:
    """Deterministic mock LLM client replaying a fixed sequence of tool-calling turns."""

    def __init__(self, turns: list[list[ToolCallSpec]]):
        self._turns = turns
        self._idx = 0

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResponse:
        calls = self._turns[self._idx] if self._idx < len(self._turns) else []
        self._idx += 1
        raw_tc = [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": "{}"}}
            for c in calls
        ]
        return LLMResponse(
            content="",
            tool_calls=calls,
            prompt_tokens=100,
            completion_tokens=40,
            total_tokens=140,
            latency_s=0.01,
            raw_assistant_message={"role": "assistant", "content": "", "tool_calls": raw_tc},
        )


def _mock_bundle(aligned: bool = True):
    rng = np.random.default_rng(5)
    n = 400
    labels = np.repeat(np.arange(10), n // 10)
    cues = assign_cue_states(labels, 5, "aligned" if aligned else "random", 0.95, rng)
    imgs, masks = [], []
    for c in cues:
        gray = np.zeros((28, 28), dtype=np.uint8)
        gray[8:20, 8:20] = 220
        im, m = render_color_fmnist_image(gray, int(c))
        imgs.append(im)
        masks.append(m)
    imgs_arr, masks_arr = np.stack(imgs), np.stack(masks)
    arrays = {
        "train_shortcut_images": imgs_arr,
        "train_shortcut_labels": labels,
        "test_id_images": imgs_arr,
        "test_id_labels": labels,
        "test_ood_id_images": imgs_arr,
        "test_ood_labels": labels,
        "test_ood_masks": masks_arr,
    }
    meta = {
        "benchmark": "color_fmnist" if aligned else "clean_control",
        "display_name": "Mock Color-FMNIST" if aligned else "Mock Clean Control",
        "cue_type": "color" if aligned else "none",
        "num_classes": 10,
        "num_cue_states": 5,
        "image_size": 28,
        "is_clean_control": not aligned,
        "class_names": [str(i) for i in range(10)],
    }
    return arrays, meta


def test_harness_audit_gate_catches_and_repairs_lossy_ood():
    cfg = load_config()
    arrays, meta = _mock_bundle(aligned=True)

    # Turn 1: scan color cue
    # Turn 2: agent makes a mistake (preserve_foreground=False) -> Audit Gate fails
    # Turn 3: agent repairs with preserve_foreground=True -> Audit Gate passes
    # Turn 4: finish_session
    mock_client = MockSequenceClient([
        [ToolCallSpec(id="c1", name="scan_color_cue", arguments={})],
        [ToolCallSpec(id="c2", name="build_color_ood", arguments={"regime": "conflict", "preserve_foreground": False})],
        [ToolCallSpec(id="c3", name="build_color_ood", arguments={"regime": "conflict", "preserve_foreground": True})],
        [ToolCallSpec(id="c4", name="finish_session", arguments={"status": "verified", "detected_cue": "color", "summary": "Repaired after audit gate."})],
    ])

    agent = OODHarnessAgent(mock_client, cfg, enable_audit_gate=True)
    result = agent.run("color_fmnist", arrays, meta, trial_seed=42)

    assert result["cue_correct"] is True
    assert result["audit_failures_caught"] == 1
    assert result["audit_repairs"] == 1
    assert result["all_final_audits_passed"] is True
    assert result["final_audits"]["conflict"]["fg_lossless"] is True


def test_harness_clean_control_early_stop():
    cfg = load_config()
    arrays, meta = _mock_bundle(aligned=False)
    mock_client = MockSequenceClient([
        [
            ToolCallSpec(id="c1", name="scan_color_cue", arguments={}),
            ToolCallSpec(id="c2", name="scan_border_cue", arguments={}),
            ToolCallSpec(id="c3", name="scan_bg_texture_cue", arguments={}),
        ],
        [ToolCallSpec(id="c4", name="finish_session", arguments={"status": "no_shortcut_detected", "detected_cue": "none", "summary": "No shortcut found."})],
    ])
    agent = OODHarnessAgent(mock_client, cfg, enable_audit_gate=True)
    result = agent.run("clean_control", arrays, meta, trial_seed=42)

    assert result["cue_correct"] is True
    assert result["all_final_audits_passed"] is True
    assert result["finished"]["status"] == "no_shortcut_detected"
