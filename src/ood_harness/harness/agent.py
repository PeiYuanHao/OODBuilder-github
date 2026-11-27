"""DeepSeek Harness Agent orchestrating Cue Inspection -> OOD Construction -> Audit Gate -> Model Contrast."""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

from ood_harness.harness.deepseek_client import LLMClient
from ood_harness.tools.registry import TOOL_SCHEMAS, ToolSession


SYSTEM_PROMPT_FULL = """You are OOD-Harness, a rigorous visual shortcut auditing agent.
Your job is to diagnose whether a visual classification dataset contains a spurious shortcut cue, construct label-preserving OOD test splits using registered tools, ensure every split passes the Audit Gate (foreground preservation + statistical cue breaking), and verify Shortcut-Exposed vs. Normal Clean-Trained models.

Follow this protocol strictly:
1. Call the inspection tools (`scan_color_cue`, `scan_border_cue`, `scan_bg_texture_cue`) to identify whether any shortcut cue is present (significant Cramer's V >= 0.35 or alignment >= 0.60).
2. If NO shortcut cue is detected across all scanners, DO NOT fabricate an OOD split. Immediately call `finish_session(status="no_shortcut_detected", detected_cue="none", summary=...)`.
3. If a shortcut cue IS detected, select the matching registered `build_*_ood` tool and construct the `ablated`, `random`, and `conflict` regimes with foreground preservation enabled.
4. Inspect the Audit Gate result returned after each build. If an audit fails, diagnose the failure reason and retry with corrected tool parameters.
5. Call `verify_models_on_ood` for each constructed regime (`ablated`, `random`, `conflict`) to compare the Shortcut-Exposed model against the Normal Clean-Trained control model.
6. Conclude by calling `finish_session(status="verified", detected_cue=..., summary=...)`.
"""

SYSTEM_PROMPT_NO_AUDIT = """You are an automated visual OOD construction agent with access to registered inspection, OOD-building, and model-verification tools.
Inspect the dataset using the scan tools. If no cue is detected, call `finish_session(status="no_shortcut_detected", detected_cue="none", summary=...)`.
Otherwise, construct the `ablated`, `random`, and `conflict` OOD regimes using the matching `build_*_ood` tool, run `verify_models_on_ood` for each regime, and conclude with `finish_session`.
"""


class OODHarnessAgent:
    """Tool-calling agent harness supporting full closed-loop auditing and no-audit ablation."""

    def __init__(
        self,
        client: LLMClient,
        cfg: dict[str, Any],
        enable_audit_gate: bool = True,
        max_turns: int | None = None,
    ):
        self.client = client
        self.cfg = cfg
        self.enable_audit_gate = enable_audit_gate
        self.max_turns = int(max_turns or cfg["deepseek_harness"]["max_turns"])

    def run(
        self,
        benchmark_name: str,
        arrays: dict[str, np.ndarray],
        meta: dict[str, Any],
        trial_seed: int = 123,
        arch: str = "small_cnn",
    ) -> dict[str, Any]:
        """Execute one end-to-end tool-calling trajectory and return a complete structured trace."""
        t0 = time.monotonic()
        session = ToolSession(
            benchmark_name=benchmark_name,
            arrays=arrays,
            meta=meta,
            cfg=self.cfg,
            enable_audit_gate=self.enable_audit_gate,
            trial_seed=trial_seed,
            arch=arch,
        )
        system_prompt = SYSTEM_PROMPT_FULL if self.enable_audit_gate else SYSTEM_PROMPT_NO_AUDIT
        user_prompt = (
            f"Audit visual dataset `{meta['display_name']}` "
            f"(image shape: {meta['image_size']}x{meta['image_size']} RGB, "
            f"{meta['num_classes']} classes: {meta['class_names']}). "
            "You do NOT know in advance whether a shortcut exists or which cue type is active. "
            "Use the registered tools to inspect the dataset, construct multi-regime OOD splits if a shortcut exists, "
            "verify Shortcut vs. Normal control models, and finish the session."
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        trace_events: list[dict[str, Any]] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_llm_latency_s = 0.0
        total_tool_calls = 0
        tool_errors = 0
        audit_failures = 0
        audit_repairs = 0

        for turn in range(1, self.max_turns + 1):
            resp = self.client.chat(messages=messages, tools=TOOL_SCHEMAS)
            total_prompt_tokens += resp.prompt_tokens
            total_completion_tokens += resp.completion_tokens
            total_llm_latency_s += resp.latency_s

            assistant_msg = resp.raw_assistant_message or {"role": "assistant", "content": resp.content}
            messages.append(assistant_msg)

            if not resp.tool_calls:
                trace_events.append({"turn": turn, "event": "text_only_stop", "content": resp.content})
                break

            for tc in resp.tool_calls:
                total_tool_calls += 1
                out = session.dispatch(tc.name, tc.arguments)
                if "error" in out:
                    tool_errors += 1
                if isinstance(out.get("audit"), dict) and not out["audit"].get("passed", True):
                    audit_failures += 1
                elif isinstance(out.get("audit"), dict) and out["audit"].get("passed", False) and audit_failures > 0:
                    audit_repairs += 1

                trace_events.append({
                    "turn": turn,
                    "tool": tc.name,
                    "arguments": tc.arguments,
                    "output": out,
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": json.dumps(out),
                })

            if session.finished is not None:
                break

        expected_cue = str(meta["cue_type"])
        predicted_cue = session.finished["detected_cue"] if session.finished else "none"
        cue_correct = predicted_cue == expected_cue

        # Check offline whether all final built splits passed audit (even when gate was disabled)
        final_audits = {reg: entry["audit"] for reg, entry in session.built_ood.items()}
        all_audits_passed = bool(final_audits) and all(a["passed"] for a in final_audits.values())
        if expected_cue == "none":
            all_audits_passed = (session.finished is not None) and (session.finished["status"] == "no_shortcut_detected") and (len(session.built_ood) == 0)

        return {
            "mode": "ood_harness_full" if self.enable_audit_gate else "harness_no_audit",
            "benchmark": benchmark_name,
            "trial_seed": trial_seed,
            "expected_cue": expected_cue,
            "predicted_cue": predicted_cue,
            "cue_correct": cue_correct,
            "finished": session.finished,
            "turns": len({e["turn"] for e in trace_events}),
            "total_tool_calls": total_tool_calls,
            "tool_errors": tool_errors,
            "audit_failures_caught": audit_failures,
            "audit_repairs": audit_repairs,
            "all_final_audits_passed": all_audits_passed,
            "final_audits": final_audits,
            "verifications": session.verifications,
            "token_usage": {
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "total_tokens": total_prompt_tokens + total_completion_tokens,
            },
            "llm_latency_s": round(total_llm_latency_s, 4),
            "wall_clock_s": round(time.monotonic() - t0, 4),
            "trace": trace_events,
        }
