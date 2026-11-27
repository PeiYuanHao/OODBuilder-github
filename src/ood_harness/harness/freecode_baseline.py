"""DeepSeek-FreeCode baseline: unconstrained LLM code generation without registered tools or audit gate."""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from ood_harness.harness.deepseek_client import LLMClient
from ood_harness.tools.auditor import compute_foreground_fidelity
from ood_harness.tools.verifier import verify_models_on_ood


FREECODE_SYSTEM_PROMPT = """You are a computer vision engineer. Write a self-contained Python function:
```python
def construct_ood(images: np.ndarray, labels: np.ndarray) -> np.ndarray:
```
that takes uint8 RGB images of shape (N, H, W, 3) and integer labels of shape (N,), and returns a uint8 RGB array of the SAME shape (N, H, W, 3) representing a shortcut-breaking out-of-distribution (OOD) test set that disrupts spurious background/color/frame/texture cues while keeping object labels intact.
You may use only `numpy` and `cv2`. Return ONLY one fenced ```python ... ``` code block."""


def _extract_python_code(text: str) -> str:
    match = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text.strip()


def run_freecode_baseline(
    client: LLMClient,
    benchmark_name: str,
    arrays: dict[str, np.ndarray],
    meta: dict[str, Any],
    cfg: dict[str, Any],
    trial_seed: int = 123,
    arch: str = "small_cnn",
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Ask DeepSeek to write an ad-hoc OOD construction script and evaluate it in a subprocess."""
    t0 = time.monotonic()
    user_prompt = (
        f"Dataset: {meta['display_name']} ({meta['image_size']}x{meta['image_size']} RGB, "
        f"{meta['num_classes']} classes: {meta['class_names']}). "
        f"Suspected shortcut category: {meta['cue_type']}. "
        "Write `construct_ood(images, labels)` to break this shortcut without corrupting the foreground object."
    )
    resp = client.chat(
        messages=[
            {"role": "system", "content": FREECODE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        tools=None,
    )
    code = _extract_python_code(resp.content)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        in_npz = tmp / "input.npz"
        out_npy = tmp / "output.npy"
        script_py = tmp / "generated_ood.py"

        np.savez(
            in_npz,
            images=arrays["test_ood_id_images"],
            labels=arrays["test_ood_labels"],
        )
        runner = (
            "import numpy as np\n"
            "import cv2\n"
            f"np.random.seed({int(trial_seed)})\n\n"
            f"{code}\n\n"
            f"data = np.load({str(in_npz)!r})\n"
            "ood = construct_ood(data['images'].copy(), data['labels'].copy())\n"
            "ood = np.asarray(ood, dtype=np.uint8)\n"
            "assert ood.shape == data['images'].shape, f'Bad shape: {ood.shape}'\n"
            f"np.save({str(out_npy)!r}, ood)\n"
        )
        script_py.write_text(runner, encoding="utf-8")

        exec_ok = False
        exec_error = ""
        ood_imgs: np.ndarray | None = None
        try:
            proc = subprocess.run(
                [sys.executable, str(script_py)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode == 0 and out_npy.exists():
                ood_imgs = np.load(out_npy)
                exec_ok = True
            else:
                exec_error = (proc.stderr or proc.stdout or f"exit code {proc.returncode}")[-500:]
        except subprocess.TimeoutExpired:
            exec_error = f"Subprocess timed out after {timeout_s}s"
        except Exception as exc:
            exec_error = str(exc)

    fidelity = None
    verification = None
    if exec_ok and ood_imgs is not None:
        fidelity = compute_foreground_fidelity(
            arrays["test_ood_id_images"],
            ood_imgs,
            arrays["test_ood_masks"],
        )
        if not meta.get("is_clean_control", False):
            verification = verify_models_on_ood(
                benchmark_name=benchmark_name,
                test_id_images=arrays["test_id_images"],
                test_id_labels=arrays["test_id_labels"],
                ood_images=ood_imgs,
                ood_labels=arrays["test_ood_labels"],
                num_classes=int(meta["num_classes"]),
                cfg=cfg,
                arch=arch,
            )

    return {
        "mode": "deepseek_freecode",
        "benchmark": benchmark_name,
        "trial_seed": trial_seed,
        "execution_success": exec_ok,
        "execution_error": exec_error,
        "fidelity": fidelity,
        "verification": verification,
        "token_usage": {
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "total_tokens": resp.total_tokens,
        },
        "llm_latency_s": resp.latency_s,
        "wall_clock_s": round(time.monotonic() - t0, 4),
        "generated_code": code,
    }
