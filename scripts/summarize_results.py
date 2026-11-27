"""Summarize all local tool-suite, Naive-Perturb, and live DeepSeek Harness results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ood_harness.config import load_config


def summarize_deepseek(cfg: dict[str, Any], arch: str = "small_cnn") -> pd.DataFrame:
    res_dir = Path(cfg["paths"]["results_dir"])
    ds_path = res_dir / "deepseek_eval" / f"deepseek_comparison_{arch}.json"
    if not ds_path.exists():
        raise FileNotFoundError(f"Missing DeepSeek eval output: {ds_path}")
    data = json.loads(ds_path.read_text(encoding="utf-8"))

    rows = []
    for mode in ("ood_harness_full", "harness_no_audit", "deepseek_freecode"):
        runs = data.get(mode, [])
        if not runs:
            continue
        if mode in ("ood_harness_full", "harness_no_audit"):
            shortcut_runs = [r for r in runs if r["expected_cue"] != "none"]
            clean_runs = [r for r in runs if r["expected_cue"] == "none"]
            cue_acc = np.mean([r["cue_correct"] for r in runs]) * 100.0
            clean_early = np.mean([r["all_final_audits_passed"] for r in clean_runs]) * 100.0 if clean_runs else float("nan")
            audit_pass = np.mean([r["all_final_audits_passed"] for r in runs]) * 100.0
            exec_ok = np.mean([r["tool_errors"] == 0 and r["finished"] is not None for r in runs]) * 100.0

            psnrs, sc_drops, nm_drops, sels = [], [], [], []
            for r in shortcut_runs:
                conf_a = r["final_audits"].get("conflict")
                if conf_a:
                    psnrs.append(conf_a["fg_psnr_db"])
                conf_v = r["verifications"].get("conflict")
                if conf_v:
                    sc_drops.append(conf_v["shortcut_drop_pp"]["mean"])
                    nm_drops.append(conf_v["normal_drop_pp"]["mean"])
                    sels.append(conf_v["selectivity_pp"]["mean"])

            rows.append({
                "method": mode,
                "n_runs": len(runs),
                "cue_acc_pct": round(cue_acc, 2),
                "clean_early_stop_pct": round(clean_early, 2),
                "exec_success_pct": round(exec_ok, 2),
                "audit_pass_pct": round(audit_pass, 2),
                "conflict_fg_psnr_db": round(float(np.mean(psnrs)), 2) if psnrs else float("nan"),
                "conflict_shortcut_drop_pp": round(float(np.mean(sc_drops)), 2) if sc_drops else float("nan"),
                "conflict_normal_drop_pp": round(float(np.mean(nm_drops)), 2) if nm_drops else float("nan"),
                "conflict_selectivity_pp": round(float(np.mean(sels)), 2) if sels else float("nan"),
                "mean_turns": round(float(np.mean([r["turns"] for r in runs])), 2),
                "mean_tokens": round(float(np.mean([r["token_usage"]["total_tokens"] for r in runs])), 1),
                "mean_wall_s": round(float(np.mean([r["wall_clock_s"] for r in runs])), 2),
            })
        else:
            exec_ok = np.mean([r["execution_success"] for r in runs]) * 100.0
            ok_runs = [r for r in runs if r["execution_success"] and r.get("verification") and r.get("fidelity")]
            psnrs = [r["fidelity"]["fg_psnr_db"] for r in ok_runs]
            fg_pass = np.mean([
                (r["fidelity"]["fg_psnr_db"] >= 35.0 and r["fidelity"]["fg_exact_ratio"] >= 0.95)
                if r["execution_success"] and r.get("fidelity") else False
                for r in runs
            ]) * 100.0
            sc_drops = [r["verification"]["shortcut_drop_pp"]["mean"] for r in ok_runs]
            nm_drops = [r["verification"]["normal_drop_pp"]["mean"] for r in ok_runs]
            sels = [r["verification"]["selectivity_pp"]["mean"] for r in ok_runs]
            rows.append({
                "method": mode,
                "n_runs": len(runs),
                "cue_acc_pct": float("nan"),  # oracle hint provided to FreeCode
                "clean_early_stop_pct": float("nan"),
                "exec_success_pct": round(exec_ok, 2),
                "audit_pass_pct": round(fg_pass, 2),
                "conflict_fg_psnr_db": round(float(np.mean(psnrs)), 2) if psnrs else float("nan"),
                "conflict_shortcut_drop_pp": round(float(np.mean(sc_drops)), 2) if sc_drops else float("nan"),
                "conflict_normal_drop_pp": round(float(np.mean(nm_drops)), 2) if nm_drops else float("nan"),
                "conflict_selectivity_pp": round(float(np.mean(sels)), 2) if sels else float("nan"),
                "mean_turns": 1.0,
                "mean_tokens": round(float(np.mean([r["token_usage"]["total_tokens"] for r in runs])), 1),
                "mean_wall_s": round(float(np.mean([r["wall_clock_s"] for r in runs])), 2),
            })

    df = pd.DataFrame(rows)
    out_csv = res_dir / "deepseek_eval" / f"deepseek_summary_{arch}.csv"
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))

    # Also print per-benchmark breakdown
    print("\n=== Per-Benchmark DeepSeek Breakdown ===")
    for mode in ("ood_harness_full", "harness_no_audit", "deepseek_freecode"):
        runs = data.get(mode, [])
        if not runs:
            continue
        print(f"\n--- {mode} ---")
        for b in ("color_fmnist", "frame_cifar100", "texture_bg_fmnist", "clean_control"):
            sub = [r for r in runs if r["benchmark"] == b]
            if not sub:
                continue
            if mode == "deepseek_freecode":
                ok = [r for r in sub if r["execution_success"]]
                psnr_m = np.mean([r["fidelity"]["fg_psnr_db"] for r in ok]) if ok else float("nan")
                sc_m = np.mean([r["verification"]["shortcut_drop_pp"]["mean"] for r in ok]) if ok else float("nan")
                nm_m = np.mean([r["verification"]["normal_drop_pp"]["mean"] for r in ok]) if ok else float("nan")
                sel_m = np.mean([r["verification"]["selectivity_pp"]["mean"] for r in ok]) if ok else float("nan")
                print(f"  {b:18s}: exec={len(ok)}/{len(sub)} | PSNR={psnr_m:5.1f}dB | SC={sc_m:5.2f} | NM={nm_m:5.2f} | Sel={sel_m:+6.2f}")
            else:
                acc = sum(1 for r in sub if r["cue_correct"])
                aud = sum(1 for r in sub if r["all_final_audits_passed"])
                confs = [r["verifications"]["conflict"] for r in sub if "conflict" in r.get("verifications", {})]
                sel_m = np.mean([v["selectivity_pp"]["mean"] for v in confs]) if confs else float("nan")
                sc_m = np.mean([v["shortcut_drop_pp"]["mean"] for v in confs]) if confs else float("nan")
                nm_m = np.mean([v["normal_drop_pp"]["mean"] for v in confs]) if confs else float("nan")
                print(f"  {b:18s}: cue={acc}/{len(sub)} | audit={aud}/{len(sub)} | SC={sc_m:5.2f} | NM={nm_m:5.2f} | Sel={sel_m:+6.2f}")
    return df


if __name__ == "__main__":
    summarize_deepseek(load_config(), arch="small_cnn")
