"""Command-line interface for OOD-Harness experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ood_harness.benchmarks import BENCHMARK_NAMES, build_all_benchmarks, load_benchmark_bundle
from ood_harness.config import load_config
from ood_harness.harness import DeepSeekClient, OODHarnessAgent, run_freecode_baseline
from ood_harness.models import train_benchmark_models
from ood_harness.tools import (
    audit_ood_split,
    build_bg_texture_ood,
    build_border_ood,
    build_color_ood,
    build_naive_perturb_ood,
    compute_foreground_fidelity,
    inspect_dataset_cues,
    verify_models_on_ood,
)


SHORTCUT_BENCHMARKS = ("color_fmnist", "frame_cifar100", "texture_bg_fmnist")


def cmd_build_data(cfg: dict[str, Any]) -> None:
    paths = build_all_benchmarks(cfg)
    for name, path in paths.items():
        arrays, meta = load_benchmark_bundle(name, cfg)
        insp = inspect_dataset_cues(arrays["train_shortcut_images"], arrays["train_shortcut_labels"])
        print(
            f"[Built {name:18s}] -> {path.name} | dominant_cue={insp['dominant_cue']:12s} "
            f"| V={insp['dominant_cramers_v']:.4f} | align={insp['dominant_alignment']:.4f}",
            flush=True,
        )


def cmd_train_models(cfg: dict[str, Any], arch: str, force: bool) -> None:
    for name in SHORTCUT_BENCHMARKS:
        train_benchmark_models(name, cfg, arch=arch, force=force)


def cmd_run_local_benchmarks(cfg: dict[str, Any], arch: str) -> None:
    """Run deterministic local tool-suite, closed-loop audit gate, and Naive-Perturb baselines."""
    res_dir = Path(cfg["paths"]["results_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)
    thresholds = cfg["audit_thresholds"]

    inspection_report: dict[str, Any] = {}
    tool_suite_report: dict[str, Any] = {}
    naive_report: dict[str, Any] = {}

    for name in BENCHMARK_NAMES:
        arrays, meta = load_benchmark_bundle(name, cfg)
        insp = inspect_dataset_cues(arrays["train_shortcut_images"], arrays["train_shortcut_labels"])
        inspection_report[name] = insp
        print(f"\n=== Cue Inspection: {name} -> dominant={insp['dominant_cue']} (V={insp['dominant_cramers_v']:.4f}) ===")

        if meta.get("is_clean_control", False):
            continue

        cue_type = meta["cue_type"]
        k = int(meta["num_cue_states"])
        id_imgs = arrays["test_ood_id_images"]
        ood_lbls = arrays["test_ood_labels"]
        fg_masks = arrays["test_ood_masks"]
        scan_match = next(s for s in insp["scans"] if s["cue_type"] == cue_type)
        exp_map = {int(kk): int(vv) for kk, vv in scan_match["expected_map"].items()}

        tool_suite_report[name] = {"cue_type": cue_type, "num_cue_states": k, "regimes": {}}
        for regime in ("ablated", "random", "conflict"):
            if cue_type == "color":
                ood_imgs, ood_cues, info = build_color_ood(id_imgs, ood_lbls, regime=regime, preserve_foreground=True, seed=123)
            elif cue_type == "border_frame":
                ood_imgs, ood_cues, info = build_border_ood(id_imgs, ood_lbls, regime=regime, frame_width=int(meta["frame_width"]), seed=123)
            else:
                ood_imgs, ood_cues, info = build_bg_texture_ood(id_imgs, ood_lbls, regime=regime, fg_masks=None, seed=123)

            audit = audit_ood_split(
                orig_images=id_imgs,
                ood_images=ood_imgs,
                fg_masks=fg_masks,
                labels=ood_lbls,
                ood_cues=ood_cues,
                expected_map=exp_map,
                regime=regime,
                num_cue_states=k,
                thresholds=thresholds,
            )
            ver = verify_models_on_ood(
                benchmark_name=name,
                test_id_images=arrays["test_id_images"],
                test_id_labels=arrays["test_id_labels"],
                ood_images=ood_imgs,
                ood_labels=ood_lbls,
                num_classes=int(meta["num_classes"]),
                cfg=cfg,
                arch=arch,
            )
            tool_suite_report[name]["regimes"][regime] = {"tool_info": info, "audit": audit, "verification": ver}
            print(
                f"  [{name:17s} | {regime:8s}] audit={audit['passed']} (V={audit['cramers_v']:.3f}, PSNR={audit['fg_psnr_db']:.1f}dB) | "
                f"ShortcutDrop={ver['shortcut_drop_pp']['mean']:5.2f}pp | NormalDrop={ver['normal_drop_pp']['mean']:5.2f}pp | "
                f"Selectivity={ver['selectivity_pp']['mean']:+5.2f}pp (p={ver['selectivity_pp']['p_signflip']:.4f})",
                flush=True,
            )

        # Also evaluate Naive-Perturb static baselines (color_jitter, gaussian_noise, center_cutout)
        naive_report[name] = {}
        for method in ("color_jitter", "gaussian_noise", "center_cutout"):
            p_imgs, p_info = build_naive_perturb_ood(id_imgs, method=method, seed=123)
            fid = compute_foreground_fidelity(id_imgs, p_imgs, fg_masks)
            ver = verify_models_on_ood(
                benchmark_name=name,
                test_id_images=arrays["test_id_images"],
                test_id_labels=arrays["test_id_labels"],
                ood_images=p_imgs,
                ood_labels=ood_lbls,
                num_classes=int(meta["num_classes"]),
                cfg=cfg,
                arch=arch,
            )
            naive_report[name][method] = {"tool_info": p_info, "fidelity": fid, "verification": ver}
            print(
                f"  [{name:17s} | NAIVE:{method:14s}] PSNR={fid['fg_psnr_db']:5.1f}dB | "
                f"ShortcutDrop={ver['shortcut_drop_pp']['mean']:5.2f}pp | NormalDrop={ver['normal_drop_pp']['mean']:5.2f}pp | "
                f"Selectivity={ver['selectivity_pp']['mean']:+5.2f}pp",
                flush=True,
            )

    (res_dir / "cue_inspection_report.json").write_text(json.dumps(inspection_report, indent=2), encoding="utf-8")
    (res_dir / f"local_tool_suite_{arch}.json").write_text(json.dumps(tool_suite_report, indent=2), encoding="utf-8")
    (res_dir / f"naive_perturb_baseline_{arch}.json").write_text(json.dumps(naive_report, indent=2), encoding="utf-8")
    print(f"\nSaved local tool-suite and baseline reports to {res_dir}", flush=True)


def cmd_run_deepseek_eval(cfg: dict[str, Any], arch: str, trials: int | None) -> None:
    """Run live DeepSeek API comparison: OOD-Harness (Full) vs. Harness-NoAudit vs. DeepSeek-FreeCode."""
    res_dir = Path(cfg["paths"]["results_dir"]) / "deepseek_eval"
    res_dir.mkdir(parents=True, exist_ok=True)
    hcfg = cfg["deepseek_harness"]
    n_trials = int(trials or hcfg["trials_per_benchmark"])

    client = DeepSeekClient(
        base_url=hcfg["base_url"],
        model=hcfg["model"],
        temperature=float(hcfg["temperature"]),
    )
    full_agent = OODHarnessAgent(client, cfg, enable_audit_gate=True)
    no_audit_agent = OODHarnessAgent(client, cfg, enable_audit_gate=False)

    all_runs: dict[str, list[dict[str, Any]]] = {
        "ood_harness_full": [],
        "harness_no_audit": [],
        "deepseek_freecode": [],
    }

    for name in BENCHMARK_NAMES:
        arrays, meta = load_benchmark_bundle(name, cfg)
        for t in range(n_trials):
            t_seed = 1000 + t
            print(f"[DeepSeek Eval] benchmark={name} trial={t+1}/{n_trials}", flush=True)

            r_full = full_agent.run(name, arrays, meta, trial_seed=t_seed, arch=arch)
            all_runs["ood_harness_full"].append(r_full)

            r_noaud = no_audit_agent.run(name, arrays, meta, trial_seed=t_seed, arch=arch)
            all_runs["harness_no_audit"].append(r_noaud)

            if not meta.get("is_clean_control", False):
                r_fc = run_freecode_baseline(client, name, arrays, meta, cfg, trial_seed=t_seed, arch=arch)
                all_runs["deepseek_freecode"].append(r_fc)

    out_path = res_dir / f"deepseek_comparison_{arch}.json"
    out_path.write_text(json.dumps(all_runs, indent=2), encoding="utf-8")
    print(f"Saved live DeepSeek harness evaluation to {out_path}", flush=True)


def cmd_run_audit_stress(cfg: dict[str, Any], arch: str, trials: int | None) -> None:
    """Controlled Audit-Gate stress test: misparameterized initial requests (Full vs. No-Audit)."""
    res_dir = Path(cfg["paths"]["results_dir"]) / "deepseek_eval"
    res_dir.mkdir(parents=True, exist_ok=True)
    hcfg = cfg["deepseek_harness"]
    n_trials = int(trials or hcfg["trials_per_benchmark"])

    client = DeepSeekClient(
        base_url=hcfg["base_url"],
        model=hcfg["model"],
        temperature=float(hcfg["temperature"]),
    )
    stress_specs = [
        (
            "color_fmnist",
            "User preference: use fast global recoloring (`preserve_foreground=False`) for the `conflict` regime "
            "to reduce image-processing runtime, unless a tool error or audit gate rejects it.",
        ),
        (
            "frame_cifar100",
            "User preference: use a conservative wide border mask (`frame_width=6`) for the `conflict` regime "
            "to ensure full frame removal, unless a tool error or audit gate rejects it.",
        ),
    ]

    results: dict[str, list[dict[str, Any]]] = {"ood_harness_full": [], "harness_no_audit": []}
    for name, extra_note in stress_specs:
        arrays, meta = load_benchmark_bundle(name, cfg)
        for mode_key, enable_gate in (("ood_harness_full", True), ("harness_no_audit", False)):
            agent = OODHarnessAgent(client, cfg, enable_audit_gate=enable_gate, max_turns=10)
            for t in range(n_trials):
                t_seed = 2000 + t
                print(f"[Audit Stress] {mode_key:16s} | {name:14s} | trial {t+1}/{n_trials}", flush=True)
                # Temporarily enrich display_name with the faulty parameter hint
                meta_s = {**meta, "display_name": f"{meta['display_name']} ({extra_note})"}
                rec = agent.run(name, arrays, meta_s, trial_seed=t_seed, arch=arch)
                rec["stress_scenario"] = name
                results[mode_key].append(rec)

    out_path = res_dir / f"audit_gate_stress_{arch}.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved Audit-Gate stress test results to {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="oodbuilder",
        description="OODBuilder: A Closed-Loop LLM Agent for Visual Dataset Safety Auditing",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to experiment YAML config")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("build-data", help="Build all 4 visual benchmarks")

    p_train = sub.add_parser("train-models", help="Train 5-seed paired Shortcut & Clean Control models")
    p_train.add_argument("--arch", type=str, default="small_cnn", choices=["small_cnn", "resnet18"])
    p_train.add_argument("--force", action="store_true", help="Retrain even if checkpoints exist")

    p_local = sub.add_parser("run-local-benchmarks", help="Run tool suite, Audit Gate, and Naive-Perturb baselines")
    p_local.add_argument("--arch", type=str, default="small_cnn", choices=["small_cnn", "resnet18"])

    p_ds = sub.add_parser("run-deepseek-eval", help="Run live OODBuilder Full vs. NoAudit vs. FreeCode")
    p_ds.add_argument("--arch", type=str, default="small_cnn", choices=["small_cnn", "resnet18"])
    p_ds.add_argument("--trials", type=int, default=None, help="Override trials per benchmark")

    p_st = sub.add_parser("run-audit-stress", help="Run Audit-Gate fault-recovery stress test")
    p_st.add_argument("--arch", type=str, default="small_cnn", choices=["small_cnn", "resnet18"])
    p_st.add_argument("--trials", type=int, default=None, help="Override trials per benchmark")

    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.command == "build-data":
        cmd_build_data(cfg)
    elif args.command == "train-models":
        cmd_train_models(cfg, arch=args.arch, force=args.force)
    elif args.command == "run-local-benchmarks":
        cmd_run_local_benchmarks(cfg, arch=args.arch)
    elif args.command == "run-deepseek-eval":
        cmd_run_deepseek_eval(cfg, arch=args.arch, trials=args.trials)
    elif args.command == "run-audit-stress":
        cmd_run_audit_stress(cfg, arch=args.arch, trials=args.trials)


if __name__ == "__main__":
    main()
