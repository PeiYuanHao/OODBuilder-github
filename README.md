# OOD-Harness: DeepSeek Tool-Augmented Agent for Label-Preserving OOD Construction & Shortcut Verification

A clean, modular, reproducible research codebase for evaluating visual shortcut reliance via a **DeepSeek Function-Calling Harness** with registered OpenCV/NumPy OOD construction tools, a closed-loop **Audit Gate** (alignment $a$, Cramér's $V$, and foreground PSNR), and paired **Shortcut-Exposed vs. Normal Clean-Trained** model contrast verification.

## Architecture

```text
Dataset (RGB images + labels)
   │
   ▼
[1. Cue Inspection Tools]        scan_color_cue | scan_border_cue | scan_bg_texture_cue
   │  (no shortcut -> early stop)
   ▼
[2. Registered OOD Tools]        build_color_ood | build_border_ood (Telea) | build_bg_texture_ood
   │                              Regimes: ablated / random / conflict
   ▼
[3. Closed-Loop Audit Gate]      Checks foreground PSNR >= 35 dB, exact match >= 95%,
   │  (fail -> repair & retry)   and regime statistics (V_rand <= 0.10; a_conf <= 0.02, V_conf ≈ 1/(K-1))
   ▼
[4. Model Contrast Verifier]     Paired 5-seed Shortcut Model vs. Normal Clean-Trained Model
                                 Metrics: Delta_short, Delta_norm (false drop), Selectivity = Delta_short - Delta_norm
```

## Benchmarks (Zero-Overlap Visual Suite)

| Benchmark | Source | Shortcut Cue ($a_{\text{ID}}=95\%$) | Registered OOD Tool |
| --- | --- | --- | --- |
| `color_fmnist` | Fashion-MNIST (10 classes) | 5-color background channel | `build_color_ood` |
| `frame_cifar100` | CIFAR-100 (4 superclasses) | 3px 4-color outer border frame | `build_border_ood` (OpenCV Telea inpainting / swap) |
| `texture_bg_fmnist` | Fashion-MNIST (4 classes) | 4 procedural background textures | `build_bg_texture_ood` |
| `clean_control` | Fashion-MNIST (10 classes) | None (balanced uniform colors) | Early stop (`no_shortcut_detected`) |

## Quickstart (Conda)

```bash
conda create -n ood_ei python=3.11 -y
conda activate ood_ei
pip install -e ".[dev]"
```

### 1. Run Unit & Harness Integration Tests

```bash
pytest -v
```

### 2. Run Phase 1 Local Experiments (Benchmarks + 30 Paired 5-Seed Models + Tool Suite + Naive Baselines)

```bash
bash scripts/run_all_local.sh
```

### 3. Run Phase 2 Live DeepSeek Harness Evaluation

Copy `.env.example` to `.env` and set your DeepSeek API key (never commit `.env`):

```bash
cp .env.example .env
# Edit .env to set DEEPSEEK_API_KEY=...
ood-harness run-deepseek-eval --arch small_cnn --trials 5
ood-harness run-audit-stress --arch small_cnn --trials 5
python scripts/plot_paper_figures.py
python scripts/summarize_results.py
```

This runs 75 live DeepSeek API trajectories under identical 5-seed checkpoints and splits:
1. `ood_harness_full`: Blind DeepSeek + Registered Tools + Closed-Loop Audit Gate (20 nominal + 10 stress runs)
2. `harness_no_audit`: Blind DeepSeek + Registered Tools with Audit Gate disabled (20 nominal + 10 stress runs)
3. `deepseek_freecode`: Oracle-hinted unconstrained DeepSeek Python code generation (15 runs, subprocess audited)

## Key Verified Results (5-Seed Paired SmallCNN, 75 Live DeepSeek Runs)

| Method / Setting | Cue Hint | Blind Cue Acc. | Audit Pass | FG PSNR | Shortcut Drop | Normal Drop | Selectivity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Naive-Perturb (Color Jitter) | None | -- | 0.0% | 15.8 dB | 17.74 pp | 21.13 pp | `-3.38 pp` |
| Naive-Perturb (Gauss. Noise) | None | -- | 0.0% | 16.1 dB | 35.34 pp | 53.52 pp | `-18.18 pp` |
| Naive-Perturb (Center Cutout) | None | -- | 0.0% | 17.7 dB | 1.08 pp | 9.38 pp | `-8.30 pp` |
| DeepSeek-FreeCode (15 runs, macro) | Oracle | -- | 6.7% | 17.8 dB | 54.86 pp | 38.50 pp | `+16.36 pp` |
| **OOD-Harness Full (Nominal, 20 runs)** | **None** | **100.0%** | **100.0%** | **∞** | **43.33 pp** | **-0.39 pp** | **`+43.72 pp`** |
| Harness-NoAudit (Stress, 10 runs) | None | 100.0% | 30.0% | 40.3 dB* | 49.46 pp | 14.96 pp | `+34.50 pp` |
| **OOD-Harness Full (Stress, 10 runs)** | **None** | **100.0%** | **100.0%** | **∞** | **60.66 pp** | **-0.28 pp** | **`+60.94 pp`** |

*\*Capped at 99 dB for lossless runs; the 7/10 corrupted stress runs averaged 15.1 dB.*

## Repository Layout

- `configs/experiment.yaml`: Single source of truth for splits, seeds, hyperparameters, and audit thresholds.
- `src/ood_harness/benchmarks/`: Deterministic `.npz` dataset builders and PyTorch datasets.
- `src/ood_harness/models/`: `SmallCNN` / `ResNet-18` architectures and paired multi-seed trainer.
- `src/ood_harness/tools/`: Cue inspectors, OpenCV OOD builders, Audit Gate, model verifier, and JSON-schema tool registry.
- `src/ood_harness/harness/`: DeepSeek OpenAI-compatible client, `OODHarnessAgent`, and `DeepSeek-FreeCode` baseline.
- `scripts/`: End-to-end local runner (`run_all_local.sh`), publication figure generator (`plot_paper_figures.py`), and result summarizer (`summarize_results.py`).
- `results/`: Saved JSON/CSV metrics and raw 75-run DeepSeek API traces (checkpoints are gitignored).
- `figures/`: Vector PDF/PNG publication figures (`Fig1_Harness_and_Samples.pdf`, `Fig2_Method_Comparison.pdf`).
- `tests/`: Unit tests for tools/auditor and mock integration tests for closed-loop audit retries (`7/7` passing).

## License

MIT License (see `LICENSE`).
