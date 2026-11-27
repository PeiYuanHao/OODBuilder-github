# OODBuilder: A Closed-Loop LLM Agent for Visual Dataset Safety Auditing

[Quickstart](#quickstart-conda) · [Experiment results](#main-experimental-results-table-i--fig-2-in-paper) · [Citation](#citation) · [Report an issue](https://github.com/PeiYuanHao/OODBuilder-github/issues/new)

Official code, benchmarks, and experiment logs for the paper:

> **OODBuilder: A Closed-Loop LLM Agent for Visual Dataset Safety Auditing**  
> Peiyuan Hao, Zhongguo Yang\*, Wenbo Jiang  
> *School of Artificial Intelligence and Computer Science, North China University of Technology, Beijing, China*  
> Repository: https://github.com/PeiYuanHao/OODBuilder-github

**OODBuilder** is a tool-augmented large language model (LLM) agent with closed-loop verification for visual dataset safety auditing. Given a blind visual dataset with no cue hints, OODBuilder runs typed inspection, OOD editing, auditing, and paired-model verification tools via DeepSeek function calling (`deepseek-chat`). Every constructed split passes a pixel-and-statistics **Audit Gate** before GPU testing, triggering automatic parameter repair on failure.

## Closed-Loop Architecture & Visual Outputs

![OODBuilder Architecture and Sample Outputs](figures/Fig1_Harness_and_Samples.png)

```text
Blind Visual Dataset (X, y)  [No Cue Hint]
   │
   ▼
[1. Blind Cue Inspection]        scan_color_cue | scan_border_cue | scan_bg_texture_cue
   │  (V < 0.25 -> Clean Early-Stop, 0 GPU calls)
   ▼
[2. Typed OOD Builders]          build_color_ood | build_border_ood (Telea) | build_bg_texture_ood
   │                              Regimes: Ablated / Random / Conflict
   ▼
[3. Closed-Loop Audit Gate]      Checks FG PSNR >= 35 dB, exact match >= 95%, and post-edit V
   │  (Fail -> automatic parameter repair & rebuild)
   ▼
[4. Paired Model Verification]   5-Seed Shortcut Model vs. Clean-Trained Control Model
                                 Diagnostic Selectivity: Sel = Delta_short - Delta_norm
```

## Visual Benchmarks

All four RGB benchmarks are deterministically generated from Fashion-MNIST and CIFAR-100:

| Benchmark | Source | Spurious Cue ($a_{\text{ID}} \approx 95\%$) | Registered OOD Tool |
| --- | --- | --- | --- |
| `Color-FMNIST` (`color_fmnist`) | Fashion-MNIST ($28\times 28$, 10 classes) | 5 bright background colors | `build_color_ood` |
| `Frame-CIFAR100` (`frame_cifar100`) | CIFAR-100 ($32\times 32$, 4 super-classes) | 3 px 4-color outer border frame | `build_border_ood` (OpenCV Telea / swap) |
| `TextureBG-FMNIST` (`texture_bg_fmnist`) | Fashion-MNIST ($32\times 32$, 4 classes) | 4 gray procedural background textures | `build_bg_texture_ood` |
| `Clean-Control` (`clean_control`) | Fashion-MNIST ($28\times 28$, 10 classes) | None (random balanced backgrounds, $V=0.030$) | Early stop (`clean_control`, 0 GPU) |

## Quickstart (Conda)

> **Note:** Both `oodbuilder` and `ood-harness` CLI commands invoke the same entry point (`src/ood_harness/cli.py`), keeping full backward compatibility with saved logs and tests.

```bash
git clone https://github.com/PeiYuanHao/OODBuilder-github.git
cd OODBuilder-github

conda create -n ood_ei python=3.11 -y
conda activate ood_ei
pip install -r requirements.txt
pip install -e ".[dev]"
```

### 1. Run Unit & Closed-Loop Audit Integration Tests

```bash
pytest -v
```

### 2. Run Phase 1 Local Experiments (Benchmarks + 30 Paired Models + Tool Suite + Naive Baselines)

```bash
bash scripts/run_all_local.sh
```

### 3. Run Phase 2 Live DeepSeek Experiments (75 Live Runs) & Regenerate Figures

Copy `.env.example` to `.env` and set your `DEEPSEEK_API_KEY` (`.env` is gitignored and never committed):

```bash
cp .env.example .env
# Edit .env to set DEEPSEEK_API_KEY=...

# 55 standard runs: OODBuilder Full (20) + OODBuilder-NoAudit (20) + DeepSeek-FreeCode (15)
oodbuilder run-deepseek-eval --arch small_cnn --trials 5

# 20 unsafe-parameter stress-test runs: OODBuilder Full (10) + OODBuilder-NoAudit (10)
oodbuilder run-audit-stress --arch small_cnn --trials 5

# Regenerate publication figures and summary CSV
python scripts/plot_paper_figures.py
python scripts/summarize_results.py
```

## Main Experimental Results (Table I & Fig. 2 in Paper)

![Diagnostic Selectivity Comparison](figures/Fig2_Method_Comparison.png)

Evaluated across 30 paired 5-seed `SmallCNN` checkpoints and 75 live DeepSeek API runs (equal average across the three shortcut benchmarks; `Conflict` regime for OODBuilder variants):

| Method / Setting | Cue Hint | Blind Cue Acc. | Exec. OK | Audit Pass | FG PSNR | $\Delta_{\text{short}}$ | $\Delta_{\text{norm}}$ | Selectivity ($\mathrm{Sel}$) | Turns / Tokens |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive-Perturb (Color Jitter) | None | -- | 100.0% | 0.0% | 15.8 dB | 17.74 pp | 21.13 pp | `-3.38 pp` | -- |
| Naive-Perturb (Gauss. Noise) | None | -- | 100.0% | 0.0% | 16.1 dB | 35.34 pp | 53.52 pp | `-18.18 pp` | -- |
| Naive-Perturb (Center Cutout) | None | -- | 100.0% | 0.0% | 17.7 dB | 1.08 pp | 9.38 pp | `-8.30 pp` | -- |
| DeepSeek-FreeCode (15 runs)$^\dagger$ | Oracle | -- | 93.3% | 6.7% | 17.8 dB | 54.86 pp | 38.50 pp | `+16.36 pp` | 1.0 / 1.6k |
| OODBuilder-NoAudit (Standard, 20) | None | 100.0% | 100.0% | 100.0% | $\infty$ | 43.33 pp | -0.39 pp | `+43.72 pp` | 3.5 / 7.2k |
| **OODBuilder Full (Standard, 20)** | **None** | **100.0%** | **100.0%** | **100.0%** | **$\infty$** | **43.33 pp** | **-0.39 pp** | **`+43.72 pp`** | **3.5 / 8.8k** |
| OODBuilder-NoAudit (Stress, 10) | None | 100.0% | 100.0% | 30.0% | 40.3 dB$^\ddagger$ | 49.46 pp | 14.96 pp | `+34.50 pp` | 4.4 / 9.9k |
| **OODBuilder Full (Stress, 10)** | **None** | **100.0%** | **100.0%** | **100.0%** | **$\infty$** | **60.66 pp** | **-0.28 pp** | **`+60.94 pp`** | **5.1 / 14.5k** |

*$^\dagger$Equal average across executed trials (5/5 Color, 5/5 Frame, 4/5 TextureBG; micro-average over 14 runs: $\mathrm{Sel}=+17.37$ pp, $\Delta_{\text{norm}}=38.09$ pp). $^\ddagger$Capped at 99 dB for lossless splits; the 7/10 damaged runs averaged 15.1 dB.*

## Repository Layout

- `configs/experiment.yaml`: Centralized configuration for benchmarks, seeds, training hyperparameters, and Audit Gate thresholds.
- `src/ood_harness/benchmarks/`: Deterministic `.npz` visual benchmark builders and PyTorch datasets.
- `src/ood_harness/models/`: `SmallCNN` / `ResNet-18` models and paired 5-seed trainer.
- `src/ood_harness/tools/`: Blind cue inspectors, typed OpenCV/NumPy OOD builders, Audit Gate, paired model verifier, and JSON-schema tool registry.
- `src/ood_harness/harness/`: DeepSeek OpenAI-compatible client, `OODHarnessAgent` (OODBuilder), and `DeepSeek-FreeCode` baseline.
- `scripts/`: Local experiment pipeline (`run_all_local.sh`), publication figure generator (`plot_paper_figures.py`), and results summarizer (`summarize_results.py`).
- `results/`: Saved JSON/CSV metrics and raw 75-run DeepSeek API traces (`results/checkpoints/` is gitignored).
- `figures/`: Publication-ready vector PDF/PNG figures (`Fig1_Harness_and_Samples.pdf`, `Fig2_Method_Comparison.pdf`).
- `tests/`: Unit tests for tools/auditor and mock integration tests for closed-loop Audit Gate retries (`7/7` passing).

## Citation

Use the BibTeX entry below to cite the paper. To cite the software, use the repository’s **Cite this repository** menu or see [CITATION.cff](CITATION.cff).

```bibtex
@inproceedings{hao2026oodbuilder,
  title     = {OODBuilder: A Closed-Loop LLM Agent for Visual Dataset Safety Auditing},
  author    = {Hao, Peiyuan and Yang, Zhongguo and Jiang, Wenbo},
  year      = {2026},
  note      = {Code: https://github.com/PeiYuanHao/OODBuilder-github}
}
```

## License

MIT License (see [LICENSE](LICENSE)).
