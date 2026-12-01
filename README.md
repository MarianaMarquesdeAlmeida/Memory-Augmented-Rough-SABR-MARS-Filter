# Memory-Augmented Rough-SABR (MARS) Filter

Code and analysis notebooks for the MSc Mathematics and Finance thesis *Stochastic Filtering of BTC Option Surfaces* (Mariana Marques de Almeida, Imperial College London).

The project compares a Markovian SABR particle filter with a memory-augmented rough-SABR particle filter for sequential prediction of Deribit BTC option panels. The rough model carries a finite-dimensional Markovian lift of the fractional volatility driver within each particle.

## Repository structure

| Path | Description |
| --- | --- |
| [src/normal_sabr_pf_common_eval.py](src/normal_sabr_pf_common_eval.py) | Markovian SABR benchmark. |
| [src/rough_sabr_pf_common_eval.py](src/rough_sabr_pf_common_eval.py) | Memory-augmented rough-SABR filter. |
| [scripts/run_rolling_windows.py](scripts/run_rolling_windows.py) | Batch runner for the main paired experiments. |
| [configs/rolling_windows.csv](configs/rolling_windows.csv) | Optional window configuration with one-based, inclusive bounds. |
| [data/raw/btc_options_snapshots_5d.csv](data/raw/btc_options_snapshots_5d.csv) | Original market snapshots, stored with Git LFS. |
| [notebooks/](notebooks/) | Seven analysis and diagnostic notebooks. |
| [requirements.txt](requirements.txt) | Python dependencies. |

## Setup

Use Python 3.10 or later, Git and Git LFS. With Git LFS installed, clone the repository:

```bash
git lfs install
git clone https://github.com/MarianaMarquesdeAlmeida/Memory-Augmented-Rough-SABR-MARS-Filter.git
cd Memory-Augmented-Rough-SABR-MARS-Filter
```

From the repository root, create a virtual environment:

```bash
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Linux/macOS or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell, then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Open the notebooks in a Jupyter-compatible editor and select this Python environment as the kernel. `requirements.txt` includes `ipykernel`. To use JupyterLab, install its interface separately with `python -m pip install jupyterlab`, then launch it with `python -m jupyterlab`.

## Data

The empirical study uses Deribit BTC option snapshots collected from 26 May to 1 June 2026. The original CSV is approximately 310.5 MB. From the repository root, download the Git LFS data with:

```bash
git lfs pull
```

The dataset is expected at:

```text
data/raw/btc_options_snapshots_5d.csv
```

The runner accepts an alternative location through `--raw-csv`. When using another location, also update the data-path settings in any notebooks that read the raw CSV or generate experiments.

Experiment outputs, comparison tables and figures are generated locally under `outputs/` and are excluded from version control. The empirical notebooks require the corresponding experiment outputs.

## Main experiment

Both filters use the same observation panels, scoring rule and numerical budget. Particle weights are updated using panels of up to 160 quotes (q160). One-step-ahead predictive performance is evaluated on a common panel of up to 300 quotes (q300), before the current panel is assimilated.

| Setting | Baseline |
| --- | --- |
| Evaluation sample | Four non-overlapping windows of 400 timestamps each |
| Paired seeds | 123, 456, 789, 101112, 131415 |
| Particles | 300 |
| MC paths for predictive pricing, on both q160 and q300 | 512 |
| MC paths for post-update filtered repricing | 1024 |
| Pricing grid | Approx. 2 days, maximum 80 steps |
| SABR elasticity (beta) | 0.7 |
| Rough specification | H = 0.20, L = 8 |
| Extra volatility-level random walks | Disabled in both filters |
| Initial spread of rough base volatility (log U) | 0 |
| Observation score | Bid–ask interval distance, mark fallback, equal-expiry weighting; BTC premiums |

### Window indexing

The four thesis windows are built into the runner. CSV bounds use one-based, inclusive timestamp positions; the filter engines use zero-based indices.

| Window label | CSV timestamps, inclusive | Internal indices, inclusive |
| --- | --- | --- |
| `w1_400` | 1–400 | 0–399 |
| `w401_800` | 401–800 | 400–799 |
| `w801_1200` | 801–1200 | 800–1199 |
| `w1201_1600` | 1201–1600 | 1200–1599 |

Use the built-in windows for the standard reproduction commands below. Custom CSV configurations supplied through `--config` require a separate `--output-root`, even if their bounds match the baseline. This protects the baseline output folders. Analyses of custom runs also require matching notebook path and window settings.

### Run the baseline

Generate the command plan for all **40 runs** (four windows × five seeds × two models) without executing them:

```bash
python scripts/run_rolling_windows.py
```

With the data in place, execute the main comparison:

```bash
python scripts/run_rolling_windows.py --execute
```

To run both models for one paired seed across all four windows, execute:

```bash
python scripts/run_rolling_windows.py --execute --seeds 123
```

This reduced selection still contains eight runs. Generate the complete five-seed baseline before reproducing the main analysis tables.

Runs are sequential, and completed runs are skipped unless `--force` is supplied. The runner writes its command plan, execution manifest and logs under `outputs/_q160_eval300_runner/`.

Baseline model outputs are written under `outputs/common_eval_q160_eval300/` for the first window and `outputs/nonoverlap_q160_eval300/` for the remaining windows. The historical folder names are retained to match the analysis notebooks.

## Analysis notebooks

Run the notebooks from the repository root or the `notebooks/` directory, using the project environment.

| Notebook | Analysis and inputs |
| --- | --- |
| [chapter2_btc_data_descriptive_plots.ipynb](notebooks/chapter2_btc_data_descriptive_plots.ipynb) | Data and panel diagnostics from the raw CSV. |
| [nonoverlapping_window_analysis.ipynb](notebooks/nonoverlapping_window_analysis.ipynb) | Four-window predictive scores, paired inference, quote audit, RMSE and MAE from the baseline outputs. |
| [predictive_uncertainty_calibration.ipynb](notebooks/predictive_uncertainty_calibration.ipynb) | Predictive interval coverage, width, interval score and moneyness diagnostics from the baseline outputs. |
| [particle_stability_numerical_behaviour.ipynb](notebooks/particle_stability_numerical_behaviour.ipynb) | ESS, tempering, quote workload and runtime diagnostics from the baseline outputs. |
| [selected_window_surface_diagnostics.ipynb](notebooks/selected_window_surface_diagnostics.ipynb) | Candidate-driver screening, focused joint regressions, lead–lag analysis and ATM diagnostic plots. Reads the exported non-overlapping comparison tables and q300 observation panels. |
| [rough_kernel_lift_diagnostics.ipynb](notebooks/rough_kernel_lift_diagnostics.ipynb) | Kernel approximation, lift-dimension and Hurst diagnostics; independent of the market-data experiments. |
| [robustness_q160_eval300_analysis.ipynb](notebooks/robustness_q160_eval300_analysis.ipynb) | Particle-count, lift-dimension, Hurst, MC-budget and pricing-grid checks, including an optional runner for missing experiments and controlled timing benchmarks. |

After generating the baseline outputs, run `nonoverlapping_window_analysis.ipynb` before `selected_window_surface_diagnostics.ipynb`. The calibration and particle-stability notebooks also use the baseline outputs. The data-description and kernel-diagnostic notebooks can be run independently of the filter experiments.

Some analyses reuse cached CSV tables. Regenerate the relevant comparison and calibration caches when changing the input data or experiment settings.

## Robustness checks

The robustness notebook uses paired seeds **123, 456 and 789**. Particle-count, lift-dimension, Hurst and MC-budget comparisons cover all four main windows. The pricing-grid comparison uses the same three seeds in the first window, indices **0–399**.

| Check | Alternative settings |
| --- | --- |
| Particle count | N = 500 |
| Rough lift dimension | L = 16 and 24 |
| Hurst parameter | H = 0.10 and 0.30, compared with H = 0.20 |
| MC budget | 1024 predictive paths / 2048 post-update repricing paths |
| Pricing grid | Approx. 1 day / max. 160 steps and 0.5 day / max. 240 steps, compared with 2 days / max. 80 steps |

The Hurst analysis computes HAC standard errors and confidence intervals directly from paired, seed-averaged timestamp score differences. It does not require a separate precomputed inference CSV.

### Generate missing robustness outputs

Use the **Optional experiment and timing runner** cell in `robustness_q160_eval300_analysis.ipynb`. Its two switches default to `False`:

```python
RUN_MISSING_EXPERIMENTS = False
RUN_TIMING_BENCHMARK = False
```

Set `RUN_MISSING_EXPERIMENTS = True` to generate missing experiments in the folder layout expected by the notebook. Set `RUN_TIMING_BENCHMARK = True` when controlled timing runs are also required. Choose these settings before running the notebook from the top. The jobs can be computationally expensive.

When both switches are `False`, the notebook reads existing outputs and stops with an error if required experiment files are missing. Baseline runs are read from their usual folders; additional robustness runs are stored under `outputs/robustness_q160_eval300_expanded/`. The notebook exports its combined tables and figures under `outputs/robustness_q160_eval300_expanded/_analysis/combined/`.

For other numerical experiments, the command-line runner supports custom settings with a separate `--output-root`. Those custom directories must be matched explicitly in the analysis configuration; the notebook's optional runner supplies the layout for the built-in robustness suite.

### Controlled runtime benchmarks

Robustness runtime comparisons use separate, sequential **seed-123** runs in the first 400-timestamp window. Run these on the same machine without concurrent experiments. They are stored under `outputs/timing_benchmark/`, mirroring the relative experiment paths under `outputs/`.

Existing controlled benchmark folders can be placed in that mirrored layout. Missing benchmark timings appear as `NaN`; predictive results can still be analysed when their required experiment outputs are available. Runtime figures depend on hardware and execution conditions.

## Reproducibility

Reproducing the empirical tables requires the original snapshots, the relevant completed experiment outputs, matched numerical settings and seeds, and a compatible Python environment. Dependency versions are currently unpinned; retain a record of the environment used for a reproduction.

The notebooks export tables and figures from local experiment outputs. Rerun the analyses after changing data, settings or analysis code, and compare the regenerated results with the thesis before reporting exact numerical agreement. The full empirical experiment suite is computationally intensive.
