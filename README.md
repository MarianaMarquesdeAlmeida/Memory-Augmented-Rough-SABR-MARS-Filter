# Memory-Augmented Rough-SABR (MARS) Filter

Code and analysis notebooks for the MSc Mathematics and Finance thesis *Stochastic Filtering of BTC Option Surfaces* (Mariana Marques de Almeida, Imperial College London).

The project compares a Markovian SABR particle filter with a memory-augmented rough-SABR particle filter for sequential prediction of Deribit BTC option panels. The rough model carries a finite-dimensional Markovian lift of the fractional volatility driver within each particle.

## Repository structure

| Path | Description |
| --- | --- |
| `src/normal_sabr_pf_common_eval.py` | Markovian SABR benchmark. |
| `src/rough_sabr_pf_common_eval.py` | Memory-augmented rough-SABR filter. |
| `scripts/run_rolling_windows.py` | Batch runner for the main paired experiments. |
| `configs/rolling_windows.csv` | Optional window configuration (the runner has built-in thesis windows). |
| `notebooks/` | Empirical analysis and numerical diagnostics. |
| `requirements.txt` | Python dependencies. |

## Setup and data

From the repository root, create a virtual environment and install the dependencies:

```bash
python -m venv .venv
```

Activate it with `source .venv/bin/activate` (Linux/macOS) or `.\.venv\Scripts\Activate.ps1` (Windows PowerShell), then run:

```bash
python -m pip install -r requirements.txt
```

The empirical study uses Deribit BTC option snapshots collected from 26 May to 1 June 2026. The original CSV is stored with Git LFS. With Git LFS installed, run `git lfs pull` from the repository root to download the dataset to this path.

```text
data/raw/btc_options_snapshots_5d.csv
```

An alternative location can be passed to the runner using `--raw-csv`. Generated outputs are excluded from version control. The notebooks require the corresponding data or generated experiment outputs to be rerun.

## Main experiment

Both filters use the same observation panels, scoring rule and numerical budget. Particle weights are updated using panels of up to 160 quotes (q160). One-step-ahead predictive performance is evaluated on a common panel of up to 300 quotes (q300), before the current panel is assimilated.

| Setting | Baseline |
| --- | --- |
| Evaluation windows (zero-based, inclusive) | 0–399, 400–799, 800–1199, 1200–1599 |
| Paired seeds | 123, 456, 789, 101112, 131415 |
| Particles | 300 |
| MC paths (predictive / filtered repricing) | 512 / 1024 |
| Pricing grid | Approx. 2 days, maximum 80 steps |
| SABR elasticity (beta) | 0.7 |
| Rough specification | H = 0.20, L = 8 |
| Extra volatility-level random walks | Disabled in both filters |
| Initial spread of rough base volatility (log U) | 0 |
| Observation score | Bid–ask interval distance, mark fallback, equal-expiry weighting; BTC premiums |

Generate the command plan for all 40 runs without executing them:

```bash
python scripts/run_rolling_windows.py
```

With the original data in place, execute the main comparison:

```bash
python scripts/run_rolling_windows.py --execute
```

To run both models for just one paired seed:

```bash
python scripts/run_rolling_windows.py --execute --seeds 123
```

Runs are sequential, and completed runs are skipped unless `--force` is supplied. Baseline outputs are written under `outputs/common_eval_q160_eval300/` and `outputs/nonoverlap_q160_eval300/`, using the directory names expected by the main analysis notebooks.

## Analysis notebooks

| Notebook | Analysis |
| --- | --- |
| `chapter2_btc_data_descriptive_plots.ipynb` | Data and panel diagnostics. |
| `nonoverlapping_window_analysis.ipynb` | Four-window predictive scores, quote audit, RMSE and MAE. |
| `predictive_likelihood.ipynb` | Predictive score comparison. |
| `predictive_uncertainty_calibration.ipynb` | Interval coverage, width, interval score and moneyness diagnostics. |
| `filtered_state_summaries.ipynb` | Filtered latent states. |
| `particle_stability_numerical_behaviour.ipynb` | ESS, tempering and runtime diagnostics. |
| `selected_window_surface_diagnostics.ipynb` | Surface deterioration and lead–lag analysis. |
| `rough_kernel_lift_diagnostics.ipynb` | Kernel approximation and lift diagnostics. |
| `robustness_q160_eval300_analysis.ipynb` | Particle count, lift dimension, Hurst parameter, MC budget and pricing-grid checks. |

After the baseline runs, execute `nonoverlapping_window_analysis.ipynb` before `selected_window_surface_diagnostics.ipynb`, which reads its exported comparison tables.

## Robustness and reproducibility

The thesis considers N = 500, L = 16 and 24, H = 0.10 and 0.30, MC budgets of 1024/2048, and finer pricing grids. The runner supports these numerical settings; use a separate `--output-root` for non-baseline experiments. For example:

```bash
python scripts/run_rolling_windows.py --execute --seeds 123 456 789 --n-particles 500 --output-root outputs/N500_test
```

The baseline runner does not generate the full robustness or controlled timing benchmarks. The robustness notebook expects additional experiment outputs in its original folder layout; the example above writes to a separate layout. Its current pricing-grid analysis uses seed 123, rather than the three-seed comparison reported in the final thesis. The saved runtime diagnostics also require reconciliation with the final sequential timing benchmark.

Exact numerical reproduction requires the original market snapshots, matched settings and seeds, and a compatible Python environment. Dependency versions are not currently pinned. Runtime measurements depend on hardware and execution conditions.
