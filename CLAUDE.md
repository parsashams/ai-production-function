# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Does

Econometric analysis testing whether algorithmic progress in AI is **scale-dependent** — i.e., whether algorithmic innovations deliver larger MMLU benchmark gains when paired with more training compute. The primary test is an interaction term (`Compute × Algo`) in an OLS regression (Hypothesis H1).

## Commands

```bash
# Setup (one-time)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Step 1: Download Epoch AI data and build analysis dataset
python src/01_download_data.py

# Step 2: Run the full regression pipeline
python src/02_run_analysis.py
# Results → output/regression_results.txt, output/regression_results.png, output/coefficients.csv

# Interactive exploration (VS Code Jupyter cells)
# Open notebooks/exploration.py and run cells with Shift+Enter
```

## Data Flow

```
Epoch AI CSV (3,500+ models)
  → 01_download_data.py
      clean_epoch_data()       # filter to language models with compute estimates
      add_benchmark_scores()   # join against mmlu_lookup dict (manual curation)
  → data/epoch_language_models.csv   (all language models with compute)
  → data/analysis_dataset.csv        (subset with compute + MMLU scores)
  → 02_run_analysis.py
      add_regression_variables()     # log transforms, centering, interaction term
      fit_model() × 4                # M1–M4 nested OLS specifications
  → output/
```

## Architecture

- **`src/utils.py`** — shared utilities: path constants (`DATA_DIR`, `OUTPUT_DIR`), `load_analysis_dataset()`, `add_regression_variables()`, `fit_model()`, `loo_cv_rmse()`. Do not modify unless there's a bug.
- **`src/01_download_data.py`** — downloads Epoch AI CSV with fallback to a curated 33-model dataset; the key bottleneck is `mmlu_lookup` in `add_benchmark_scores()` — expanding this dict is the primary way to increase N.
- **`src/02_run_analysis.py`** — fits four nested OLS models (M1–M4), runs LOO-CV, VIF, Cook's D, outlier sensitivity, and writes tables + plots.
- **`notebooks/exploration.py`** — interactive VS Code Jupyter cells for ad-hoc exploration; imports from `src/utils.py`.

## Regression Variables

All regression inputs are **mean-centered** (suffix `_c`) to reduce multicollinearity in the interaction term. Never un-center them.

| Variable | Meaning |
|---|---|
| `log_compute_c` | log₁₀(training FLOP), centered |
| `log_algo_c` | log(years since 2012), centered |
| `compute_x_algo_c` | Centered interaction term (H1 test) |
| `post_chinchilla` | Regime indicator (≥ 2022-03-01) |

Model specs (M1–M4) are defined in `MODEL_SPECS` at the top of `02_run_analysis.py`.

## Key Caveats

- **GPT-2 is a chronic leverage point** (Cook's D was 19.8 in prior runs). Table 5 (outlier sensitivity) is the critical diagnostic — check whether the H1 interaction survives dropping it.
- **N < 50 is insufficient** for definitive conclusions. The LOO-CV ratio for M4 should be < 1.5; anything higher indicates overfitting.
- **M5 (organization fixed effects)** is not implemented in the current `MODEL_SPECS` but may be viable if N > 60 — add it as a new entry there.
- The `data/` directory is gitignored. Run `01_download_data.py` to populate it; the script caches the raw CSV at `data/all_ai_models_raw.csv` and skips re-downloading if it exists.

## Expanding Coverage

To increase N (the most impactful improvement), add 5-shot MMLU scores to the `mmlu_lookup` dict in `src/01_download_data.py → add_benchmark_scores()`. Use scores from papers or the Open LLM Leaderboard. Priority gaps: PaLM 2, Gemini variants, Claude variants, Baichuan, StableLM, RedPajama. After editing, re-run both scripts.
