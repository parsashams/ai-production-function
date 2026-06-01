# AI Production Function: Testing Scale-Dependent Algorithmic Progress

An econometric analysis of whether algorithmic innovations in AI deliver larger performance gains when paired with more training compute.

## Quick Start

```bash
# 1. Clone or download this repo
# 2. Create environment and install deps
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Download data from Epoch AI + construct dataset
python src/01_download_data.py

# 4. Run the full analysis pipeline
python src/02_run_analysis.py

# 5. Results land in output/
```

## What This Does

Tests five hypotheses about AI model capability as a production function:

| Hypothesis | Question | Test |
|---|---|---|
| H1 (Primary) | Is algorithmic progress scale-dependent? | Interaction term in translog regression |
| H2 | Do discrete regime shifts (Transformer, Chinchilla) dominate? | Regime indicator dummies |
| H3 | Are compute returns diminishing over time? | Rolling-window coefficient estimation |
| H4 | Is training data being exhausted? | Time-varying data elasticity |
| H5 | Is inference compute a substitute for training compute? | Separate input variable (future work) |

## Project Structure

```
ai-production-function/
├── README.md
├── requirements.txt
├── src/
│   ├── 01_download_data.py    # Fetches Epoch AI CSV + builds analysis dataset
│   ├── 02_run_analysis.py     # Full regression pipeline + diagnostics
│   └── utils.py               # Shared helpers
├── data/                      # Auto-populated by 01_download_data.py
├── output/                    # Regression tables, plots, summary
└── notebooks/
    └── exploration.py         # Interactive exploration (run in VS Code)
```

## Data Sources

- **Epoch AI Models Database** (CC-BY): https://epoch.ai/data/all_ai_models.csv
- **Epoch AI Benchmark Database**: https://epoch.ai/benchmarks

## Key Finding (Preliminary, N=18)

Compute and algorithmic vintage together explain ~72% of MMLU variance. The scale-dependence interaction term (H1) showed significance at p=0.003 but was fragile — driven by a single influential observation (GPT-2). The full Epoch dataset (~200+ language models with compute) is needed to resolve this.

## Citation

If you use this framework, cite the underlying research:

- Kaplan et al. (2020), "Scaling Laws for Neural Language Models", arXiv:2001.08361
- Ho et al. (2024), "Algorithmic Progress in Language Models", NeurIPS 2024
- Gundlach et al. (2025), "On the Origin of Algorithmic Progress in AI"
