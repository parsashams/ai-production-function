# Dispatch Prompt: AI Production Function Analysis

## Context

You have a research project in `ai-production-function/` that tests whether algorithmic progress in AI is scale-dependent — i.e., whether algorithmic innovations deliver larger benchmark gains when paired with more training compute. The repo contains a data pipeline and regression analysis framework. It was built in a Claude chat session and needs to be executed and expanded on this machine.

## Tasks (in order)

### 1. Setup
- Create a virtual environment in the project directory and install `requirements.txt`
- Verify Python 3.10+ is available

### 2. Download the full Epoch AI dataset
- Run `python src/01_download_data.py`
- This downloads `https://epoch.ai/data/all_ai_models.csv` (~3,500 models)
- If the download succeeds, verify `data/all_ai_models_raw.csv` exists and has >1000 rows
- If it fails, the script has a fallback with 33 curated models — that's fine for now

### 3. Expand the MMLU benchmark lookup
- Open `src/01_download_data.py` and find the `mmlu_lookup` dictionary in `add_benchmark_scores()`
- This is the bottleneck — the more models with MMLU scores, the better the regressions
- Search the web for published MMLU (5-shot) scores for models in the Epoch database that aren't already in the lookup. Priority targets:
  - Any model from Google/DeepMind (PaLM 2, Gemini variants)
  - Any model from Anthropic (Claude variants — may not have public MMLU)
  - Recent Chinese models (Yi, Qwen, DeepSeek, Baichuan)
  - Smaller open models (MPT, Pythia, RedPajama, StableLM, Phi-2)
- Add them to the lookup dict. Use 5-shot MMLU scores from papers or the Open LLM Leaderboard
- Re-run `python src/01_download_data.py` after adding scores
- Target: get N > 50 in `data/analysis_dataset.csv`

### 4. Run the full analysis
- Run `python src/02_run_analysis.py`
- Check `output/regression_results.txt` for the results
- Key things to look at:
  - **Table 1**: Does the interaction term (Compute × Algo) survive with the larger N?
  - **Table 2**: LOO-CV ratio — is M4's ratio < 1.5 now? (it was 2.03 with N=33, meaning overfit)
  - **Table 5**: Does the interaction survive dropping each influential observation?

### 5. Report findings
- Summarize what changed with the expanded dataset
- If the interaction term is still fragile, say so — the honest answer matters more than a clean result
- If it's now robust, note the coefficient magnitude and what it means practically (e.g., "each doubling of algorithmic vintage increases the marginal return to compute by X MMLU points")

## Important notes
- The project uses mean-centered variables to avoid multicollinearity in the interaction term. Don't un-center them.
- GPT-2 was a massive leverage point (Cook's D = 19.8) in previous runs. Watch for it again.
- M5 (organization fixed effects) was overfit with N=18. It may be viable now with larger N — try it if N > 60.
- All output goes to `output/`. Don't modify `src/utils.py` unless there's a bug.
