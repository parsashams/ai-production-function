"""
exploration.py — Interactive exploration for VS Code.

Run cells with Shift+Enter in VS Code's interactive Python window.
Requires: Python extension + Jupyter extension for VS Code.
"""

# %% Setup
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm

from utils import load_analysis_dataset, add_regression_variables, fit_model

df = add_regression_variables(load_analysis_dataset())
print(f"Loaded {len(df)} models")
df[["model", "date", "log_compute", "mmlu", "organization"]].head(20)

# %% Scatter: MMLU vs Compute (core relationship)
fig, ax = plt.subplots(figsize=(10, 7))
sns.scatterplot(data=df, x="log_compute", y="mmlu", hue="organization", s=100, ax=ax)
for _, row in df.iterrows():
    ax.annotate(row["model"], (row["log_compute"], row["mmlu"]), fontsize=6, alpha=0.7)
ax.set_xlabel("log₁₀(Training Compute, FLOP)")
ax.set_ylabel("MMLU")
ax.set_title("Does More Compute = Better Performance?")
plt.tight_layout()
plt.show()

# %% Fit M2 (robust baseline) and inspect
m2 = fit_model(df, "mmlu", ["log_compute_c", "log_algo_c"])
print(m2.summary())

# %% Fit M4 (interaction) and compare
m4 = fit_model(df, "mmlu", ["log_compute_c", "log_algo_c", "compute_x_algo_c"])
print(m4.summary())

# %% Outlier analysis: which models drive the interaction?
influence = m4.get_influence()
cooks = influence.cooks_distance[0]
df_diag = df[["model", "log_compute", "mmlu"]].copy()
df_diag["cooks_d"] = cooks
df_diag["residual"] = m4.resid
print(df_diag.sort_values("cooks_d", ascending=False).head(10))

# %% Drop the most influential point and re-fit
top_outlier = df_diag.sort_values("cooks_d", ascending=False).iloc[0]["model"]
print(f"\nDropping: {top_outlier}")
df_sub = df[df["model"] != top_outlier].copy()
for col in ["log_compute", "log_algo"]:
    df_sub[f"{col}_c"] = df_sub[col] - df_sub[col].mean()
df_sub["compute_x_algo_c"] = df_sub["log_compute_c"] * df_sub["log_algo_c"]
m4_sub = fit_model(df_sub, "mmlu", ["log_compute_c", "log_algo_c", "compute_x_algo_c"])
print(f"\nInteraction p-value: {m4.pvalues['compute_x_algo_c']:.4f} → {m4_sub.pvalues['compute_x_algo_c']:.4f}")
print(f"R²: {m4.rsquared:.4f} → {m4_sub.rsquared:.4f}")

# %% Time-varying coefficients (H3 test)
# Estimate compute elasticity in rolling windows
results = []
window = 12  # models
for start in range(0, len(df) - window + 1):
    chunk = df.iloc[start : start + window].copy()
    for col in ["log_compute", "log_algo"]:
        chunk[f"{col}_c"] = chunk[col] - chunk[col].mean()
    try:
        m = fit_model(chunk, "mmlu", ["log_compute_c"])
        results.append({
            "center_date": chunk["date"].median(),
            "compute_coef": m.params["log_compute_c"],
            "compute_pval": m.pvalues["log_compute_c"],
            "r2": m.rsquared,
        })
    except Exception:
        pass

if results:
    rdf = pd.DataFrame(results)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(rdf["center_date"], rdf["compute_coef"], "o-", color="steelblue")
    ax.fill_between(rdf["center_date"], 0, rdf["compute_coef"], alpha=0.1)
    ax.set_xlabel("Window Center Date")
    ax.set_ylabel("Compute Elasticity (β₁)")
    ax.set_title(f"Is Compute Elasticity Declining? (rolling {window}-model window)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# %% Your turn: expand the MMLU lookup and re-run!
# Edit src/01_download_data.py → mmlu_lookup dict
# Then: python src/01_download_data.py && python src/02_run_analysis.py
