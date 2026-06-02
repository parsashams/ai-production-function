#!/usr/bin/env python3
"""
02_run_analysis.py — Full regression pipeline for the AI production function.

Estimates 4 nested OLS models, runs diagnostics (LOO-CV, VIF, Cook's D,
outlier sensitivity), and writes results to output/.

Usage:
    python src/02_run_analysis.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats as sp_stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent))
from utils import (
    OUTPUT_DIR,
    ensure_dirs,
    load_analysis_dataset,
    add_regression_variables,
    fit_model,
    loo_cv_rmse,
    format_coef,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
Y_COL = "mmlu"
BENCHMARK_LABEL = "MMLU"

MODEL_SPECS = {
    "M1": {
        "label": "Baseline (compute only)",
        "x_cols": ["log_compute_c"],
    },
    "M2": {
        "label": "+ Algorithmic vintage",
        "x_cols": ["log_compute_c", "log_algo_c"],
    },
    "M3": {
        "label": "+ Chinchilla regime",
        "x_cols": ["log_compute_c", "log_algo_c", "post_chinchilla"],
    },
    "M4": {
        "label": "+ Compute × Algo interaction (H1)",
        "x_cols": ["log_compute_c", "log_algo_c", "compute_x_algo_c"],
    },
}

VAR_LABELS = {
    "const": "Intercept",
    "log_compute_c": "log₁₀(Compute) [c]",
    "log_algo_c": "log(Algo Vintage) [c]",
    "post_chinchilla": "Post-Chinchilla",
    "compute_x_algo_c": "Compute × Algo [c]",
}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ensure_dirs()
    out_lines = []

    def log(msg=""):
        print(msg)
        out_lines.append(msg)

    # ---- Load data ----
    df_raw = load_analysis_dataset()
    df = add_regression_variables(df_raw)
    n = len(df)

    # ---- Build org fixed effects (M5) ----
    ORG_MIN_COUNT = 3  # orgs with fewer models collapse into "Other"
    org_counts = df["organization"].value_counts()
    major_orgs = org_counts[org_counts >= ORG_MIN_COUNT].index.tolist()
    df["org_fe"] = df["organization"].where(df["organization"].isin(major_orgs), "Other")
    org_dummies = pd.get_dummies(df["org_fe"], prefix="org").astype(float)
    org_dummies = org_dummies.drop(columns=["org_Other"])  # "Other" is reference category
    org_fe_cols = list(org_dummies.columns)
    df = pd.concat([df, org_dummies], axis=1)

    MODEL_SPECS["M5"] = {
        "label": f"+ Org FEs ({len(org_fe_cols)} dummies)",
        "x_cols": ["log_compute_c", "log_algo_c", "compute_x_algo_c"] + org_fe_cols,
    }

    log("=" * 72)
    log("AI PRODUCTION FUNCTION — REGRESSION RESULTS")
    log("=" * 72)
    log(f"Observations (N):      {n}")
    log(f"Dependent variable:    {BENCHMARK_LABEL}")
    log(f"Date range:            {df['date'].min():%Y-%m} – {df['date'].max():%Y-%m}")
    log(f"Compute range:         {df['training_compute_flop'].min():.1e} – {df['training_compute_flop'].max():.1e} FLOP")
    log(f"Organizations:         {df['organization'].nunique()}")
    log(f"Variables centered:    Yes (mean-subtracted to reduce VIF)")
    log(f"Org FE groups:         {len(major_orgs)} named + Other (ref) [{ORG_MIN_COUNT}+ models threshold]")
    log()

    # ---- Fit models ----
    fits = {}
    for key, spec in MODEL_SPECS.items():
        fits[key] = fit_model(df, Y_COL, spec["x_cols"])

    # ---- Regression table ----
    log("=" * 72)
    log("TABLE 1: OLS REGRESSION RESULTS")
    log("=" * 72)
    log()

    col_width = 12
    header = f"{'Variable':<28}" + "".join(
        f"{k:>{col_width}}" for k in MODEL_SPECS
    )
    log(header)
    log("-" * (28 + col_width * len(MODEL_SPECS)))

    # Structural vars only — org FE dummies printed as a summary row
    all_vars = [
        v for v in dict.fromkeys(
            v for spec in MODEL_SPECS.values() for v in ["const"] + spec["x_cols"]
        )
        if v not in org_fe_cols
    ]

    for var in all_vars:
        label = VAR_LABELS.get(var, var)
        coef_parts = []
        se_parts = []
        for key in MODEL_SPECS:
            m = fits[key]
            if var in m.params.index:
                c_str, s_str = format_coef(m.params[var], m.bse[var], m.pvalues[var])
                coef_parts.append(f"{c_str:>{col_width}}")
                se_parts.append(f"{s_str:>{col_width}}")
            else:
                coef_parts.append(f"{'—':>{col_width}}")
                se_parts.append(f"{'':>{col_width}}")
        log(f"{label:<28}" + "".join(coef_parts))
        log(f"{'':28}" + "".join(se_parts))

    # Org FE summary row
    fe_row = f"{'Org FEs':<28}"
    for key in MODEL_SPECS:
        cell = f"YES ({len(org_fe_cols)})" if key == "M5" else "—"
        fe_row += f"{cell:>{col_width}}"
    log(fe_row)
    log()

    log("-" * (28 + col_width * len(MODEL_SPECS)))

    # Fit statistics
    stat_rows = [
        ("N", lambda m: f"{m.nobs:.0f}"),
        ("k (params)", lambda m: f"{m.df_model + 1:.0f}"),
        ("R²", lambda m: f"{m.rsquared:.4f}"),
        ("Adjusted R²", lambda m: f"{m.rsquared_adj:.4f}"),
        ("AIC", lambda m: f"{m.aic:.1f}"),
        ("BIC", lambda m: f"{m.bic:.1f}"),
        ("F-statistic", lambda m: f"{m.fvalue:.2f}"),
        ("Prob(F)", lambda m: f"{m.f_pvalue:.6f}"),
    ]
    for label, fn in stat_rows:
        row = f"{label:<28}" + "".join(
            f"{fn(fits[k]):>{col_width}}" for k in MODEL_SPECS
        )
        log(row)

    log()
    log("*** p<0.01  ** p<0.05  * p<0.10")
    log("Standard errors in parentheses. Variables centered at sample mean.")
    log()

    # ---- LOO Cross-Validation ----
    log("=" * 72)
    log("TABLE 2: LEAVE-ONE-OUT CROSS-VALIDATION")
    log("=" * 72)
    log()
    log(f"{'Model':<40} {'In-sample':>10} {'LOO':>10} {'Ratio':>8} {'Folds':>6}")
    log("-" * 74)

    for key, spec in MODEL_SPECS.items():
        m = fits[key]
        in_rmse = np.sqrt(np.mean(m.resid ** 2))
        loo_rmse_val, folds = loo_cv_rmse(df, Y_COL, spec["x_cols"])
        ratio = loo_rmse_val / in_rmse if (in_rmse > 0 and not np.isnan(loo_rmse_val)) else np.nan
        flag = "⚠ OVERFIT" if (not np.isnan(ratio) and ratio > 1.5) else "OK" if not np.isnan(ratio) else "FAILED"
        loo_str = f"{loo_rmse_val:.2f}" if not np.isnan(loo_rmse_val) else "N/A"
        ratio_str = f"{ratio:.2f}" if not np.isnan(ratio) else "N/A"
        log(f"{key}: {spec['label']:<36} {in_rmse:>10.2f} {loo_str:>10} {ratio_str:>8} {folds:>5}/{n}")

    log()
    log("Ratio > 1.5 suggests overfitting. ~1.0 = good generalization.")
    log()

    # ---- Multicollinearity diagnostics ----
    log("=" * 72)
    log("TABLE 3: VARIANCE INFLATION FACTORS (M4, centered)")
    log("=" * 72)
    log()

    x_cols_m4 = MODEL_SPECS["M4"]["x_cols"]
    X_vif = df[x_cols_m4].values
    log(f"{'Variable':<28} {'VIF':>8} {'Status':>10}")
    log("-" * 46)
    for i, col in enumerate(x_cols_m4):
        vif = variance_inflation_factor(X_vif, i)
        status = "OK" if vif < 10 else "⚠ HIGH"
        log(f"{VAR_LABELS.get(col, col):<28} {vif:>8.1f} {status:>10}")
    log()

    # ---- Cook's Distance ----
    log("=" * 72)
    log("TABLE 4: INFLUENTIAL OBSERVATIONS (Cook's D, M4)")
    log("=" * 72)
    log()

    m4 = fits["M4"]
    influence = m4.get_influence()
    cooks = influence.cooks_distance[0]
    threshold = 4 / n

    log(f"Threshold (4/N): {threshold:.3f}")
    log()
    log(f"{'Model':<30} {'Cook D':>8} {'log₁₀C':>8} {BENCHMARK_LABEL:>8} {'Flag':>10}")
    log("-" * 64)
    for i, (_, row) in enumerate(df.iterrows()):
        flag = "⚠ INFLNTL" if cooks[i] > threshold else ""
        if cooks[i] > threshold or cooks[i] == cooks.max():
            log(
                f"{row['model']:<30} {cooks[i]:>8.3f} "
                f"{row['log_compute']:>8.1f} {row[Y_COL]:>8.1f} {flag:>10}"
            )
    log()

    # ---- Outlier sensitivity ----
    log("=" * 72)
    log("TABLE 5: OUTLIER SENSITIVITY (M4 interaction term)")
    log("=" * 72)
    log()

    top_influential = df.iloc[np.argsort(cooks)[-3:]]["model"].tolist()
    log(f"{'Dropped':<30} {'Coef':>8} {'SE':>8} {'p-val':>8} {'R²':>8} {'N':>4}")
    log("-" * 66)

    # Full sample
    log(
        f"{'None (full sample)':<30} {m4.params['compute_x_algo_c']:>8.2f} "
        f"{m4.bse['compute_x_algo_c']:>8.2f} {m4.pvalues['compute_x_algo_c']:>8.4f} "
        f"{m4.rsquared:>8.4f} {int(m4.nobs):>4}"
    )

    # Drop each influential obs
    for drop_model in top_influential:
        df_sub = df[df["model"] != drop_model].copy()
        # Re-center after dropping
        for col in ["log_compute", "log_algo"]:
            df_sub[f"{col}_c"] = df_sub[col] - df_sub[col].mean()
        df_sub["compute_x_algo_c"] = df_sub["log_compute_c"] * df_sub["log_algo_c"]

        m_sub = fit_model(df_sub, Y_COL, x_cols_m4)
        log(
            f"{drop_model:<30} {m_sub.params['compute_x_algo_c']:>8.2f} "
            f"{m_sub.bse['compute_x_algo_c']:>8.2f} {m_sub.pvalues['compute_x_algo_c']:>8.4f} "
            f"{m_sub.rsquared:>8.4f} {int(m_sub.nobs):>4}"
        )

    log()

    # ---- M5 org fixed effects table ----
    log("=" * 72)
    log("TABLE 6: M5 ORGANIZATION FIXED EFFECTS (ref = Other)")
    log("=" * 72)
    log()
    log(f"{'Organization':<40} {'Coef':>8} {'SE':>8} {'p-val':>8}")
    log("-" * 64)
    m5 = fits["M5"]
    for col in org_fe_cols:
        org_label = col.replace("org_", "")
        c_str, s_str = format_coef(m5.params[col], m5.bse[col], m5.pvalues[col])
        log(f"{org_label:<40} {c_str:>8} {s_str:>8}")
    log()
    log(f"M5 structural coefficients (with org FEs controlled):")
    for var in ["log_compute_c", "log_algo_c", "compute_x_algo_c"]:
        label = VAR_LABELS.get(var, var)
        c_str, s_str = format_coef(m5.params[var], m5.bse[var], m5.pvalues[var])
        log(f"  {label:<38} {c_str:>8} {s_str:>8}")
    log()

    # ---- TABLE 7: Logit-transformed MMLU ----
    log("=" * 72)
    log("TABLE 7: LOGIT-TRANSFORMED MMLU — FUNCTIONAL FORM CHECK")
    log("=" * 72)
    log()
    log("MMLU is bounded [0,1]. A pure left-shift of an S-curve over time can")
    log("produce a spurious positive interaction in a linear-in-log-compute spec.")
    log("logit(MMLU/100) linearises the bounded response; if the interaction")
    log("survives it is not purely a functional-form artifact.")
    log()

    eps = 1e-4
    p_vals = np.clip(df[Y_COL].values / 100.0, eps, 1 - eps)
    df["logit_mmlu"] = np.log(p_vals / (1 - p_vals))

    logit_specs = {
        "M2-logit": ["log_compute_c", "log_algo_c"],
        "M4-logit": ["log_compute_c", "log_algo_c", "compute_x_algo_c"],
    }
    fits_logit = {k: fit_model(df, "logit_mmlu", v) for k, v in logit_specs.items()}

    m2l = fits_logit["M2-logit"]
    m4l = fits_logit["M4-logit"]
    coef_l = m4l.params["compute_x_algo_c"]
    se_l   = m4l.bse["compute_x_algo_c"]
    p_l    = m4l.pvalues["compute_x_algo_c"]

    log(f"{'Model':<22} {'C×A Coef':>10} {'SE':>8} {'p-val':>8} {'AdjR²':>8}")
    log("-" * 58)
    log(f"{'M2-logit (no int.)':<22} {'—':>10} {'—':>8} {'—':>8} {m2l.rsquared_adj:>8.4f}")
    log(f"{'M4-logit (+ C×A)':<22} {coef_l:>10.4f} {se_l:>8.4f} {p_l:>8.4f} {m4l.rsquared_adj:>8.4f}")
    log()
    log(f"For comparison — OLS M4:  C×A = {m4.params['compute_x_algo_c']:.4f}  (p={m4.pvalues['compute_x_algo_c']:.4f})")
    log(f"Logit M4:                 C×A = {coef_l:.4f}  (p={p_l:.4f})")
    log()

    # Compute marginal effect of interaction at mean vintage in logit space
    # ∂logit(Y)/∂logC = β_C + β_CA·logA_c  — at mean (=0), = β_C
    beta_C_logit = m4l.params["log_compute_c"]
    beta_CA_logit = m4l.params["compute_x_algo_c"]
    log(f"Logit M4 structural coefficients:")
    for var in ["log_compute_c", "log_algo_c", "compute_x_algo_c"]:
        c_str, s_str = format_coef(m4l.params[var], m4l.bse[var], m4l.pvalues[var])
        log(f"  {VAR_LABELS.get(var,var):<38} {c_str:>8} {s_str:>8}")
    log()

    if p_l < 0.01:
        log("VERDICT: Interaction survives logit at p<0.01 — not purely a functional-form artifact.")
    elif p_l < 0.05:
        log("VERDICT: Interaction survives logit at p<0.05 — weakly robust to functional form.")
    else:
        log("VERDICT: Interaction does NOT survive logit — likely driven by S-curve curvature.")
    log()

    # ---- Residual normality ----
    _, p_shapiro = sp_stats.shapiro(m4.resid)
    log(f"Shapiro-Wilk normality test on M4 residuals: p = {p_shapiro:.4f}")
    if p_shapiro > 0.05:
        log("  → Cannot reject normality (OK)")
    else:
        log("  → Residuals may not be normal (OLS robust to mild violations)")
    log()

    # ---- Summary ----
    log("=" * 72)
    log("INTERPRETATION & NEXT STEPS")
    log("=" * 72)
    log()

    m2 = fits["M2"]
    log(f"1. COMPUTE + ALGORITHMIC VINTAGE (M2) explains {m2.rsquared*100:.0f}% of")
    log(f"   {BENCHMARK_LABEL} variance (adj R² = {m2.rsquared_adj:.3f}). This is the robust baseline.")
    log()
    log(f"2. The INTERACTION TERM (M4) has p = {m4.pvalues['compute_x_algo_c']:.4f}.")

    # Check sensitivity
    survives = all(
        fit_model(
            (lambda d: d.assign(
                log_compute_c=d["log_compute"] - d["log_compute"].mean(),
                log_algo_c=d["log_algo"] - d["log_algo"].mean(),
            ).assign(compute_x_algo_c=lambda x: x["log_compute_c"] * x["log_algo_c"]))(
                df[df["model"] != m]
            ),
            Y_COL,
            x_cols_m4,
        ).pvalues["compute_x_algo_c"]
        < 0.05
        for m in top_influential
    )

    if survives:
        log("   It SURVIVES dropping all top influential observations → robust finding.")
    else:
        log("   ⚠ It does NOT survive dropping influential observations → FRAGILE.")
        log("   The scale-dependence hypothesis is unresolved at this sample size.")

    log()
    log(f"3. N = {n} is {'adequate' if n > 50 else 'INSUFFICIENT'} for definitive conclusions.")
    if n < 50:
        log("   Priority: expand the MMLU lookup table in 01_download_data.py")
        log("   to cover more models in the Epoch database.")
    log()

    m5 = fits["M5"]
    m5_int_p = m5.pvalues["compute_x_algo_c"]
    m5_int_coef = m5.params["compute_x_algo_c"]
    log(f"4. M5 (+ Org Fixed Effects): adj R² = {m5.rsquared_adj:.3f},  BIC = {m5.bic:.1f}")
    log(f"   Interaction term (H1) in M5: coef = {m5_int_coef:.2f},  p = {m5_int_p:.4f}")
    if m5_int_p < 0.01:
        log("   H1 survives org FEs → scale-dependence is not explained by org identity.")
    elif m5_int_p < 0.05:
        log("   H1 survives org FEs (p<0.05) but is weaker — some confounding by org.")
    else:
        log("   ⚠ H1 does NOT survive org FEs → may be confounded by org identity.")
    log()

    best_bic_key = min(fits, key=lambda k: fits[k].bic)
    log(f"5. BIC selects {best_bic_key} as the preferred specification.")
    log(f"   (BIC penalises M5's {len(org_fe_cols)} extra parameters; prefer M4 unless FEs are theoretically required.)")
    log()

    # ---- Plots ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle(
        f"AI Production Function Analysis (N={n})", fontsize=15, fontweight="bold"
    )

    # Use org_fe groups (≤11 entries) for colour — keeps legend compact
    org_fe_groups = sorted(df["org_fe"].unique())
    palette_fe = sns.color_palette("tab10", len(org_fe_groups))
    org_fe_colors = dict(zip(org_fe_groups, palette_fe))

    # Plot 1: MMLU vs log(Compute)
    ax = axes[0, 0]
    m1_unc = fit_model(df, Y_COL, ["log_compute"])
    for org in org_fe_groups:
        sub = df[df["org_fe"] == org]
        ax.scatter(
            sub["log_compute"], sub[Y_COL],
            label=org, color=org_fe_colors[org], s=55, alpha=0.85,
            edgecolors="none",
        )
    x_line = np.linspace(df["log_compute"].min(), df["log_compute"].max(), 100)
    y_line = m1_unc.params["const"] + m1_unc.params["log_compute"] * x_line
    ax.plot(x_line, y_line, "k--", alpha=0.55, lw=1.5)
    ax.text(
        0.97, 0.05, f"OLS  R²={m1_unc.rsquared:.2f}",
        transform=ax.transAxes, fontsize=8, ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7),
    )
    ax.set_xlabel("log₁₀(Training Compute, FLOP)")
    ax.set_ylabel(BENCHMARK_LABEL)
    ax.set_title("(a) Performance vs. Training Compute")
    ax.legend(
        fontsize=7, loc="lower right", ncol=2,
        framealpha=0.8, handlelength=1.0,
        handletextpad=0.4, columnspacing=0.7, borderpad=0.5,
    )
    ax.grid(True, alpha=0.3)

    # Plot 2: Residuals vs vintage
    ax = axes[0, 1]
    resid = m1_unc.resid
    sc = ax.scatter(
        df["algo_vintage"], resid,
        c=df["log_compute"], cmap="viridis", s=55,
        edgecolors="none", alpha=0.85,
    )
    ax.axhline(0, color="red", ls="--", alpha=0.4)
    ax.set_xlabel("Algorithmic Vintage (years since 2012)")
    ax.set_ylabel("Residual from compute-only model")
    ax.set_title("(b) Compute Residuals vs. Algorithmic Vintage")
    plt.colorbar(sc, ax=ax, label="log₁₀(Compute)")
    ax.grid(True, alpha=0.3)

    # Plot 3: Cook's Distance — no text labels, threshold line only
    ax = axes[1, 0]
    colors_bar = ["tomato" if c > threshold else "steelblue" for c in cooks]
    ax.bar(range(n), cooks, color=colors_bar, alpha=0.75, width=1.0)
    ax.axhline(threshold, color="red", ls="--", lw=1.2, label=f"Threshold 4/N={threshold:.3f}")
    ax.set_xlabel("Observation index")
    ax.set_ylabel("Cook's Distance")
    ax.set_title("(c) Influential Observations (M4)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 4: Model comparison (M1–M5)
    ax = axes[1, 1]
    spec_keys = list(MODEL_SPECS.keys())
    model_labels = spec_keys
    r2_vals = [fits[k].rsquared for k in spec_keys]
    adj_r2_vals = [fits[k].rsquared_adj for k in spec_keys]
    x_pos = np.arange(len(spec_keys))
    w = 0.35
    ax.bar(x_pos - w / 2, r2_vals, w, label="R²", color="steelblue", alpha=0.8)
    ax.bar(x_pos + w / 2, adj_r2_vals, w, label="Adj R²", color="coral", alpha=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(model_labels, fontsize=9)
    ax.set_ylabel("R² / Adjusted R²")
    ax.set_title("(d) Model Fit Comparison")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plot_path = OUTPUT_DIR / "regression_results.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    log(f"Plots saved → {plot_path}")

    # ---- Save text results ----
    txt_path = OUTPUT_DIR / "regression_results.txt"
    txt_path.write_text("\n".join(out_lines))
    log(f"Results saved → {txt_path}")

    # ---- Save coefficients as CSV ----
    coef_rows = []
    for key in MODEL_SPECS:
        m = fits[key]
        for var in m.params.index:
            coef_rows.append(
                {
                    "model": key,
                    "variable": var,
                    "coefficient": m.params[var],
                    "std_error": m.bse[var],
                    "t_stat": m.tvalues[var],
                    "p_value": m.pvalues[var],
                    "ci_lower": m.conf_int().loc[var, 0],
                    "ci_upper": m.conf_int().loc[var, 1],
                }
            )
    coef_df = pd.DataFrame(coef_rows)
    coef_path = OUTPUT_DIR / "coefficients.csv"
    coef_df.to_csv(coef_path, index=False)
    log(f"Coefficients saved → {coef_path}")


if __name__ == "__main__":
    main()
