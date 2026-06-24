"""
Statistical significance testing.

Tests:
  1. Chi-square test: conversion rate treatment vs control
  2. Two-sample t-test: f0 feature distribution treatment vs control
  3. Chi-square test: visit rate treatment vs control
  4. Power analysis: compute observed effect size and power

Outputs:
  - data/stats_results.csv
  - Console report with p-values and significance conclusions
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import chi2_contingency, ttest_ind, chi2

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR     = os.path.join(PROJECT_ROOT, "data")
ALPHA        = 0.05


def chi_square_test(df: pd.DataFrame, outcome_col: str) -> dict:
    """Two-sample chi-square test for binary outcome."""
    treat = df[df.treatment == 1][outcome_col]
    ctrl  = df[df.treatment == 0][outcome_col]

    t_conv   = treat.sum()
    t_noconv = len(treat) - t_conv
    c_conv   = ctrl.sum()
    c_noconv = len(ctrl) - c_conv

    contingency = np.array([[t_conv, t_noconv],
                             [c_conv, c_noconv]])
    chi2_stat, p_val, dof, expected = chi2_contingency(contingency, correction=False)

    treat_rate = t_conv / len(treat)
    ctrl_rate  = c_conv / len(ctrl)
    lift_pp    = (treat_rate - ctrl_rate) * 100
    rel_lift   = lift_pp / (ctrl_rate * 100) * 100 if ctrl_rate else 0

    return {
        "test":           f"chi_square_{outcome_col}",
        "control_rate":   round(ctrl_rate * 100, 4),
        "treatment_rate": round(treat_rate * 100, 4),
        "lift_pp":        round(lift_pp, 4),
        "relative_lift_pct": round(rel_lift, 2),
        "chi2_stat":      round(chi2_stat, 4),
        "dof":            dof,
        "p_value":        round(p_val, 6),
        "significant":    p_val < ALPHA,
        "n_treatment":    len(treat),
        "n_control":      len(ctrl),
    }


def t_test_feature(df: pd.DataFrame, feature: str) -> dict:
    """Welch t-test on continuous feature between treatment/control."""
    treat_vals = df[df.treatment == 1][feature].dropna()
    ctrl_vals  = df[df.treatment == 0][feature].dropna()

    t_stat, p_val = ttest_ind(treat_vals, ctrl_vals, equal_var=False)

    return {
        "test":            f"ttest_{feature}",
        "control_mean":    round(float(ctrl_vals.mean()), 6),
        "treatment_mean":  round(float(treat_vals.mean()), 6),
        "mean_diff":       round(float(treat_vals.mean() - ctrl_vals.mean()), 6),
        "t_stat":          round(float(t_stat), 4),
        "p_value":         round(float(p_val), 6),
        "significant":     p_val < ALPHA,
        "n_treatment":     len(treat_vals),
        "n_control":       len(ctrl_vals),
    }


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h effect size for two proportions."""
    return 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))


def run():
    print("=== Statistical Significance Tests ===\n")

    csv_path = os.path.join(DATA_DIR, "criteo_uplift_sample.csv")
    print(f"Loading data from {csv_path} …")
    df = pd.read_csv(csv_path, usecols=["treatment","exposure","visit","conversion","f0","f1"])
    print(f"Loaded {len(df):,} rows\n")

    results = []

    # --- Test 1: Chi-square on conversion ---
    r1 = chi_square_test(df, "conversion")
    results.append(r1)
    print("1. Chi-Square Test — Conversion Rate")
    print(f"   Control:   {r1['control_rate']:.4f}%")
    print(f"   Treatment: {r1['treatment_rate']:.4f}%")
    print(f"   Lift:      +{r1['lift_pp']:.4f} pp  ({r1['relative_lift_pct']:.2f}% relative)")
    print(f"   chi2={r1['chi2_stat']:.2f}, p={r1['p_value']:.2e}")
    sig = "SIGNIFICANT ✓" if r1["significant"] else "NOT significant"
    print(f"   Result:    {sig} (α={ALPHA})\n")

    # --- Test 2: Chi-square on visit ---
    r2 = chi_square_test(df, "visit")
    results.append(r2)
    print("2. Chi-Square Test — Visit Rate")
    print(f"   Control:   {r2['control_rate']:.4f}%")
    print(f"   Treatment: {r2['treatment_rate']:.4f}%")
    print(f"   Lift:      +{r2['lift_pp']:.4f} pp  ({r2['relative_lift_pct']:.2f}% relative)")
    print(f"   chi2={r2['chi2_stat']:.2f}, p={r2['p_value']:.2e}")
    sig2 = "SIGNIFICANT ✓" if r2["significant"] else "NOT significant"
    print(f"   Result:    {sig2} (α={ALPHA})\n")

    # --- Test 3: T-test on f0 ---
    r3 = t_test_feature(df, "f0")
    results.append(r3)
    print("3. Welch T-Test — Feature f0 (randomisation balance check)")
    print(f"   Control mean:   {r3['control_mean']:.4f}")
    print(f"   Treatment mean: {r3['treatment_mean']:.4f}")
    print(f"   Diff:           {r3['mean_diff']:.6f}")
    print(f"   t={r3['t_stat']:.2f}, p={r3['p_value']:.4f}")
    balance = "IMBALANCED — check randomisation" if r3["significant"] else "BALANCED ✓ (as expected)"
    print(f"   Balance check: {balance}\n")

    # --- Test 4: T-test on f1 ---
    r4 = t_test_feature(df, "f1")
    results.append(r4)
    print("4. Welch T-Test — Feature f1 (randomisation balance check)")
    print(f"   t={r4['t_stat']:.2f}, p={r4['p_value']:.4f}")
    balance4 = "IMBALANCED" if r4["significant"] else "BALANCED ✓"
    print(f"   Balance check: {balance4}\n")

    # --- Effect size ---
    ctrl_rate  = r1["control_rate"] / 100
    treat_rate = r1["treatment_rate"] / 100
    h          = cohens_h(treat_rate, ctrl_rate)
    print(f"5. Cohen's h effect size (conversion): {h:.4f}")
    print(f"   (|h| < 0.2 = small, 0.2-0.5 = medium, > 0.5 = large)\n")

    # --- Save results ---
    out_df = pd.DataFrame(results)
    out_path = os.path.join(DATA_DIR, "stats_results.csv")
    out_df.to_csv(out_path, index=False)
    print(f"Results saved → {out_path}")

    return out_df


if __name__ == "__main__":
    run()
