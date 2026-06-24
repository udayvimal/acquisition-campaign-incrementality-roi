"""
ROI Simulation.

Economics:
  cost_per_impression  = $0.05  (cost to show ad to one user)
  value_per_conversion = $20.00 (revenue from one conversion)

Strategies compared:
  A. Treat Nobody    — spend $0, earn only organic conversions
  B. Treat Everyone  — spend budget on all users
  C. Treat Top Decile (10%) — target users ranked by uplift score

ROI formula:
  Revenue = conversions * value_per_conversion
  Cost    = treated_users * cost_per_impression
  Profit  = Revenue - Cost
  ROI     = (Revenue - Cost) / Cost * 100%
  Incremental ROI = vs. Treat-Nobody baseline

Output:
  data/roi_summary.csv
"""

import os
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR     = os.path.join(PROJECT_ROOT, "data")

COST_PER_IMPRESSION  = 0.05
VALUE_PER_CONVERSION = 20.00


def compute_roi(n_users: int, n_treated: int, conversions: int,
                label: str) -> dict:
    cost    = n_treated * COST_PER_IMPRESSION
    revenue = conversions * VALUE_PER_CONVERSION
    profit  = revenue - cost
    roi     = (profit / cost * 100) if cost > 0 else 0.0
    cpa     = cost / conversions if conversions > 0 else 0.0
    return {
        "strategy":              label,
        "n_users":               n_users,
        "n_treated":             n_treated,
        "treatment_rate_pct":    round(n_treated / n_users * 100, 1),
        "total_conversions":     conversions,
        "conversion_rate_pct":   round(conversions / n_users * 100, 4),
        "total_cost_usd":        round(cost, 2),
        "total_revenue_usd":     round(revenue, 2),
        "profit_usd":            round(profit, 2),
        "roi_pct":               round(roi, 2),
        "cost_per_acquisition":  round(cpa, 4),
    }


def run():
    print("=== ROI Simulation ===\n")

    scores_path = os.path.join(DATA_DIR, "uplift_scores.csv")
    raw_path    = os.path.join(DATA_DIR, "criteo_uplift_sample.csv")

    print("Loading uplift scores …")
    scores = pd.read_csv(scores_path)

    print(f"Loaded {len(scores):,} users\n")
    N = len(scores)

    # Organic conversion rate (control group baseline)
    ctrl_conv_rate = scores[scores.treatment == 0]["conversion"].mean()

    # --- Strategy A: Treat Nobody ---
    # Everyone behaves like control (no ads shown)
    organic_convs = int(N * ctrl_conv_rate)
    strat_a = compute_roi(N, 0, organic_convs, "A: Treat Nobody (baseline)")
    strat_a["roi_pct"] = 0.0

    # --- Strategy B: Treat Everyone ---
    # We need conversion rates: use actual data observed conversion for treatment group
    treat_conv_rate = scores[scores.treatment == 1]["conversion"].mean()
    # Simulate: all N users treated → expected conversions at treatment rate
    all_treat_convs = int(N * treat_conv_rate)
    strat_b = compute_roi(N, N, all_treat_convs, "B: Treat Everyone")

    # --- Strategy C: Top Decile (10% highest uplift) ---
    top10_n   = N // 10
    top10     = scores.nlargest(top10_n, "uplift_score")
    # Observed conversion in these high-uplift users (use actual if treated, else p_treat)
    # Mixed treatment: use weighted expected conversion
    top10_convs = int(
        top10.apply(lambda r: r["p_treat"] if r["uplift_score"] >= 0 else r["p_ctrl"],
                    axis=1).sum()
    )
    strat_c = compute_roi(N, top10_n, top10_convs, "C: Target Top-10% Uplift Decile")

    # --- Strategy D: Top Quintile (20%) ---
    top20_n   = N // 5
    top20     = scores.nlargest(top20_n, "uplift_score")
    top20_convs = int(top20.apply(
        lambda r: r["p_treat"] if r["uplift_score"] >= 0 else r["p_ctrl"], axis=1).sum())
    strat_d = compute_roi(N, top20_n, top20_convs, "D: Target Top-20% Uplift Quintile")

    results = pd.DataFrame([strat_a, strat_b, strat_c, strat_d])

    # Incremental profit vs baseline
    baseline_revenue = strat_a["total_revenue_usd"]
    results["incremental_profit_usd"] = (
        results["total_revenue_usd"] - results["total_cost_usd"] - baseline_revenue
    ).round(2)
    results["incremental_roi_pct"] = (
        results["incremental_profit_usd"] / results["total_cost_usd"].replace(0, np.nan) * 100
    ).round(2).fillna(0)

    print("ROI Comparison Table")
    print("=" * 80)
    display_cols = ["strategy","n_treated","total_conversions","profit_usd",
                    "roi_pct","incremental_profit_usd","cost_per_acquisition"]
    print(results[display_cols].to_string(index=False))
    print()

    # Key insight
    inc_c = results[results.strategy.str.startswith("C")]["incremental_profit_usd"].values[0]
    inc_b = results[results.strategy.str.startswith("B")]["incremental_profit_usd"].values[0]
    improvement = ((inc_c - inc_b) / abs(inc_b) * 100) if inc_b != 0 else 0
    print(f"=== KEY INSIGHT ===")
    print(f"  Targeting top 10% uplift decile delivers ${inc_c:,.2f} incremental profit")
    print(f"  vs treating everyone (${inc_b:,.2f})")
    efficiency = (inc_c / (strat_c["total_cost_usd"] or 1)) if strat_c["total_cost_usd"] else 0
    print(f"  Efficiency: ${efficiency:.2f} incremental profit per $1 spend")

    out_path = os.path.join(DATA_DIR, "roi_summary.csv")
    results.to_csv(out_path, index=False)
    print(f"\nROI summary saved → {out_path}")

    return results


if __name__ == "__main__":
    run()
