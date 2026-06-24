"""
ROI Simulation — Incrementality-Based Framework.

Economics:
  cost_per_impression  = $0.05  (cost to show ad to one user)
  value_per_conversion = $20.00 (revenue from one conversion)

Key insight: ROI must be based on INCREMENTAL conversions (lift), not total
conversions. Total conversions include organic (would have happened anyway).

Strategies compared:
  A. Treat Nobody    -- $0 spend, organic conversions only
  B. Treat Everyone  -- show ad to all 1.5M users
  C. Treat Top Decile (10%) -- target users ranked by uplift score
  D. Treat Top Quintile (20%)

Formulas:
  Incremental conversions = lift_rate * n_targeted
  Incremental revenue     = incr_conversions * value_per_conversion
  Campaign cost           = n_targeted * cost_per_impression
  Incremental profit      = Incremental revenue - Campaign cost
  ROI                     = Incremental profit / Campaign cost * 100%
  Incremental CPA         = Campaign cost / Incremental conversions

Output: data/roi_summary.csv
"""

import os
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR     = os.path.join(PROJECT_ROOT, "data")

COST_PER_IMPRESSION  = 0.05
VALUE_PER_CONVERSION = 20.00


def compute_strategy(label, n_total, n_targeted, lift_rate, ctrl_rate):
    """
    lift_rate: incremental conversion rate for targeted users (treat_rate - ctrl_rate)
    """
    incr_conversions = lift_rate * n_targeted
    organic_convs    = ctrl_rate * n_total
    total_convs      = organic_convs + incr_conversions

    campaign_cost = n_targeted * COST_PER_IMPRESSION
    incr_revenue  = incr_conversions * VALUE_PER_CONVERSION
    incr_profit   = incr_revenue - campaign_cost
    roi           = (incr_profit / campaign_cost * 100) if campaign_cost > 0 else 0.0
    incr_cpa      = (campaign_cost / incr_conversions) if incr_conversions > 0 else float("inf")

    return {
        "strategy":                label,
        "n_targeted":              n_targeted,
        "targeting_pct":           round(n_targeted / n_total * 100, 1),
        "organic_conversions":     round(organic_convs),
        "incremental_conversions": round(incr_conversions, 1),
        "total_conversions":       round(total_convs, 1),
        "campaign_cost_usd":       round(campaign_cost, 2),
        "incremental_revenue_usd": round(incr_revenue, 2),
        "incremental_profit_usd":  round(incr_profit, 2),
        "roi_pct":                 round(roi, 2),
        "incremental_cpa_usd":     round(incr_cpa, 4),
    }


def run():
    print("=== ROI Simulation (Incrementality-Based) ===\n")

    scores_path = os.path.join(DATA_DIR, "uplift_scores.csv")
    decile_path = os.path.join(DATA_DIR, "decile_summary.csv")

    print("Loading data ...")
    scores = pd.read_csv(scores_path)
    decile = pd.read_csv(decile_path)
    N      = len(scores)

    ctrl_rate  = scores[scores.treatment == 0]["conversion"].mean()
    treat_rate = scores[scores.treatment == 1]["conversion"].mean()
    avg_lift   = treat_rate - ctrl_rate

    top10_lift_pp   = decile[decile.uplift_decile == 10]["actual_lift_pp"].values[0]
    top20_deciles   = decile[decile.uplift_decile >= 9]["actual_lift_pp"].mean()
    top10_lift      = top10_lift_pp / 100
    top20_lift      = top20_deciles / 100

    print(f"  N={N:,}  |  control={ctrl_rate:.4f}  treatment={treat_rate:.4f}  avg_lift={avg_lift*100:.4f}pp")
    print(f"  Top-10% lift={top10_lift_pp:.4f}pp  |  Top-20% lift={top20_deciles:.4f}pp\n")

    strat_a = compute_strategy("A: Treat Nobody (baseline)", N, 0, 0.0, ctrl_rate)
    strat_a.update({"incremental_profit_usd": 0.0, "roi_pct": 0.0, "incremental_cpa_usd": 0.0})

    strat_b = compute_strategy("B: Treat Everyone", N, N, avg_lift, ctrl_rate)
    strat_c = compute_strategy("C: Target Top-10% Uplift Decile", N, N // 10, top10_lift, ctrl_rate)
    strat_d = compute_strategy("D: Target Top-20% Uplift Quintile", N, N // 5, top20_lift, ctrl_rate)

    results = pd.DataFrame([strat_a, strat_b, strat_c, strat_d])

    print("ROI Comparison Table (Incrementality-Based)")
    print("=" * 90)
    cols = ["strategy", "n_targeted", "incremental_conversions",
            "campaign_cost_usd", "incremental_profit_usd", "roi_pct", "incremental_cpa_usd"]
    print(results[cols].to_string(index=False))
    print()

    roi_b  = results.loc[results.strategy.str.startswith("B"), "roi_pct"].values[0]
    roi_c  = results.loc[results.strategy.str.startswith("C"), "roi_pct"].values[0]
    prof_c = results.loc[results.strategy.str.startswith("C"), "incremental_profit_usd"].values[0]
    prof_b = results.loc[results.strategy.str.startswith("B"), "incremental_profit_usd"].values[0]
    cpa_c  = results.loc[results.strategy.str.startswith("C"), "incremental_cpa_usd"].values[0]

    print(f"=== KEY INSIGHTS ===")
    print(f"  Treat Everyone:     ROI={roi_b:.1f}%   Incr. Profit=${prof_b:,.0f}")
    print(f"  Top-10% Targeting:  ROI={roi_c:.1f}%   Incr. Profit=${prof_c:,.0f}   Incr. CPA=${cpa_c:.2f}")
    print(f"  ROI advantage from precision targeting: {roi_c - roi_b:+.1f} pp")

    out_path = os.path.join(DATA_DIR, "roi_summary.csv")
    results.to_csv(out_path, index=False)
    print(f"\nROI summary saved -> {out_path}")
    return results


if __name__ == "__main__":
    run()
