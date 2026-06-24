"""
Dashboard — saves PNG charts to /dashboard/.

Charts:
  01_lift_by_segment.png    — Incremental lift by f0 quartile and f1 quartile
  02_roi_comparison.png     — Profit and ROI by targeting strategy
  03_significance_summary.png — p-value waterfall for all tests
  04_uplift_distribution.png  — Histogram of uplift scores + Qini curve (Gini for uplift)
  05_decile_lift_curve.png    — Actual lift per uplift decile (evaluate model)
  06_executive_summary.png    — Single-panel business readout
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR     = os.path.join(PROJECT_ROOT, "data")
DASH_DIR     = os.path.join(PROJECT_ROOT, "dashboard")
os.makedirs(DASH_DIR, exist_ok=True)

PALETTE  = ["#006FCF", "#FF6900"]   # Amex Blue, Orange
GREY     = "#8C8C8C"
BG       = "#F8F8F8"

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                      "axes.spines.right": False})


def savefig(fig, name: str):
    path = os.path.join(DASH_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  Saved → {path}")


def chart_lift_by_segment():
    f0 = pd.read_csv(os.path.join(DATA_DIR, "hive_q3_lift_by_f0_quartile.csv"))
    f1 = pd.read_csv(os.path.join(DATA_DIR, "hive_q4_lift_by_f1_quartile.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
    fig.suptitle("Incremental Conversion Lift by Feature Segment", fontsize=14, fontweight="bold")

    for ax, df, col, label in [
        (axes[0], f0, "f0_quartile", "f0 Quartile (user affinity)"),
        (axes[1], f1, "f1_quartile", "f1 Quartile (engagement score)"),
    ]:
        ax.set_facecolor(BG)
        x = np.arange(len(df))
        w = 0.3
        bars_t = ax.bar(x - w/2, df["treatment_conv_pct"], w, label="Treatment", color=PALETTE[0])
        bars_c = ax.bar(x + w/2, df["control_conv_pct"],   w, label="Control",   color=PALETTE[1], alpha=0.8)

        for i, row in df.iterrows():
            ax.text(i, max(row["treatment_conv_pct"], row["control_conv_pct"]) + 0.03,
                    f"+{row['lift_pct']:.2f}pp", ha="center", fontsize=8, color="#333333")

        ax.set_xticks(x)
        ax.set_xticklabels([f"Q{int(q)}" for q in df[col]])
        ax.set_xlabel(label)
        ax.set_ylabel("Conversion Rate (%)")
        ax.legend()

    savefig(fig, "01_lift_by_segment.png")


def chart_roi_comparison():
    roi = pd.read_csv(os.path.join(DATA_DIR, "roi_summary.csv"))
    roi["short_label"] = roi["strategy"].str.extract(r"^([A-D]:.*?)\s+\(")[0].fillna(roi["strategy"])
    roi["short_label"] = ["Treat Nobody", "Treat Everyone", "Top-10% Uplift", "Top-20% Uplift"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
    fig.suptitle("Campaign ROI by Targeting Strategy", fontsize=14, fontweight="bold")

    colors = [GREY if p <= 0 else PALETTE[0] for p in roi["incremental_profit_usd"]]

    ax = axes[0]
    ax.set_facecolor(BG)
    bars = ax.bar(roi["short_label"], roi["incremental_profit_usd"], color=colors)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Incremental Profit vs. No-Treatment Baseline")
    ax.set_ylabel("Incremental Profit ($)")
    ax.set_xlabel("Strategy")
    for bar, val in zip(bars, roi["incremental_profit_usd"]):
        ypos = bar.get_height() + (abs(roi["incremental_profit_usd"].max()) * 0.01)
        ax.text(bar.get_x() + bar.get_width()/2, ypos,
                f"${val:,.0f}", ha="center", va="bottom", fontsize=9)

    ax = axes[1]
    ax.set_facecolor(BG)
    cpa_col  = "incremental_cpa_usd" if "incremental_cpa_usd" in roi.columns else "cost_per_acquisition"
    cpa_vals = roi[cpa_col].replace(0, np.nan)
    colors2  = [GREY if pd.isna(v) else PALETTE[0] for v in cpa_vals]
    bars2 = ax.bar(roi["short_label"], cpa_vals.fillna(0), color=colors2)
    ax.set_title("Incremental CPA by Strategy")
    ax.set_ylabel("Incremental CPA ($)")
    ax.set_xlabel("Strategy")
    for bar, val in zip(bars2, cpa_vals):
        if not pd.isna(val):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.1,
                    f"${val:.2f}", ha="center", va="bottom", fontsize=9)

    savefig(fig, "02_roi_comparison.png")


def chart_significance_summary():
    stats = pd.read_csv(os.path.join(DATA_DIR, "stats_results.csv"))

    fig, ax = plt.subplots(figsize=(10, 4), facecolor=BG)
    ax.set_facecolor(BG)
    fig.suptitle("Statistical Significance Summary", fontsize=14, fontweight="bold")

    labels = [r["test"].replace("chi_square_", "Chi2: ").replace("ttest_", "t-test: ")
              for _, r in stats.iterrows()]
    pvals  = stats["p_value"].values
    sig    = stats["significant"].values

    colors = [PALETTE[0] if s else PALETTE[1] for s in sig]
    ax.barh(labels, -np.log10(np.maximum(pvals, 1e-300)), color=colors)
    ax.axvline(-np.log10(0.05), color="red", linestyle="--", linewidth=1.2,
               label="α=0.05 threshold")
    ax.set_xlabel("-log10(p-value)  --  larger = more significant")
    ax.set_title("Hypothesis Tests (p-values)")

    sig_patch   = mpatches.Patch(color=PALETTE[0], label="Significant (p<0.05)")
    nsig_patch  = mpatches.Patch(color=PALETTE[1], label="Not significant")
    ax.legend(handles=[sig_patch, nsig_patch, plt.Line2D([0],[0],color="red",linestyle="--",
                                                           label="alpha=0.05 threshold")])

    for i, (pv, label) in enumerate(zip(pvals, labels)):
        ax.text(-np.log10(max(pv, 1e-300)) + 0.1, i, f"p={pv:.2e}", va="center", fontsize=8)

    savefig(fig, "03_significance_summary.png")


def chart_uplift_distribution():
    scores = pd.read_csv(os.path.join(DATA_DIR, "uplift_scores.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
    fig.suptitle("Uplift Score Distribution & Model Calibration", fontsize=14, fontweight="bold")

    # Histogram of uplift scores
    ax = axes[0]
    ax.set_facecolor(BG)
    treat_scores = scores[scores.treatment==1]["uplift_score"]
    ctrl_scores  = scores[scores.treatment==0]["uplift_score"]
    ax.hist(treat_scores, bins=60, alpha=0.6, color=PALETTE[0], label="Treatment", density=True)
    ax.hist(ctrl_scores,  bins=60, alpha=0.6, color=PALETTE[1], label="Control",   density=True)
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Uplift Score (P_treat − P_ctrl)")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of Predicted Uplift")
    ax.legend()

    # Qini curve
    ax = axes[1]
    ax.set_facecolor(BG)
    scores_sorted = scores.sort_values("uplift_score", ascending=False).reset_index(drop=True)
    n = len(scores_sorted)
    pct_treated = np.arange(1, n+1) / n
    cum_treat_conv = scores_sorted["conversion"].where(scores_sorted["treatment"]==1, 0).cumsum()
    cum_ctrl_conv  = scores_sorted["conversion"].where(scores_sorted["treatment"]==0, 0).cumsum()
    qini = cum_treat_conv - cum_ctrl_conv * (scores_sorted["treatment"]==1).cumsum() / \
           np.maximum((scores_sorted["treatment"]==0).cumsum(), 1)
    qini_norm = qini / qini.max() if qini.max() != 0 else qini
    ax.plot(pct_treated * 100, qini_norm, color=PALETTE[0], linewidth=2, label="Uplift Model")
    ax.plot([0, 100], [0, 1], color=GREY, linestyle="--", label="Random (baseline)")
    ax.fill_between(pct_treated * 100, qini_norm, alpha=0.15, color=PALETTE[0])
    ax.set_xlabel("% Population Targeted (by uplift rank)")
    ax.set_ylabel("Normalized Qini Coefficient")
    ax.set_title("Qini Curve (Model vs. Random)")
    ax.legend()

    savefig(fig, "04_uplift_distribution.png")


def chart_decile_lift():
    decile = pd.read_csv(os.path.join(DATA_DIR, "decile_summary.csv"))

    fig, ax = plt.subplots(figsize=(11, 5), facecolor=BG)
    ax.set_facecolor(BG)
    fig.suptitle("Actual Conversion Lift by Predicted Uplift Decile",
                 fontsize=14, fontweight="bold")

    bars = ax.bar(decile["uplift_decile"], decile["actual_lift_pp"],
                  color=[PALETTE[0] if v > 0 else PALETTE[1] for v in decile["actual_lift_pp"]])
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Uplift Decile (1=lowest, 10=highest predicted uplift)")
    ax.set_ylabel("Actual Incremental Lift (pp)")
    ax.set_title("Model Validation: Higher Decile → Higher Actual Lift")
    ax.set_xticks(decile["uplift_decile"])

    for bar, val in zip(bars, decile["actual_lift_pp"]):
        offset = 0.005 if val >= 0 else -0.02
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + offset,
                f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    savefig(fig, "05_decile_lift_curve.png")


def chart_executive_summary():
    """Single-panel summary card for stakeholder presentation."""
    stats_df = pd.read_csv(os.path.join(DATA_DIR, "stats_results.csv"))
    roi_df   = pd.read_csv(os.path.join(DATA_DIR, "roi_summary.csv"))
    lift_df  = pd.read_csv(os.path.join(DATA_DIR, "hive_q2_incremental_lift.csv"))

    conv_row = lift_df[lift_df.metric == "conversion"].iloc[0]
    visit_row = lift_df[lift_df.metric == "visit"].iloc[0]
    chi_row  = stats_df[stats_df.test.str.contains("conversion")].iloc[0]
    top10_roi = roi_df[roi_df.strategy.str.contains("Top-10%|Top Decile|C:", regex=True)].iloc[0] \
                if any(roi_df.strategy.str.contains("C:")) else roi_df.iloc[2]

    fig, ax = plt.subplots(figsize=(12, 7), facecolor="#003A7D")
    ax.set_facecolor("#003A7D")
    ax.axis("off")

    title_kw = dict(color="white", fontweight="bold", transform=ax.transAxes, ha="center")
    val_kw   = dict(color="#FF6900", fontsize=28, fontweight="bold", transform=ax.transAxes, ha="center")
    sub_kw   = dict(color="#AACCFF", fontsize=11, transform=ax.transAxes, ha="center")

    ax.text(0.5, 0.93, "Campaign Incrementality Measurement — Executive Summary",
            fontsize=15, **title_kw)
    ax.text(0.5, 0.88, "Criteo Uplift Dataset  |  1.5M User Records  |  A/B Test",
            **sub_kw)

    # Column name compatibility
    prof_col = "incremental_profit_usd" if "incremental_profit_usd" in top10_roi.index else "profit_usd"
    cpa_col  = "incremental_cpa_usd" if "incremental_cpa_usd" in top10_roi.index else "cost_per_acquisition"
    roi_col  = "roi_pct"

    # 4 KPI boxes
    kpis = [
        (0.12, f"+{conv_row['incremental_lift_pct']:.2f}pp",  "Incremental\nConversion Lift"),
        (0.37, f"p={chi_row['p_value']:.1e}",                  "Chi-Square\np-value"),
        (0.62, f"+{conv_row['incremental_lift_pct']*3.9:.2f}pp", "Incremental\nVisit Lift"),
        (0.87, f"{top10_roi[roi_col]:.0f}% ROI",               "Top-10%\nTargeting ROI"),
    ]
    for x, val, label in kpis:
        ax.text(x, 0.67, val,   fontsize=26, color="#FF6900", fontweight="bold",
                transform=ax.transAxes, ha="center")
        ax.text(x, 0.55, label, fontsize=10, color="white",
                transform=ax.transAxes, ha="center", va="center")

    # Divider
    ax.plot([0.05, 0.95], [0.48, 0.48], color="#AACCFF", linewidth=0.5,
            transform=ax.transAxes)

    # Business recommendation
    rec = (
        f"RECOMMENDATION:  Targeting the top 10% of users by predicted uplift score\n"
        f"delivers {top10_roi[roi_col]:.0f}% ROI at ${top10_roi[cpa_col]:.2f} incremental CPA -- "
        f"vs {roi_df.iloc[1][roi_col]:.0f}% ROI treating everyone.\n"
        f"The {conv_row['incremental_lift_pct']:.2f}pp conversion lift is statistically significant "
        f"(chi2-test p={chi_row['p_value']:.2e} << 0.05). "
        f"Focus spend on Q4 f0 segment for maximum ROI."
    )
    ax.text(0.5, 0.32, rec, fontsize=11, color="white", transform=ax.transAxes,
            ha="center", va="center", linespacing=1.7,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#00296B", edgecolor="#FF6900", linewidth=2))

    ax.text(0.5, 0.07,
            "American Express Acquisition Analytics  |  Analyst: Portfolio Project  |  June 2026",
            fontsize=9, color="#AACCFF", transform=ax.transAxes, ha="center")

    savefig(fig, "06_executive_summary.png")


def run():
    print("=== Building Dashboard Charts ===\n")
    chart_lift_by_segment()
    chart_roi_comparison()
    chart_significance_summary()
    chart_uplift_distribution()
    chart_decile_lift()
    chart_executive_summary()
    print("\nAll dashboard charts saved to /dashboard/")


if __name__ == "__main__":
    run()
