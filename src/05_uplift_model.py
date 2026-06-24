"""
Uplift / Response Model — Two-Model (T-learner) approach.

Method:
  Train two Logistic Regression models:
    M1: P(conversion | features, treatment=1)
    M0: P(conversion | features, treatment=0)
  Uplift score = M1(x) - M0(x)

Outputs:
  - User-level uplift scores, decile ranks
  - data/uplift_scores.csv
  - data/decile_summary.csv  (lift per decile)
"""

import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR     = os.path.join(PROJECT_ROOT, "data")

FEATURE_COLS = ["f0","f1","f2","f3","f4","f5","f6","f7","f8","f9","f10","f11"]
TARGET       = "conversion"


def run():
    print("=== Uplift Model (T-Learner) ===\n")

    csv_path = os.path.join(DATA_DIR, "criteo_uplift_sample.csv")
    print(f"Loading {csv_path} …")
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=FEATURE_COLS + [TARGET, "treatment"])
    print(f"Loaded {len(df):,} rows  |  conversion rate {df[TARGET].mean()*100:.3f}%\n")

    X = df[FEATURE_COLS].values
    y = df[TARGET].values
    t = df["treatment"].values

    # Standardise features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split by treatment assignment
    X_treat = X_scaled[t == 1]; y_treat = y[t == 1]
    X_ctrl  = X_scaled[t == 0]; y_ctrl  = y[t == 0]

    print(f"Treatment n={len(X_treat):,}  |  Control n={len(X_ctrl):,}\n")

    # --- Train M1: treatment model ---
    print("Training M1 (treatment group) …")
    m1 = LogisticRegression(max_iter=500, C=1.0, solver="lbfgs", n_jobs=-1)
    m1.fit(X_treat, y_treat)
    auc1 = roc_auc_score(y_treat, m1.predict_proba(X_treat)[:,1])
    print(f"  M1 train AUC: {auc1:.4f}")

    # --- Train M0: control model ---
    print("Training M0 (control group) …")
    m0 = LogisticRegression(max_iter=500, C=1.0, solver="lbfgs", n_jobs=-1)
    m0.fit(X_ctrl, y_ctrl)
    auc0 = roc_auc_score(y_ctrl, m0.predict_proba(X_ctrl)[:,1])
    print(f"  M0 train AUC: {auc0:.4f}\n")

    # --- Score all users ---
    p1 = m1.predict_proba(X_scaled)[:,1]   # P(conv | treat)
    p0 = m0.predict_proba(X_scaled)[:,1]   # P(conv | ctrl)
    uplift = p1 - p0                        # incremental probability

    df = df.copy()
    df["p_treat"]     = p1
    df["p_ctrl"]      = p0
    df["uplift_score"] = uplift

    # Assign uplift decile (10 = highest uplift)
    df["uplift_decile"] = pd.qcut(df["uplift_score"], q=10,
                                   labels=range(1, 11)).astype(int)

    # --- Decile summary ---
    decile_df = (df.groupby("uplift_decile")
                 .agg(
                     n_users        = ("uplift_score", "count"),
                     avg_uplift     = ("uplift_score", "mean"),
                     actual_conv_rate_pct = ("conversion", lambda x: x.mean()*100),
                     treat_conv_pct = ("conversion",
                                       lambda x: df.loc[x.index[df.loc[x.index,"treatment"]==1],
                                                         "conversion"].mean()*100
                                                  if (df.loc[x.index,"treatment"]==1).any() else np.nan),
                 )
                 .reset_index())

    # Compute actual lift per decile
    def decile_lift(grp_idx):
        sub = df.loc[grp_idx]
        t_rate = sub[sub.treatment==1]["conversion"].mean() if (sub.treatment==1).any() else np.nan
        c_rate = sub[sub.treatment==0]["conversion"].mean() if (sub.treatment==0).any() else np.nan
        return pd.Series({"treat_rate": t_rate, "ctrl_rate": c_rate,
                           "actual_lift_pp": (t_rate-c_rate)*100 if not np.isnan(t_rate) and not np.isnan(c_rate) else np.nan})

    lift_rows = []
    for dec, grp in df.groupby("uplift_decile"):
        row = decile_lift(grp.index)
        row["uplift_decile"] = dec
        lift_rows.append(row)

    lift_df = pd.DataFrame(lift_rows).set_index("uplift_decile")
    decile_df = decile_df.merge(lift_df, on="uplift_decile")
    decile_df["avg_uplift"]    = decile_df["avg_uplift"].round(5)
    decile_df["actual_lift_pp"] = decile_df["actual_lift_pp"].round(4)

    print("Decile Summary (1=lowest uplift, 10=highest):")
    print(decile_df[["uplift_decile","n_users","avg_uplift","actual_lift_pp"]].to_string(index=False))

    # --- Save ---
    scores_path  = os.path.join(DATA_DIR, "uplift_scores.csv")
    decile_path  = os.path.join(DATA_DIR, "decile_summary.csv")

    df[["treatment","conversion","p_treat","p_ctrl","uplift_score","uplift_decile"]].to_csv(
        scores_path, index=False)
    decile_df.to_csv(decile_path, index=False)
    print(f"\nScores saved  → {scores_path}")
    print(f"Decile saved  → {decile_path}")

    top_decile_lift = decile_df[decile_df.uplift_decile == 10]["actual_lift_pp"].values[0]
    print(f"\n=== TOP-DECILE LIFT: {top_decile_lift:.4f} pp ===")

    return decile_df, df


if __name__ == "__main__":
    run()
