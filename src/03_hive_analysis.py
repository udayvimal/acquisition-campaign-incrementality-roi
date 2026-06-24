"""
HiveQL analysis via spark.sql().

Queries:
  Q1  Overall conversion & visit rates by group
  Q2  Incremental lift (treatment - control)
  Q3  Lift by f0_quartile segment
  Q4  Lift by f1_quartile segment
  Q5  Exposure-adjusted lift (exposed treatment only)

Results exported to data/hive_results_*.csv for downstream use.
"""

import os, sys
os.environ["JAVA_HOME"]    = r"C:\Program Files\Microsoft\jdk-21.0.11.10-hotspot"
os.environ["HADOOP_HOME"]  = r"D:\hadoop"
os.environ["PATH"]         = os.environ["PATH"] + r";D:\hadoop\bin"

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WAREHOUSE    = os.path.join(PROJECT_ROOT, "warehouse").replace("\\", "/")
TABLE_PATH   = os.path.join(WAREHOUSE, "user_events").replace("\\", "/")
os.chdir(PROJECT_ROOT)

from pyspark.sql import SparkSession
import pandas as pd


def get_spark():
    return (SparkSession.builder
            .appName("CampaignIncrementality_HiveAnalysis")
            .master("local[*]")
            .config("spark.sql.warehouse.dir", WAREHOUSE)
            .config("spark.driver.memory", "4g")
            .config("spark.sql.shuffle.partitions", "8")
            .config("spark.sql.catalogImplementation", "in-memory")
            .getOrCreate())


def register_table(spark):
    """Re-register the Parquet table as global temp view for HiveQL queries."""
    df = spark.read.parquet(TABLE_PATH)
    df.createOrReplaceGlobalTempView("user_events")
    count = df.count()
    print(f"Table registered: global_temp.user_events  ({count:,} rows)")


QUERIES = {
    "q1_group_rates": """
        SELECT
            treatment,
            COUNT(*)                        AS n_users,
            ROUND(SUM(conversion)/COUNT(*)*100, 4)  AS conv_rate_pct,
            ROUND(SUM(visit)/COUNT(*)*100, 4)        AS visit_rate_pct,
            ROUND(SUM(exposure)/COUNT(*)*100, 4)     AS exposure_rate_pct
        FROM global_temp.user_events
        GROUP BY treatment
        ORDER BY treatment
    """,

    "q2_incremental_lift": """
        SELECT
            'conversion' AS metric,
            ROUND(SUM(CASE WHEN treatment=1 THEN conversion END) /
                  COUNT(CASE WHEN treatment=1 THEN 1 END) * 100, 4)  AS treatment_rate,
            ROUND(SUM(CASE WHEN treatment=0 THEN conversion END) /
                  COUNT(CASE WHEN treatment=0 THEN 1 END) * 100, 4)  AS control_rate,
            ROUND((SUM(CASE WHEN treatment=1 THEN conversion END) /
                   COUNT(CASE WHEN treatment=1 THEN 1 END)
                   - SUM(CASE WHEN treatment=0 THEN conversion END) /
                     COUNT(CASE WHEN treatment=0 THEN 1 END)) * 100, 4) AS incremental_lift_pct
        FROM global_temp.user_events
        UNION ALL
        SELECT
            'visit' AS metric,
            ROUND(SUM(CASE WHEN treatment=1 THEN visit END) /
                  COUNT(CASE WHEN treatment=1 THEN 1 END) * 100, 4),
            ROUND(SUM(CASE WHEN treatment=0 THEN visit END) /
                  COUNT(CASE WHEN treatment=0 THEN 1 END) * 100, 4),
            ROUND((SUM(CASE WHEN treatment=1 THEN visit END) /
                   COUNT(CASE WHEN treatment=1 THEN 1 END)
                   - SUM(CASE WHEN treatment=0 THEN visit END) /
                     COUNT(CASE WHEN treatment=0 THEN 1 END)) * 100, 4)
        FROM global_temp.user_events
    """,

    "q3_lift_by_f0_quartile": """
        SELECT
            f0_quartile,
            COUNT(*)                                                    AS n_users,
            ROUND(SUM(CASE WHEN treatment=1 THEN conversion END) /
                  NULLIF(COUNT(CASE WHEN treatment=1 THEN 1 END),0)*100, 4) AS treatment_conv_pct,
            ROUND(SUM(CASE WHEN treatment=0 THEN conversion END) /
                  NULLIF(COUNT(CASE WHEN treatment=0 THEN 1 END),0)*100, 4) AS control_conv_pct,
            ROUND((SUM(CASE WHEN treatment=1 THEN conversion END) /
                   NULLIF(COUNT(CASE WHEN treatment=1 THEN 1 END),0)
                   - SUM(CASE WHEN treatment=0 THEN conversion END) /
                     NULLIF(COUNT(CASE WHEN treatment=0 THEN 1 END),0))*100, 4) AS lift_pct
        FROM global_temp.user_events
        GROUP BY f0_quartile
        ORDER BY f0_quartile
    """,

    "q4_lift_by_f1_quartile": """
        SELECT
            f1_quartile,
            COUNT(*)                                                    AS n_users,
            ROUND(SUM(CASE WHEN treatment=1 THEN conversion END) /
                  NULLIF(COUNT(CASE WHEN treatment=1 THEN 1 END),0)*100, 4) AS treatment_conv_pct,
            ROUND(SUM(CASE WHEN treatment=0 THEN conversion END) /
                  NULLIF(COUNT(CASE WHEN treatment=0 THEN 1 END),0)*100, 4) AS control_conv_pct,
            ROUND((SUM(CASE WHEN treatment=1 THEN conversion END) /
                   NULLIF(COUNT(CASE WHEN treatment=1 THEN 1 END),0)
                   - SUM(CASE WHEN treatment=0 THEN conversion END) /
                     NULLIF(COUNT(CASE WHEN treatment=0 THEN 1 END),0))*100, 4) AS lift_pct
        FROM global_temp.user_events
        GROUP BY f1_quartile
        ORDER BY f1_quartile
    """,

    "q5_exposure_adjusted_lift": """
        SELECT
            'all_treated'      AS group_label,
            COUNT(CASE WHEN treatment=1 THEN 1 END)            AS n,
            ROUND(AVG(CASE WHEN treatment=1 THEN conversion END)*100,4) AS conv_pct
        FROM global_temp.user_events
        UNION ALL
        SELECT
            'exposed_treated',
            COUNT(CASE WHEN treatment=1 AND exposure=1 THEN 1 END),
            ROUND(SUM(CASE WHEN treatment=1 AND exposure=1 THEN conversion END)/
                  NULLIF(COUNT(CASE WHEN treatment=1 AND exposure=1 THEN 1 END),0)*100,4)
        FROM global_temp.user_events
        UNION ALL
        SELECT
            'control',
            COUNT(CASE WHEN treatment=0 THEN 1 END),
            ROUND(AVG(CASE WHEN treatment=0 THEN conversion END)*100,4)
        FROM global_temp.user_events
    """,
}


def run():
    print("=== Hive Analysis ===")
    spark = get_spark()
    spark.sparkContext.setLogLevel("WARN")
    register_table(spark)

    import csv as csv_mod
    results = {}
    for name, sql in QUERIES.items():
        print(f"\n--- {name} ---")
        df = spark.sql(sql)
        df.show(truncate=False)
        rows = df.collect()
        cols = df.columns
        out  = os.path.join(PROJECT_ROOT, "data", f"hive_{name}.csv")
        with open(out, "w", newline="", encoding="utf-8") as f:
            writer = csv_mod.writer(f)
            writer.writerow(cols)
            writer.writerows([[r[c] for c in cols] for r in rows])
        pdf = pd.read_csv(out)
        results[name] = pdf
        print(f"  Saved -> {out}")

    lift_df  = results["q2_incremental_lift"]
    conv_row = lift_df[lift_df.metric == "conversion"].iloc[0]
    print(f"\n=== HEADLINE: Incremental Conversion Lift = {conv_row['incremental_lift_pct']:.4f} pp ===")

    spark.stop()
    return results


if __name__ == "__main__":
    run()
