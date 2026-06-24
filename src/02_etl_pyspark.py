"""
PySpark ETL: load raw CSV → clean → write Hive-managed table partitioned by treatment.

Architecture:
  SparkSession  (local[*], enableHiveSupport)
      └─ Derby embedded metastore  (./metastore_db)
      └─ Hive warehouse            (./warehouse)

Cleaning steps:
  - Drop rows with nulls in key columns
  - Cast types explicitly
  - Add f0_quartile, f1_quartile feature segments (ntile-based)
  - Write to Hive table: campaign_db.user_events (partitioned by treatment)
"""

import os, sys
os.environ["JAVA_HOME"] = r"C:\Program Files\Microsoft\jdk-21.0.11.10-hotspot"

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WAREHOUSE    = os.path.join(PROJECT_ROOT, "warehouse")
META_DB      = os.path.join(PROJECT_ROOT, "metastore_db")
RAW_CSV      = os.path.join(PROJECT_ROOT, "data", "criteo_uplift_sample.csv")

os.chdir(PROJECT_ROOT)

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (StructType, StructField,
                                IntegerType, FloatType)

SCHEMA = StructType([
    StructField("treatment",  IntegerType(), True),
    StructField("exposure",   IntegerType(), True),
    StructField("visit",      IntegerType(), True),
    StructField("conversion", IntegerType(), True),
    StructField("f0",  FloatType(), True),
    StructField("f1",  FloatType(), True),
    StructField("f2",  FloatType(), True),
    StructField("f3",  FloatType(), True),
    StructField("f4",  FloatType(), True),
    StructField("f5",  FloatType(), True),
    StructField("f6",  FloatType(), True),
    StructField("f7",  FloatType(), True),
    StructField("f8",  FloatType(), True),
    StructField("f9",  FloatType(), True),
    StructField("f10", FloatType(), True),
    StructField("f11", FloatType(), True),
])


def get_spark():
    return (SparkSession.builder
            .appName("CampaignIncrementality_ETL")
            .master("local[*]")
            .config("spark.sql.warehouse.dir", WAREHOUSE)
            .config("spark.driver.memory", "4g")
            .config("spark.sql.shuffle.partitions", "8")
            .config("spark.hadoop.hive.metastore.warehouse.dir", WAREHOUSE)
            .enableHiveSupport()
            .getOrCreate())


def run():
    print("=== PySpark ETL ===")
    spark = get_spark()
    spark.sparkContext.setLogLevel("WARN")

    # --- Load ---
    print(f"Loading: {RAW_CSV}")
    raw = (spark.read
           .option("header", "true")
           .schema(SCHEMA)
           .csv(RAW_CSV))
    print(f"Raw rows: {raw.count():,}")

    # --- Clean ---
    key_cols = ["treatment", "exposure", "visit", "conversion"]
    cleaned = raw.dropna(subset=key_cols)

    # Clip binary columns to {0,1}
    for c in key_cols:
        cleaned = cleaned.withColumn(c, F.col(c).cast(IntegerType()))

    # Add segment features: quartile bins for f0 and f1
    from pyspark.sql.window import Window
    cleaned = cleaned.withColumn(
        "f0_quartile",
        F.ntile(4).over(Window.orderBy("f0")).cast(IntegerType())
    ).withColumn(
        "f1_quartile",
        F.ntile(4).over(Window.orderBy("f1")).cast(IntegerType())
    )

    print(f"Cleaned rows: {cleaned.count():,}")
    cleaned.printSchema()

    # --- Hive table ---
    spark.sql("CREATE DATABASE IF NOT EXISTS campaign_db")
    spark.sql("DROP TABLE IF EXISTS campaign_db.user_events")

    (cleaned.write
     .mode("overwrite")
     .partitionBy("treatment")
     .format("hive")
     .saveAsTable("campaign_db.user_events"))

    print("\nHive table written: campaign_db.user_events (partitioned by treatment)")
    spark.sql("SHOW PARTITIONS campaign_db.user_events").show()

    sample = spark.sql("""
        SELECT treatment, COUNT(*) as n_users,
               ROUND(AVG(conversion)*100, 3) as conv_rate_pct,
               ROUND(AVG(visit)*100, 3)      as visit_rate_pct
        FROM campaign_db.user_events
        GROUP BY treatment ORDER BY treatment
    """)
    sample.show()

    spark.stop()
    print("ETL complete.")


if __name__ == "__main__":
    run()
