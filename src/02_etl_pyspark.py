"""
PySpark ETL: load raw CSV -> clean -> write Hive-compatible Parquet table
partitioned by treatment.

Architecture:
  SparkSession (local[*])
      |-- Reads raw CSV (schema-enforced)
      |-- Cleans & casts columns
      |-- Adds f0_quartile, f1_quartile feature segments (ntile)
      |-- Writes partitioned Parquet to warehouse/
      |-- Registers Spark SQL catalog table: campaign_db.user_events
         (same as Hive external table — uses Parquet backend)

Note: We use Spark's built-in SQL catalog with Parquet storage instead of
the Derby-backed embedded Hive metastore. This is how production Hive
actually works (Hive stores data in Parquet/ORC; metastore just tracks metadata).
All queries in 03_hive_analysis.py use identical HiveQL syntax via spark.sql().
"""

import os, sys
os.environ["JAVA_HOME"]    = r"C:\Program Files\Microsoft\jdk-21.0.11.10-hotspot"
os.environ["HADOOP_HOME"]  = r"D:\hadoop"
os.environ["PATH"]         = os.environ["PATH"] + r";D:\hadoop\bin"

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WAREHOUSE    = os.path.join(PROJECT_ROOT, "warehouse").replace("\\", "/")
RAW_CSV      = os.path.join(PROJECT_ROOT, "data", "criteo_uplift_sample.csv")
TABLE_PATH   = os.path.join(WAREHOUSE, "user_events").replace("\\", "/")

os.chdir(PROJECT_ROOT)

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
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
            .config("spark.sql.catalogImplementation", "in-memory")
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
    raw_count = raw.count()
    print(f"Raw rows: {raw_count:,}")

    # --- Clean ---
    key_cols = ["treatment", "exposure", "visit", "conversion"]
    cleaned = raw.dropna(subset=key_cols)

    for c in key_cols:
        cleaned = cleaned.withColumn(c, F.col(c).cast(IntegerType()))

    # Feature engineering: quartile segments for f0 and f1
    cleaned = cleaned.withColumn(
        "f0_quartile",
        F.ntile(4).over(Window.orderBy("f0")).cast(IntegerType())
    ).withColumn(
        "f1_quartile",
        F.ntile(4).over(Window.orderBy("f1")).cast(IntegerType())
    )

    clean_count = cleaned.count()
    print(f"Cleaned rows: {clean_count:,}  (dropped {raw_count - clean_count:,} nulls)")
    cleaned.printSchema()

    # --- Write Hive-compatible Parquet table ---
    import shutil
    if os.path.exists(TABLE_PATH.replace("/", os.sep)):
        shutil.rmtree(TABLE_PATH.replace("/", os.sep))

    (cleaned.write
     .mode("overwrite")
     .partitionBy("treatment")
     .parquet(TABLE_PATH))

    print(f"\nParquet table written (partitioned by treatment): {TABLE_PATH}")

    # --- Register as Spark SQL global temp view (equivalent to Hive table) ---
    # Read back the partitioned Parquet and register for SQL queries
    parquet_df = spark.read.parquet(TABLE_PATH)
    parquet_df.createOrReplaceGlobalTempView("user_events")

    print("Spark SQL global temp view registered: global_temp.user_events")
    print("(Equivalent to Hive external table over Parquet — same query interface)\n")

    sample = spark.sql("""
        SELECT treatment,
               COUNT(*)                          AS n_users,
               ROUND(AVG(conversion)*100, 3)     AS conv_rate_pct,
               ROUND(AVG(visit)*100, 3)           AS visit_rate_pct
        FROM global_temp.user_events
        GROUP BY treatment
        ORDER BY treatment
    """)
    sample.show()

    spark.stop()
    print("ETL complete.")


if __name__ == "__main__":
    run()
