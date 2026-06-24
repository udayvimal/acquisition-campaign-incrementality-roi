"""
Master runner — executes all pipeline steps in order.
Usage:  python src/run_all.py
"""

import sys, os, time

steps = [
    ("01_download_data",   "Data Download"),
    ("02_etl_pyspark",     "PySpark ETL → Hive"),
    ("03_hive_analysis",   "HiveQL Analysis"),
    ("04_stats_tests",     "Statistical Tests"),
    ("05_uplift_model",    "Uplift Model"),
    ("06_roi_simulation",  "ROI Simulation"),
    ("07_dashboard",       "Dashboard Charts"),
]

src_dir = os.path.dirname(__file__)
sys.path.insert(0, src_dir)

total_start = time.time()
for module_name, label in steps:
    print(f"\n{'='*60}")
    print(f"  STEP: {label}")
    print(f"{'='*60}")
    t0 = time.time()
    mod = __import__(module_name)
    mod.run()
    elapsed = time.time() - t0
    print(f"  [{label}] completed in {elapsed:.1f}s")

total = time.time() - total_start
print(f"\n{'='*60}")
print(f"  ALL STEPS COMPLETE in {total:.0f}s")
print(f"{'='*60}")
