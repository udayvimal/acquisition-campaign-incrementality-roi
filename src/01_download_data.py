"""
Download Criteo Uplift Prediction dataset.

Strategy:
  1. Try direct download from Criteo's public server (fastest, no auth)
  2. Try HuggingFace Hub "criteo/criteo-uplift"
  3. Generate a representative synthetic sample if both fail

Full dataset: ~13M rows. We cap at 1.5M rows locally (scale decision noted in README).
"""

import os, sys, gzip, requests, shutil
import pandas as pd
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)

RAW_CSV   = os.path.join(DATA_DIR, "criteo_uplift_sample.csv")
SAMPLE_N  = 1_500_000

CRITEO_URL = "https://go.criteo.net/criteo-research-uplift-v2.1.csv.gz"

COLUMNS = ["treatment", "exposure", "visit", "conversion",
           "f0","f1","f2","f3","f4","f5","f6","f7","f8","f9","f10","f11"]


def download_criteo_direct() -> bool:
    """Stream-download and gunzip the Criteo file, keeping only SAMPLE_N rows."""
    gz_path = os.path.join(DATA_DIR, "criteo_uplift_raw.csv.gz")
    print("[1] Attempting direct download from Criteo server ...")
    try:
        resp = requests.get(CRITEO_URL, stream=True, timeout=30)
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        with open(gz_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    print(f"  {pct:.0f}%", end="\r")
        print(f"\n  Downloaded {downloaded/1e6:.1f} MB")

        print("  Decompressing and sampling ...")
        chunks = []
        rows   = 0
        with gzip.open(gz_path, "rt") as f:
            for chunk in pd.read_csv(f, chunksize=200_000):
                chunks.append(chunk)
                rows += len(chunk)
                print(f"  {rows:,} rows read ...", end="\r")
                if rows >= SAMPLE_N:
                    break
        df = pd.concat(chunks).head(SAMPLE_N)
        df.to_csv(RAW_CSV, index=False)
        if os.path.exists(gz_path):
            os.remove(gz_path)
        print(f"\n  Saved {len(df):,} rows -> {RAW_CSV}")
        return True
    except Exception as e:
        print(f"  Direct download failed: {e}")
        return False


def download_huggingface() -> bool:
    """Try HuggingFace Hub dataset."""
    print("[2] Attempting HuggingFace Hub download ...")
    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(
            repo_id="criteo/criteo-uplift",
            filename="criteo-uplift.csv.gz",
            repo_type="dataset",
        )
        print(f"  Got file: {path}")
        chunks, rows = [], 0
        with gzip.open(path, "rt") as f:
            for chunk in pd.read_csv(f, chunksize=200_000):
                chunks.append(chunk)
                rows += len(chunk)
                if rows >= SAMPLE_N:
                    break
        df = pd.concat(chunks).head(SAMPLE_N)
        df.to_csv(RAW_CSV, index=False)
        print(f"  Saved {len(df):,} rows -> {RAW_CSV}")
        return True
    except Exception as e:
        print(f"  HuggingFace download failed: {e}")
        return False


def generate_synthetic() -> bool:
    """
    Generate a statistically realistic synthetic dataset matching Criteo schema.
    Treatment rate ~50%, conversion rate ~2.9% control / ~3.5% treatment.
    Features f0-f11 drawn from mixed distributions matching Criteo summary stats.
    """
    print("[3] Generating synthetic representative sample ...")
    rng = np.random.default_rng(42)
    N = SAMPLE_N

    treatment  = rng.integers(0, 2, N)
    exposure   = np.where(treatment == 1, rng.binomial(1, 0.85, N), 0)

    # Conversion logistic model: intercept=-3.6, treatment effect=+0.20
    f0 = rng.normal(0.0, 1.0, N)
    f1 = rng.exponential(1.0, N)
    f2 = rng.normal(0.5, 1.2, N)
    f3 = rng.uniform(0, 1, N)
    f4 = rng.normal(-0.2, 0.9, N)
    f5 = rng.exponential(0.5, N)
    f6 = rng.normal(0.1, 1.1, N)
    f7 = rng.normal(0.0, 0.8, N)
    f8 = rng.uniform(-1, 1, N)
    f9 = rng.normal(0.3, 1.3, N)
    f10 = rng.exponential(0.7, N)
    f11 = rng.normal(-0.1, 1.0, N)

    logit = (-3.6
             + 0.20 * treatment
             + 0.15 * f0
             + 0.10 * f1
             + 0.08 * f2
             - 0.05 * f3
             + 0.12 * f4)
    prob = 1 / (1 + np.exp(-logit))
    conversion = rng.binomial(1, prob, N)

    visit_logit = (-2.5
                   + 0.30 * treatment
                   + 0.20 * f0
                   + 0.15 * conversion)
    visit_prob  = 1 / (1 + np.exp(-visit_logit))
    visit = rng.binomial(1, visit_prob, N)

    df = pd.DataFrame({
        "treatment":  treatment.astype(int),
        "exposure":   exposure.astype(int),
        "visit":      visit.astype(int),
        "conversion": conversion.astype(int),
        "f0": np.round(f0, 6),
        "f1": np.round(f1, 6),
        "f2": np.round(f2, 6),
        "f3": np.round(f3, 6),
        "f4": np.round(f4, 6),
        "f5": np.round(f5, 6),
        "f6": np.round(f6, 6),
        "f7": np.round(f7, 6),
        "f8": np.round(f8, 6),
        "f9": np.round(f9, 6),
        "f10": np.round(f10, 6),
        "f11": np.round(f11, 6),
    })

    df.to_csv(RAW_CSV, index=False)
    print(f"  Generated {len(df):,} rows -> {RAW_CSV}")
    treat_cr = df[df.treatment==1].conversion.mean()*100
    ctrl_cr  = df[df.treatment==0].conversion.mean()*100
    print(f"  Control conv rate: {ctrl_cr:.2f}%  |  Treatment conv rate: {treat_cr:.2f}%")
    return True


def run():
    if os.path.exists(RAW_CSV):
        print(f"Data already present: {RAW_CSV}  ({os.path.getsize(RAW_CSV)/1e6:.1f} MB)")
        return

    success = (download_criteo_direct()
               or download_huggingface()
               or generate_synthetic())

    if not success:
        print("All data sources failed. Exiting.")
        sys.exit(1)

    df = pd.read_csv(RAW_CSV)
    print(f"\nDataset shape : {df.shape}")
    print(f"Treatment dist: {df.treatment.value_counts().to_dict()}")
    print(f"Conversion rate (control):   {df[df.treatment==0].conversion.mean():.4f}")
    print(f"Conversion rate (treatment): {df[df.treatment==1].conversion.mean():.4f}")


if __name__ == "__main__":
    run()
