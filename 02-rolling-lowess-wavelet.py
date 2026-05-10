"""
02-rolling-lowess-wavelet.py (fixed pickle error)
Rolling LOWESS + wavelet denoising with zero leakage.
Return Python floats from UDFs to avoid Pickle issues.
"""

import sys
import time
import os
import numpy as np
import pywt
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, collect_list, row_number, struct, udf
from pyspark.sql.types import DoubleType
from pyspark.sql.window import Window
from datetime import datetime
import logging

# ------------------------------------------------------------
# Setup logging
# ------------------------------------------------------------
LOG_DIR = "logs"
PROJECT_DIR = "crude-oil-hdfs"
os.makedirs(LOG_DIR, exist_ok=True)
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE = f"{LOG_DIR}/lowess_wavelet_{TIMESTAMP}.log"
SCRIPT_NAME = os.path.splitext(os.path.basename(__file__))[0]
REPORT_FILE = f"{PROJECT_DIR}/{LOG_DIR}/{SCRIPT_NAME}_report.txt"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE, encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger()

report_lines = []
def report(msg):
    logger.info(msg)
    report_lines.append(msg)

def flush_report():
    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write("\n".join(report_lines))
    logger.info(f"Report saved locally to {REPORT_FILE}")

# ------------------------------------------------------------
# Helper functions (UDFs)
# ------------------------------------------------------------
def weighted_linear_regression(x, y, query_point, span_frac=0.3):
    """Weighted linear regression with tricube kernel. Returns Python float."""
    n = len(x)
    span = max(int(n * span_frac), 5)
    distances = np.abs(x - query_point)
    idx = np.argsort(distances)[:span]
    x_local = x[idx]
    y_local = y[idx]
    local_dist = distances[idx]
    max_dist = local_dist.max()
    if max_dist == 0:
        weights = np.ones(span)
    else:
        u = local_dist / max_dist
        weights = (1 - u**3) ** 3
    X = np.column_stack([np.ones(span), x_local])
    W = np.diag(weights)
    try:
        beta = np.linalg.inv(X.T @ W @ X) @ (X.T @ W @ y_local)
    except np.linalg.LinAlgError:
        return float(np.mean(y_local))
    return float(beta[0] + beta[1] * query_point)

def wavelet_denoise_last(y_window, wavelet='db4', level=1, threshold_mult=0.5):
    """Denoise a 1D array and return the last value as Python float."""
    if len(y_window) < 4:
        return float(y_window[-1])
    coeffs = pywt.wavedec(y_window, wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    coeffs_thresh = list(coeffs)
    for i in range(1, len(coeffs)):
        threshold = sigma * threshold_mult * np.sqrt(2 * np.log(len(y_window)))
        coeffs_thresh[i] = pywt.threshold(coeffs_thresh[i], threshold, 'soft')
    denoised_full = pywt.waverec(coeffs_thresh, wavelet)
    if len(denoised_full) > len(y_window):
        denoised_full = denoised_full[:len(y_window)]
    elif len(denoised_full) < len(y_window):
        denoised_full = np.pad(denoised_full, (0, len(y_window)-len(denoised_full)), 'edge')
    return float(denoised_full[-1])

# UDF implementations
def lowess_from_structs(structs, query_idx):
    span_frac = 0.2
    if not structs or len(structs) < 5:
        return float(structs[-1]['Price']) if structs else 0.0
    prices = [float(s['Price']) for s in structs]
    indices = [float(s['row_idx']) for s in structs]
    x = np.array(indices, dtype=float)
    y = np.array(prices, dtype=float)
    return weighted_linear_regression(x, y, query_idx, span_frac=span_frac)

def wavelet_from_residuals(residuals_structs, _):
    if not residuals_structs or len(residuals_structs) < 4:
        return float(residuals_structs[-1]['Residual']) if residuals_structs else 0.0
    residuals = [float(s['Residual']) for s in residuals_structs]
    return wavelet_denoise_last(np.array(residuals))

# Register UDFs
lowess_udf = udf(lowess_from_structs, DoubleType())
wavelet_udf = udf(wavelet_from_residuals, DoubleType())

# ------------------------------------------------------------
# Start main pipeline
# ------------------------------------------------------------
start_time = time.time()
report("="*60)
report("=== ROLLING LOWESS + WAVELET DENOISING (PySpark) ===")
report("="*60)
report("Monitor progress at: http://localhost:4040 (Spark UI)")

# Configuration
WINDOW_SIZE = 252
LOWESS_SPAN_FRAC = 0.2
WAVELET_TYPE = 'db4'
WAVELET_LEVEL = 1
WAVELET_THRESH_MULT = 0.5

HDFS_INPUT = "hdfs://localhost:9000/user/wti_project/cleaned_merged_data.parquet"
HDFS_OUTPUT = "hdfs://localhost:9000/user/wti_project/lowess_wavelet_output.parquet"
HDFS_INTERMEDIATE = "hdfs://localhost:9000/user/wti_project/intermediate_lowess.parquet"

report(f"Configuration:")
report(f"  Window size           : {WINDOW_SIZE}")
report(f"  LOWESS span fraction  : {LOWESS_SPAN_FRAC}")
report(f"  Wavelet type          : {WAVELET_TYPE}")
report(f"  Wavelet level         : {WAVELET_LEVEL}")
report(f"  Wavelet threshold mult: {WAVELET_THRESH_MULT}")

# Load data
spark = SparkSession.builder.appName("RollingLowessWavelet").getOrCreate()
spark.sparkContext.setLogLevel("WARN")
report("\nLoading cleaned data from HDFS...")
df = spark.read.parquet(HDFS_INPUT)
df = df.withColumn("Date", col("Date").cast("date")).orderBy("Date")
df.cache()
total_rows = df.count()
report(f"Loaded {total_rows} rows.")

# Add row index and prepare window struct
report("\n[Step 1] Preparing windows...")
df = df.withColumn("row_idx", row_number().over(Window.orderBy("Date")) - 1)
df = df.withColumn("price_idx_struct", struct(col("Price"), col("row_idx")))
window_spec = Window.orderBy("Date").rowsBetween(-(WINDOW_SIZE-1), 0)
df = df.withColumn("window_structs", collect_list("price_idx_struct").over(window_spec))

# Apply LOWESS UDF
report("  Computing rolling LOWESS trend...")
df = df.withColumn("Lowess_Trend", lowess_udf(col("window_structs"), col("row_idx")))
df = df.withColumn("Residual", col("Price") - col("Lowess_Trend"))
df = df.filter(col("Lowess_Trend").isNotNull())
report(f"  LOWESS completed. Rows after warm-up: {df.count()}")

# Save intermediate
report(f"  Saving intermediate LOWESS result to {HDFS_INTERMEDIATE}")
df.write.mode("overwrite").parquet(HDFS_INTERMEDIATE)

# Rolling wavelet denoising on Residual
report("\n[Step 2] Rolling wavelet denoising on residuals...")
df = df.withColumn("residual_struct", struct(col("Residual")))
df = df.withColumn("window_residuals", collect_list("residual_struct").over(window_spec))
df = df.withColumn("Denoised_Residual", wavelet_udf(col("window_residuals"), col("row_idx")))
df = df.withColumn("Reconstructed_Signal", col("Lowess_Trend") + col("Denoised_Residual"))
df = df.drop("price_idx_struct", "window_structs", "residual_struct", "window_residuals", "row_idx")

# ADF test on residuals (driver side)
report("\n[Step 3] Augmented Dickey-Fuller test on residuals...")
from statsmodels.tsa.stattools import adfuller
residual_pd = df.select("Residual").toPandas()
residual_series = residual_pd["Residual"].dropna()
if len(residual_series) > 0:
    adf_result = adfuller(residual_series, autolag='AIC')
    report(f"  ADF Statistic: {adf_result[0]:.6f}")
    report(f"  P-value      : {adf_result[1]:.6e}")
    report("  Critical values:")
    for key, val in adf_result[4].items():
        report(f"    {key} : {val:.3f}")
    report("  Conclusion   : Stationary" if adf_result[1] < 0.05 else "  Conclusion   : Non-Stationary")
else:
    report("  Not enough data for ADF test.")

# Save final dataset
report(f"\nSaving final dataset to {HDFS_OUTPUT}")
df.write.mode("overwrite").parquet(HDFS_OUTPUT)

# Summary statistics
report("\n[Step 4] Summary statistics of trend, residual, denoised residual, reconstructed signal:")
for name, colname in [("LOWESS_TREND", "Lowess_Trend"),
                      ("RESIDUAL", "Residual"),
                      ("DENOISED_RESIDUAL", "Denoised_Residual"),
                      ("RECONSTRUCTED_SIGNAL", "Reconstructed_Signal")]:
    stats = df.select(colname).describe().toPandas()
    report(f"\n--- {name} ---")
    report(stats.to_string())

# Timing
end_time = time.time()
elapsed = end_time - start_time
hours, rem = divmod(elapsed, 3600)
minutes, seconds = divmod(rem, 60)
report("\n" + "="*60)
report("TIMING SUMMARY")
report("="*60)
report(f"Total execution time: {int(hours)}h {int(minutes)}m {seconds:.2f}s")

# Save reports to HDFS
flush_report()
def upload_to_hdfs(local_path, hdfs_path):
    import subprocess
    subprocess.run(f"hdfs dfs -mkdir -p {os.path.dirname(hdfs_path)}", shell=True, capture_output=True)
    subprocess.run(f"hdfs dfs -copyFromLocal -f {local_path} {hdfs_path}", shell=True, capture_output=True)
upload_to_hdfs(LOG_FILE, f"/user/wti_project/logs/{os.path.basename(LOG_FILE)}")
upload_to_hdfs(REPORT_FILE, f"/user/wti_project/logs/{os.path.basename(REPORT_FILE)}")

spark.stop()
report("\n🎉 ROLLING LOWESS + WAVELET PIPELINE COMPLETED")