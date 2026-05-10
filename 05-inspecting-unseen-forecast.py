"""
06-inspect-unseen-predictions.py (Windows-safe)
Inspect predictions on unseen set vs actuals.
Computes error metrics and saves combined table to HDFS.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, abs as spark_abs, lit, round
import subprocess
import os
import pandas as pd
from datetime import datetime

# ------------------------------------------------------------
# Setup Spark
# ------------------------------------------------------------
spark = SparkSession.builder.appName("InspectUnseenPredictions").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

HDFS_SPLIT_DIR = "hdfs://localhost:9000/user/wti_project/splits"
HDFS_PRED_DIR = "hdfs://localhost:9000/user/wti_project/predictions"
HDFS_OUTPUT_DIR = "hdfs://localhost:9000/user/wti_project/unseen_evaluation"

print("="*60)
print("=== UNSEEN SET INSPECTION & EVALUATION ===")
print("="*60)

# ------------------------------------------------------------
# Helper to upload file to HDFS (Windows-safe)
# ------------------------------------------------------------
def upload_to_hdfs(local_path, hdfs_path):
    """Copy local file to HDFS, creating directory if needed."""
    hdfs_dir = os.path.dirname(hdfs_path)
    subprocess.run(f"hdfs dfs -mkdir -p {hdfs_dir}", shell=True, capture_output=True)
    # Use -f to overwrite
    result = subprocess.run(f"hdfs dfs -copyFromLocal -f {local_path} {hdfs_path}", shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Warning: upload failed for {local_path}: {result.stderr}")
    else:
        print(f"Uploaded {local_path} -> {hdfs_path}")

# ------------------------------------------------------------
# 1. Load actual unseen prices
# ------------------------------------------------------------
print("\n[1/4] Loading actual unseen prices...")
y_unseen = spark.read.parquet(f"{HDFS_SPLIT_DIR}/y_unseen")
y_unseen = y_unseen.withColumnRenamed("Target_Price", "actual_price")

# ------------------------------------------------------------
# 2. Load model predictions (use the correct _prediction columns)
# ------------------------------------------------------------
print("[2/4] Loading model predictions...")
lr_pred = spark.read.parquet(f"{HDFS_PRED_DIR}/unseen_LinearRegression")
rf_pred = spark.read.parquet(f"{HDFS_PRED_DIR}/unseen_RandomForest")
gbt_pred = spark.read.parquet(f"{HDFS_PRED_DIR}/unseen_GBT")

# Select only the numeric prediction column (ignore _price_usd if exists)
lr_pred = lr_pred.select("Date", col("LinearRegression_prediction").alias("LR_prediction"))
rf_pred = rf_pred.select("Date", col("RandomForest_prediction").alias("RF_prediction"))
gbt_pred = gbt_pred.select("Date", col("GBT_prediction").alias("GBT_prediction"))

# ------------------------------------------------------------
# 3. Join all together on Date
# ------------------------------------------------------------
print("[3/4] Joining actuals and predictions...")
combined = y_unseen.join(lr_pred, on="Date") \
                  .join(rf_pred, on="Date") \
                  .join(gbt_pred, on="Date")

# Round all numeric columns to 2 decimals for readability
combined = combined.select(
    col("Date"),
    round(col("actual_price"), 2).alias("actual_price"),
    round(col("LR_prediction"), 2).alias("LR_prediction"),
    round(col("RF_prediction"), 2).alias("RF_prediction"),
    round(col("GBT_prediction"), 2).alias("GBT_prediction")
)

# Show first 10 rows
print("\n--- First 10 rows (actual vs predictions) ---")
combined.show(10, truncate=False)

# Also show last 5 rows
print("\n--- Last 5 rows ---")
combined.orderBy(col("Date").desc()).show(5, truncate=False)

# ------------------------------------------------------------
# 4. Compute evaluation metrics on UNSEEN set
# ------------------------------------------------------------
print("\n[4/4] Computing evaluation metrics on unseen set...")

def compute_rmse(df, actual_col, pred_col):
    mse = df.select(((col(actual_col) - col(pred_col)) ** 2).alias("squared")).agg({"squared": "mean"}).collect()[0][0]
    return mse ** 0.5

def compute_mae(df, actual_col, pred_col):
    return df.select(spark_abs(col(actual_col) - col(pred_col)).alias("abs_err")).agg({"abs_err": "mean"}).collect()[0][0]

def compute_mape(df, actual_col, pred_col):
    epsilon = lit(1e-6)
    mape_expr = spark_abs((col(actual_col) - col(pred_col)) / (col(actual_col) + epsilon)) * 100
    return df.select(mape_expr.alias("ape")).agg({"ape": "mean"}).collect()[0][0]

metrics = []
for model in ["LR_prediction", "RF_prediction", "GBT_prediction"]:
    rmse = compute_rmse(combined, "actual_price", model)
    mae = compute_mae(combined, "actual_price", model)
    mape = compute_mape(combined, "actual_price", model)
    metrics.append({"Model": model, "RMSE": rmse, "MAE": mae, "MAPE (%)": mape})
    print(f"{model:20} RMSE={rmse:.4f} | MAE={mae:.4f} | MAPE={mape:.2f}%")

metrics_df = pd.DataFrame(metrics)
print("\n--- UNSEEN SET METRICS SUMMARY ---")
print(metrics_df.to_string(index=False))

# ------------------------------------------------------------
# 5. Save combined table and metrics to HDFS (Parquet + CSV)
# ------------------------------------------------------------
print(f"\nSaving combined table to {HDFS_OUTPUT_DIR}")
combined.write.mode("overwrite").parquet(f"{HDFS_OUTPUT_DIR}/unseen_actual_vs_pred.parquet")

# Save as CSV (using pandas to avoid Spark CSV writer quirks)
combined_pd = combined.toPandas()
csv_local = "/tmp/unseen_actual_vs_pred.csv"
combined_pd.to_csv(csv_local, index=False)
upload_to_hdfs(csv_local, f"{HDFS_OUTPUT_DIR}/unseen_actual_vs_pred.csv")

# Save metrics CSV
metrics_local = "/tmp/unseen_metrics.csv"
metrics_df.to_csv(metrics_local, index=False)
upload_to_hdfs(metrics_local, f"{HDFS_OUTPUT_DIR}/unseen_metrics.csv")

# ------------------------------------------------------------
# 6. Generate a simple text report
# ------------------------------------------------------------
report_lines = []
report_lines.append("="*60)
report_lines.append("UNSEEN SET EVALUATION REPORT")
report_lines.append("="*60)
report_lines.append(f"Date of analysis: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
report_lines.append("\n--- COMBINED TABLE (first 10 rows) ---")
report_lines.append(combined.limit(10).toPandas().to_string())
report_lines.append("\n--- EVALUATION METRICS ---")
report_lines.append(metrics_df.to_string())
report_lines.append("\n--- INTERPRETATION ---")
report_lines.append("The unseen set (most recent 10% of data) was never used in training or validation.")
report_lines.append("If RMSE/MAE/MAPE are close to the test set metrics, the models generalise well.")
report_lines.append("If they are significantly worse, overfitting may have occurred.")

report_txt_local = "/tmp/unseen_report.txt"
with open(report_txt_local, "w") as f:
    f.write("\n".join(report_lines))
upload_to_hdfs(report_txt_local, f"{HDFS_OUTPUT_DIR}/unseen_report.txt")

print(f"\n[SUCCESS] Inspection complete. All outputs stored in HDFS under: {HDFS_OUTPUT_DIR}")
spark.stop()