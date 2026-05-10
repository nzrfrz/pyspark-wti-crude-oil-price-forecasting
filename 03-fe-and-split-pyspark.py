"""
03-fe-and-split-pyspark.py
Pure PySpark feature engineering & data splitting
- Creates t-1 lags for selected columns
- Winsorization (clipping at 1st and 99th percentiles from TRAIN data)
- Min‑Max scaling (fitted only on TRAIN)
- Chronological split: 80% train, 10% test, 10% unseen
- Outputs: splits and scaler metadata (JSON on HDFS)
"""

import time
import os
import json
import subprocess
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lag, when, row_number
from pyspark.sql.window import Window
from pyspark.ml.feature import MinMaxScaler, VectorAssembler
from pyspark.ml import Pipeline
from datetime import datetime
import logging

# ------------------------------------------------------------
# Setup logging
# ------------------------------------------------------------
LOG_DIR = "logs"
PROJECT_DIR = "crude-oil-hdfs"
os.makedirs(LOG_DIR, exist_ok=True)
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE = f"{LOG_DIR}/fe_split_{TIMESTAMP}.log"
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
# Start timer
# ------------------------------------------------------------
start_time = time.time()

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
HDFS_INPUT = "hdfs://localhost:9000/user/wti_project/lowess_wavelet_output.parquet"
HDFS_OUTPUT_DIR = "hdfs://localhost:9000/user/wti_project/splits"
HDFS_SCALER_DIR = "hdfs://localhost:9000/user/wti_project/scalers"

WINSOR_LOWER = 0.01
WINSOR_UPPER = 0.99
TRAIN_FRAC = 0.8
TEST_FRAC = 0.1  # unseen will be the remainder

FEATURES_TO_LAG = [
    'Price', 'Lowess_Trend', 'Reconstructed_Signal',
    'USD_Index', 'SP500', 'US10Y', 'VIX'
]

report("="*60)
report("=== FEATURE ENGINEERING & SPLIT (PySpark) ===")
report("="*60)
report(f"HDFS input : {HDFS_INPUT}")
report(f"HDFS output: {HDFS_OUTPUT_DIR}")
report(f"Features to lag: {FEATURES_TO_LAG}")

# ------------------------------------------------------------
# Start Spark session
# ------------------------------------------------------------
spark = SparkSession.builder.appName("FeatureEngineeringSplit").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

# ------------------------------------------------------------
# 1. Load data
# ------------------------------------------------------------
report("\n[1/5] Loading enriched data from HDFS...")
df = spark.read.parquet(HDFS_INPUT)
df = df.withColumn("Date", col("Date").cast("date")).orderBy("Date")
df.cache()
total_rows = df.count()
report(f"Loaded {total_rows} rows. Date range: {df.agg({'Date': 'min'}).collect()[0][0]} to {df.agg({'Date': 'max'}).collect()[0][0]}")

# ------------------------------------------------------------
# 2. Create lag features (t-1)
# ------------------------------------------------------------
report("\n[2/5] Creating lag features...")
window_lag = Window.orderBy("Date")
for col_name in FEATURES_TO_LAG:
    df = df.withColumn(f"Lag1_{col_name}", lag(col_name).over(window_lag))

# Target column (Price) becomes Target_Price
df = df.withColumnRenamed("Price", "Target_Price")

# List all feature columns (lags)
feature_cols = [f"Lag1_{c}" for c in FEATURES_TO_LAG]
report(f"Number of feature columns: {len(feature_cols)}")

# Drop rows where any lag is null (first row of each group)
df = df.dropna(subset=feature_cols + ["Target_Price"])
report(f"Rows after dropping null lags: {df.count()}")

# ------------------------------------------------------------
# 3. Chronological split (80/10/10)
# ------------------------------------------------------------
report("\n[3/5] Chronological split into train / test / unseen...")
df = df.withColumn("row_num", row_number().over(Window.orderBy("Date")))
total = df.count()
train_end = int(total * TRAIN_FRAC)
test_end = train_end + int(total * TEST_FRAC)

train_df = df.filter(col("row_num") <= train_end)
test_df = df.filter((col("row_num") > train_end) & (col("row_num") <= test_end))
unseen_df = df.filter(col("row_num") > test_end)

report(f"Train rows   : {train_df.count()} ({train_df.count()/total*100:.1f}%)")
report(f"Test rows    : {test_df.count()} ({test_df.count()/total*100:.1f}%)")
report(f"Unseen rows  : {unseen_df.count()} ({unseen_df.count()/total*100:.1f}%)")

# ------------------------------------------------------------
# 4. Winsorization (using quantiles from TRAIN only)
# ------------------------------------------------------------
report("\n[4/5] Winsorization (clipping outliers at 1st and 99th percentiles from train)...")
# Collect bounds for each feature
bounds = {}
for c in feature_cols:
    quantiles = train_df.approxQuantile(c, [WINSOR_LOWER, WINSOR_UPPER], 0.01)
    bounds[c] = (quantiles[0], quantiles[1])

# Apply clipping to train, test, unseen
def clip_df(df_split, bounds):
    for c in feature_cols:
        lower, upper = bounds[c]
        df_split = df_split.withColumn(
            c,
            when(col(c) < lower, lower)
            .when(col(c) > upper, upper)
            .otherwise(col(c))
        )
    return df_split

train_df = clip_df(train_df, bounds)
test_df = clip_df(test_df, bounds)
unseen_df = clip_df(unseen_df, bounds)

# ------------------------------------------------------------
# 5. Min-Max scaling (fit on TRAIN only)
# ------------------------------------------------------------
report("\n[5/5] Min‑Max scaling (fit on train, transform all splits)...")
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_unscaled")
scaler = MinMaxScaler(inputCol="features_unscaled", outputCol="scaled_features")
pipeline = Pipeline(stages=[assembler, scaler])
pipeline_model = pipeline.fit(train_df)

# Transform each split
train_scaled = pipeline_model.transform(train_df)
test_scaled = pipeline_model.transform(test_df)
unseen_scaled = pipeline_model.transform(unseen_df)

# Convert scaled vector to individual columns (optional)
from pyspark.sql.functions import udf
from pyspark.sql.types import ArrayType, DoubleType

def explode_features(vec):
    return vec.toArray().tolist()
explode_udf = udf(explode_features, ArrayType(DoubleType()))

for split, name in [(train_scaled, "train"), (test_scaled, "test"), (unseen_scaled, "unseen")]:
    split = split.withColumn("scaled_array", explode_udf(col("scaled_features")))
    for i, c in enumerate(feature_cols):
        split = split.withColumn(c, col("scaled_array")[i])
    split = split.drop("features_unscaled", "scaled_features", "scaled_array")
    if name == "train":
        train_scaled = split
    elif name == "test":
        test_scaled = split
    else:
        unseen_scaled = split

final_cols = ["Date", "Target_Price"] + feature_cols
train_final = train_scaled.select(final_cols)
test_final = test_scaled.select(final_cols)
unseen_final = unseen_scaled.select(final_cols)

# ------------------------------------------------------------
# 6. Save splits and scaler metadata
# ------------------------------------------------------------
report(f"\nSaving splits to HDFS: {HDFS_OUTPUT_DIR}")
train_final.write.mode("overwrite").parquet(f"{HDFS_OUTPUT_DIR}/X_train")
test_final.write.mode("overwrite").parquet(f"{HDFS_OUTPUT_DIR}/X_test")
unseen_final.write.mode("overwrite").parquet(f"{HDFS_OUTPUT_DIR}/X_unseen")

train_final.select("Date", "Target_Price").write.mode("overwrite").parquet(f"{HDFS_OUTPUT_DIR}/y_train")
test_final.select("Date", "Target_Price").write.mode("overwrite").parquet(f"{HDFS_OUTPUT_DIR}/y_test")
unseen_final.select("Date", "Target_Price").write.mode("overwrite").parquet(f"{HDFS_OUTPUT_DIR}/y_unseen")

# Save scaler metadata as JSON
scaler_model = pipeline_model.stages[1]
feature_min = scaler_model.originalMin.toArray().tolist()
feature_max = scaler_model.originalMax.toArray().tolist()
scaler_meta = {
    "features": feature_cols,
    "min": feature_min,
    "max": feature_max
}
meta_local = f"{LOG_DIR}/scaler_meta.json"
with open(meta_local, 'w') as f:
    json.dump(scaler_meta, f, indent=2)
subprocess.run(f"hdfs dfs -mkdir -p {HDFS_SCALER_DIR}", shell=True)
subprocess.run(f"hdfs dfs -copyFromLocal -f {meta_local} {HDFS_SCALER_DIR}/scaler_meta.json", shell=True)
report(f"Scaler metadata saved to {HDFS_SCALER_DIR}/scaler_meta.json")

# ------------------------------------------------------------
# 7. Verification & sample rows
# ------------------------------------------------------------
report("\nSample rows from TRAIN split (scaled):")
train_final.show(5, truncate=False)

report("\nSample rows from TEST split (scaled):")
test_final.show(5, truncate=False)

# ------------------------------------------------------------
# 8. Timing & final report
# ------------------------------------------------------------
end_time = time.time()
elapsed = end_time - start_time
hours, rem = divmod(elapsed, 3600)
minutes, seconds = divmod(rem, 60)
report("\n" + "="*60)
report("TIMING SUMMARY")
report("="*60)
report(f"Total execution time: {int(hours)}h {int(minutes)}m {seconds:.2f}s")

flush_report()

# Upload logs to HDFS
def upload_to_hdfs(local_path, hdfs_path):
    subprocess.run(f"hdfs dfs -mkdir -p {os.path.dirname(hdfs_path)}", shell=True, capture_output=True)
    subprocess.run(f"hdfs dfs -copyFromLocal -f {local_path} {hdfs_path}", shell=True, capture_output=True)

upload_to_hdfs(LOG_FILE, f"/user/wti_project/logs/{os.path.basename(LOG_FILE)}")
upload_to_hdfs(REPORT_FILE, f"/user/wti_project/logs/{os.path.basename(REPORT_FILE)}")

spark.stop()
report("\n🎉 FEATURE ENGINEERING & SPLIT COMPLETED")