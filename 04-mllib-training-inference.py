"""
05-mllib-training-inference.py (corrected)
"""

import time
import os
import subprocess
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, abs as spark_abs, lit, udf
from pyspark.sql.types import DoubleType
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor, GBTRegressor
from datetime import datetime
import logging

# ------------------------------------------------------------
# Setup logging
# ------------------------------------------------------------
LOG_DIR = "logs"
PROJECT_DIR = "crude-oil-hdfs"
os.makedirs(LOG_DIR, exist_ok=True)
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE = f"{LOG_DIR}/mllib_training_{TIMESTAMP}.log"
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

def upload_to_hdfs(local_path, hdfs_path):
    subprocess.run(f"hdfs dfs -mkdir -p {os.path.dirname(hdfs_path)}", shell=True, capture_output=True)
    subprocess.run(f"hdfs dfs -copyFromLocal -f {local_path} {hdfs_path}", shell=True, capture_output=True)

# ------------------------------------------------------------
# Custom evaluation metrics
# ------------------------------------------------------------
def compute_rmse(predictions_df, label_col="target", pred_col="prediction"):
    mse = predictions_df.select(((col(label_col) - col(pred_col)) ** 2).alias("squared")).agg({"squared": "mean"}).collect()[0][0]
    return mse ** 0.5

def compute_mae(predictions_df, label_col="target", pred_col="prediction"):
    return predictions_df.select(spark_abs(col(label_col) - col(pred_col)).alias("abs_err")).agg({"abs_err": "mean"}).collect()[0][0]

def compute_mape(predictions_df, label_col="target", pred_col="prediction"):
    epsilon = lit(1e-6)
    mape_expr = spark_abs((col(label_col) - col(pred_col)) / (col(label_col) + epsilon)) * 100
    return predictions_df.select(mape_expr.alias("ape")).agg({"ape": "mean"}).collect()[0][0]

# ------------------------------------------------------------
# Start Spark session
# ------------------------------------------------------------
spark = SparkSession.builder.appName("MLlib_Training_Inference").getOrCreate()
spark.sparkContext.setLogLevel("WARN")
start_time = time.time()

report("="*60)
report("=== MLlib MODEL TRAINING & INFERENCE ===")
report("="*60)

HDFS_SPLIT_DIR = "hdfs://localhost:9000/user/wti_project/splits"
HDFS_MODEL_DIR = "hdfs://localhost:9000/user/wti_project/mllib_models"
HDFS_PREDICTIONS_DIR = "hdfs://localhost:9000/user/wti_project/predictions"
HDFS_EVALS_DIR = "hdfs://localhost:9000/user/wti_project/evaluations"

# ------------------------------------------------------------
# 1. Load splits
# ------------------------------------------------------------
report("\n[1/6] Loading splits from HDFS...")
X_train = spark.read.parquet(f"{HDFS_SPLIT_DIR}/X_train")
y_train = spark.read.parquet(f"{HDFS_SPLIT_DIR}/y_train")
X_test = spark.read.parquet(f"{HDFS_SPLIT_DIR}/X_test")
y_test = spark.read.parquet(f"{HDFS_SPLIT_DIR}/y_test")
X_unseen = spark.read.parquet(f"{HDFS_SPLIT_DIR}/X_unseen")
y_unseen = spark.read.parquet(f"{HDFS_SPLIT_DIR}/y_unseen")

# Rename target column BEFORE join to avoid ambiguity
y_train = y_train.withColumnRenamed("Target_Price", "target")
y_test = y_test.withColumnRenamed("Target_Price", "target")
y_unseen = y_unseen.withColumnRenamed("Target_Price", "target")

# Join features and labels on Date
train_df = X_train.join(y_train, on="Date").drop("Date")
test_df = X_test.join(y_test, on="Date").drop("Date")
unseen_df = X_unseen.join(y_unseen, on="Date").drop("Date")

feature_cols = [c for c in train_df.columns if c != "target"]
report(f"Feature columns: {feature_cols}")
report(f"Train rows: {train_df.count()}, Test rows: {test_df.count()}, Unseen rows: {unseen_df.count()}")

# ------------------------------------------------------------
# 2. Compute inverse scaling params from original y_train (before any transformation)
# ------------------------------------------------------------
report("\n[2/6] Computing inverse scaling for real price conversion...")
# Note: y_train still has the original Target_Price (renamed to target)
y_stats = train_df.selectExpr("min(target) as y_min", "max(target) as y_max").collect()[0]
y_min, y_max = y_stats["y_min"], y_stats["y_max"]
report(f"Original target range: min = {y_min:.2f}, max = {y_max:.2f}")

def inverse_scale(scaled_val):
    return scaled_val * (y_max - y_min) + y_min

inverse_udf = udf(inverse_scale, DoubleType())

# ------------------------------------------------------------
# 3. Assemble feature vectors
# ------------------------------------------------------------
report("\n[3/6] Assembling feature vectors...")
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
train_data = assembler.transform(train_df).select("features", "target")
test_data = assembler.transform(test_df).select("features", "target")
unseen_data = assembler.transform(unseen_df).select("features", "target")

train_data.cache()
test_data.cache()
unseen_data.cache()

# ------------------------------------------------------------
# 4. Train models
# ------------------------------------------------------------
report("\n[4/6] Training models...")
models = {
    "LinearRegression": LinearRegression(featuresCol="features", labelCol="target", regParam=0.1, elasticNetParam=0.5),
    "RandomForest": RandomForestRegressor(featuresCol="features", labelCol="target", numTrees=50, maxDepth=10, seed=42),
    "GBT": GBTRegressor(featuresCol="features", labelCol="target", maxIter=50, maxDepth=5, seed=42)
}

trained_models = {}
results = []

for name, model in models.items():
    report(f"   Training {name}...")
    trained = model.fit(train_data)
    trained_models[name] = trained
    # Predict on test
    preds = trained.transform(test_data)
    rmse = compute_rmse(preds, label_col="target")
    mae = compute_mae(preds, label_col="target")
    mape = compute_mape(preds, label_col="target")
    results.append({"Model": name, "RMSE": rmse, "MAE": mae, "MAPE (%)": mape})
    report(f"      RMSE: {rmse:.4f}, MAE: {mae:.4f}, MAPE: {mape:.2f}%")
    # Save model
    model_path = f"{HDFS_MODEL_DIR}/{name}"
    trained.write().overwrite().save(model_path)
    report(f"      Model saved to {model_path}")

# ------------------------------------------------------------
# 5. Inference on unseen set with inverse scaling
# ------------------------------------------------------------
report("\n[5/6] Inference on unseen data (real price conversion)...")
for name, model in trained_models.items():
    preds = model.transform(unseen_data).withColumnRenamed("prediction", f"{name}_prediction")
    # Add real price column (inverse scaled)
    preds = preds.withColumn(f"{name}_price_usd", inverse_udf(col(f"{name}_prediction")))
    # Join back Date from original X_unseen
    unseen_with_date = X_unseen.join(y_unseen, on="Date").select("Date")
    # Add row index to join? Actually predictions are in same order as unseen_data (which is same rows as X_unseen)
    # But Spark doesn't guarantee order, so we need to add an index column to both sides.
    # Simpler: we can join on the combination of all feature columns? Not safe.
    # Instead, we add a monotonically increasing ID to both DataFrames before join.
    from pyspark.sql.functions import monotonically_increasing_id
    preds_with_id = preds.withColumn("row_id", monotonically_increasing_id())
    unseen_with_date = unseen_with_date.withColumn("row_id", monotonically_increasing_id())
    final_pred = preds_with_id.join(unseen_with_date, on="row_id").drop("row_id")
    final_pred = final_pred.select("Date", f"{name}_prediction", f"{name}_price_usd")
    # Save to HDFS
    out_path = f"{HDFS_PREDICTIONS_DIR}/unseen_{name}"
    final_pred.write.mode("overwrite").parquet(out_path)
    report(f"   Predictions for {name} saved to {out_path}")
    report(f"   Sample predictions (first 3 rows):")
    final_pred.show(3, truncate=False)

# ------------------------------------------------------------
# 6. Save evaluation metrics
# ------------------------------------------------------------
report("\n[6/6] Saving evaluation metrics...")
results_df = pd.DataFrame(results)
metrics_local = f"{LOG_DIR}/mllib_metrics.csv"
results_df.to_csv(metrics_local, index=False)
upload_to_hdfs(metrics_local, f"{HDFS_EVALS_DIR}/mllib_metrics.csv")
report(f"Metrics saved to {HDFS_EVALS_DIR}/mllib_metrics.csv")
report("\nFinal Metrics Table:")
report(results_df.to_string(index=False))

# ------------------------------------------------------------
# Timing & cleanup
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
upload_to_hdfs(LOG_FILE, f"/user/wti_project/logs/{os.path.basename(LOG_FILE)}")
upload_to_hdfs(REPORT_FILE, f"/user/wti_project/logs/{os.path.basename(REPORT_FILE)}")

spark.stop()
report("\n🎉 MLlib TRAINING & INFERENCE COMPLETED")