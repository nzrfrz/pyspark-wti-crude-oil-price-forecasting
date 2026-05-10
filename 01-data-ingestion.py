"""
PySpark data ingestion + EDA + logging + timing + plain text report
- Saves a clean .txt report (named after the script) with all EDA and timings
- Logs to both console and a timestamped log file
- Overwrites HDFS output
"""

import yfinance as yf
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, dayofweek, last, first
from pyspark.sql.window import Window
from datetime import datetime
import logging
import time
import os

# ------------------------------------------------------------
# Setup logging (console + file)
# ------------------------------------------------------------
LOG_DIR = "logs"
PROJECT_DIR = "crude-oil-hdfs"
os.makedirs(LOG_DIR, exist_ok=True)
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE = f"{PROJECT_DIR}/{LOG_DIR}/ingestion_{TIMESTAMP}.log"

# Get script base name (without .py)
SCRIPT_NAME = os.path.splitext(os.path.basename(__file__))[0]
REPORT_FILE = f"{PROJECT_DIR}/{LOG_DIR}/{SCRIPT_NAME}_report.txt"

# Configure root logger
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# File handler
fh = logging.FileHandler(LOG_FILE, encoding='utf-8')
fh.setLevel(logging.INFO)
fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

# Console handler
ch = logging.StreamHandler()
ch.setLevel(logging.INFO)
ch.setFormatter(logging.Formatter('%(message)s'))

logger.addHandler(fh)
logger.addHandler(ch)

# Helper to write to both logger and report file
report_buffer = []


def report_print(msg):
  """Print to console, log file, and store in report buffer."""
  logger.info(msg)
  report_buffer.append(msg)


def flush_report():
  """Write all collected report lines to the .txt file."""
  with open(REPORT_FILE, 'w', encoding='utf-8') as f:
    f.write("\n".join(report_buffer))
  report_print(f"\n[Report saved to: {REPORT_FILE}]")


# ------------------------------------------------------------
# Start timer
# ------------------------------------------------------------
start_time = time.time()
report_print("="*60)
report_print("=== WTI & MACRO DATA INGESTION WITH SPARK + EDA ===")
report_print("="*60)

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
WTI_TICKER = "CL=F"
MACRO_TICKERS = ["DX-Y.NYB", "^GSPC", "^VIX", "^TNX"]
START_DATE = "2001-01-01"
END_DATE = datetime.today().strftime('%Y-%m-%d')
HDFS_OUTPUT_PATH = "hdfs://localhost:9000/user/wti_project/cleaned_merged_data.parquet"

report_print(f"Configuration:")
report_print(f"  WTI Ticker   : {WTI_TICKER}")
report_print(f"  Macro Tickers: {MACRO_TICKERS}")
report_print(f"  Date range   : {START_DATE} to {END_DATE}")
report_print(f"  Output HDFS  : {HDFS_OUTPUT_PATH}")

# ------------------------------------------------------------
# 2. INIT SPARK SESSION
# ------------------------------------------------------------
spark = SparkSession.builder \
    .appName("WTI_Macro_EDA_Ingestion") \
    .config("spark.sql.adaptive.enabled", "true") \
    .getOrCreate()
spark.sparkContext.setLogLevel("WARN")
report_print("Spark session created.")

# Helper: EDA summary (writes to report buffer)


def print_summary(df, stage_name):
  report_print(f"\n{'='*40}")
  report_print(f"EDA: {stage_name}")
  report_print(f"{'='*40}")

  row_count = df.count()
  report_print(f"Row count          : {row_count:,}")

  report_print("\nColumns:")
  for c in df.columns:
    dtype = df.schema[c].dataType
    nulls = df.filter(col(c).isNull()).count()
    non_nulls = row_count - nulls
    report_print(
        f"  {c:20} : {str(dtype):15} | non-null: {non_nulls:,} | nulls: {nulls}")

  report_print("\nNumerical summary (count, mean, stddev, min, max):")
  numeric_cols = [c for c in df.columns if df.schema[c].dataType.typeName() in [
      'int', 'double', 'float']]
  if numeric_cols:
    # Use a temporary StringIO to capture the show() output?
    # For simplicity, just show on console and also capture via .toPandas()
    df.select(numeric_cols).describe().show()
    describe_df = df.select(numeric_cols).describe().toPandas()
    report_print("\n" + describe_df.to_string())
  else:
    report_print("  No numeric columns to summarize.")

  report_print("\nFirst 2 rows:")
  df.show(2, truncate=False)
  report_print("\nLast 2 rows:")
  df.orderBy(col("Date").desc()).show(2, truncate=False)


# ------------------------------------------------------------
# 3. DOWNLOAD RAW DATA
# ------------------------------------------------------------
report_print("\n[1/5] Downloading data from Yahoo Finance...")
download_start = time.time()
wti_raw = yf.download(WTI_TICKER, start=START_DATE,
                      end=END_DATE, progress=False)
macro_raw = yf.download(MACRO_TICKERS, start=START_DATE,
                        end=END_DATE, group_by='column', progress=False)
download_end = time.time()
report_print(
    f"Download completed in {download_end - download_start:.2f} seconds.")

# Flatten MultiIndex
if isinstance(wti_raw.columns, pd.MultiIndex):
  wti_raw.columns = wti_raw.columns.get_level_values(0)
wti_raw = wti_raw.reset_index()

# Macro: extract Close prices and rename
if isinstance(macro_raw.columns, pd.MultiIndex):
  macro_close = macro_raw['Close'].copy()
  macro_close.columns = [col.replace('^', '') for col in macro_close.columns]
else:
  macro_close = macro_raw[['Close']].copy()
  macro_close.columns = [ticker.replace('^', '') for ticker in MACRO_TICKERS]

macro_close = macro_close.reset_index()
macro_close.rename(columns={
    'DX-Y.NYB': 'USD_Index',
    'GSPC': 'SP500',
    'VIX': 'VIX',
    'TNX': 'US10Y'
}, inplace=True)

# ------------------------------------------------------------
# 4. CONVERT TO SPARK DATAFRAMES
# ------------------------------------------------------------
report_print("\n[2/5] Converting to Spark DataFrames...")
df_wti_raw = spark.createDataFrame(wti_raw)
df_macro_raw = spark.createDataFrame(macro_close)

df_wti_raw = df_wti_raw.withColumnRenamed("Close", "Price") \
                       .withColumnRenamed("Date", "Date")
df_wti_raw = df_wti_raw.select("Date", "Price", "Open", "High", "Low")

print_summary(df_wti_raw, "RAW WTI DATA (before cleaning)")
print_summary(df_macro_raw, "RAW MACRO DATA (before cleaning)")

# ------------------------------------------------------------
# 5. CLEAN WTI DATA
# ------------------------------------------------------------
report_print("\n[3/5] Cleaning WTI data...")
clean_start = time.time()
df_wti = df_wti_raw.withColumn("Date", col("Date").cast("date"))
df_wti = df_wti.withColumn("weekday", dayofweek(col("Date")))
df_wti = df_wti.filter(~col("weekday").isin([6, 7])).drop("weekday")

null_cnt = df_wti.filter(col("Price").isNull()).count()
if null_cnt > 0:
  report_print(
      f"  - Found {null_cnt} missing Price values. Applying forward fill then backward fill...")
  window_spec = Window.orderBy("Date").rowsBetween(
      Window.unboundedPreceding, Window.currentRow)
  df_wti = df_wti.withColumn("Price", last(
      "Price", ignorenulls=True).over(window_spec))
  window_back = Window.orderBy("Date").rowsBetween(
      Window.currentRow, Window.unboundedFollowing)
  df_wti = df_wti.withColumn("Price", first(
      "Price", ignorenulls=True).over(window_back))
else:
  report_print("  - No missing Price values.")

clean_end = time.time()
report_print(
    f"WTI cleaning completed in {clean_end - clean_start:.2f} seconds.")
print_summary(df_wti, "CLEANED WTI (no weekends, missing filled)")

# ------------------------------------------------------------
# 6. CLEAN MACRO DATA
# ------------------------------------------------------------
report_print("\n[4/5] Cleaning macro data...")
macro_clean_start = time.time()
df_macro = df_macro_raw.withColumn("Date", col("Date").cast("date"))
df_macro = df_macro.withColumn("weekday", dayofweek(col("Date")))
df_macro = df_macro.filter(~col("weekday").isin([6, 7])).drop("weekday")

macro_cols = ["USD_Index", "SP500", "VIX", "US10Y"]
window_spec = Window.orderBy("Date").rowsBetween(
    Window.unboundedPreceding, Window.currentRow)
window_back = Window.orderBy("Date").rowsBetween(
    Window.currentRow, Window.unboundedFollowing)

for col_name in macro_cols:
  null_before = df_macro.filter(col(col_name).isNull()).count()
  if null_before > 0:
    report_print(f"  - {col_name}: {null_before} nulls → applying fill.")
    df_macro = df_macro.withColumn(col_name, last(
        col_name, ignorenulls=True).over(window_spec))
    df_macro = df_macro.withColumn(col_name, first(
        col_name, ignorenulls=True).over(window_back))

macro_clean_end = time.time()
report_print(
    f"Macro cleaning completed in {macro_clean_end - macro_clean_start:.2f} seconds.")
print_summary(df_macro, "CLEANED MACRO DATA")

# ------------------------------------------------------------
# 7. JOIN AND FINALIZE
# ------------------------------------------------------------
report_print("\n[5/5] Merging WTI and macro data...")
join_start = time.time()
df_merged = df_wti.join(df_macro, on="Date", how="inner")
df_final = df_merged.dropna()
join_end = time.time()
report_print(f"Join completed in {join_end - join_start:.2f} seconds.")

print_summary(df_final, "FINAL MERGED DATA (WTI + Macro)")

# ------------------------------------------------------------
# 8. SAVE TO HDFS
# ------------------------------------------------------------
report_print(f"\nSaving final dataset to HDFS: {HDFS_OUTPUT_PATH}")
write_start = time.time()
df_final.write.mode("overwrite").parquet(HDFS_OUTPUT_PATH)
write_end = time.time()
report_print(f"Write completed in {write_end - write_start:.2f} seconds.")

# Verification
report_print("\n✅ Verification - reading back first 2 rows from HDFS:")
df_check = spark.read.parquet(HDFS_OUTPUT_PATH)
df_check.show(2, truncate=False)

# ------------------------------------------------------------
# 9. FINAL TIMING SUMMARY
# ------------------------------------------------------------
total_end = time.time()
total_time = total_end - start_time
hours = int(total_time // 3600)
minutes = int((total_time % 3600) // 60)
seconds = total_time % 60

report_print("\n" + "="*60)
report_print("TIMING SUMMARY")
report_print("="*60)
report_print(
    f"Total execution time         : {hours}h {minutes}m {seconds:.2f}s")
report_print(
    f"  - Download                 : {download_end - download_start:.2f}s")
report_print(f"  - WTI cleaning             : {clean_end - clean_start:.2f}s")
report_print(
    f"  - Macro cleaning           : {macro_clean_end - macro_clean_start:.2f}s")
report_print(f"  - Join                     : {join_end - join_start:.2f}s")
report_print(f"  - Write to HDFS            : {write_end - write_start:.2f}s")
report_print(f"Log saved to: {LOG_FILE}")
report_print("INGESTION COMPLETED SUCCESSFULLY")

# Write the report buffer to the .txt file
flush_report()

# ------------------------------------------------------------
# Upload local logs/reports to HDFS for web UI access
# ------------------------------------------------------------
def upload_to_hdfs(local_path, hdfs_path):
    import subprocess
    subprocess.run(f"hdfs dfs -mkdir -p {os.path.dirname(hdfs_path)}", shell=True, capture_output=True)
    result = subprocess.run(f"hdfs dfs -copyFromLocal -f {local_path} {hdfs_path}", shell=True, capture_output=True, text=True)
    if result.returncode == 0:
        report_print(f"[HDFS] Uploaded {os.path.basename(local_path)} -> {hdfs_path}")
    else:
        report_print(f"[HDFS] Upload failed for {local_path}: {result.stderr}")

# Strip the scheme for hdfs command
hdfs_log_path = f"/user/wti_project/logs/{os.path.basename(LOG_FILE)}"
hdfs_report_path = f"/user/wti_project/logs/{os.path.basename(REPORT_FILE)}"

upload_to_hdfs(LOG_FILE, hdfs_log_path)
upload_to_hdfs(REPORT_FILE, hdfs_report_path)

report_print("\n✅ Logs and reports also saved to HDFS under /user/wti_project/logs/")
report_print(f"   View via: http://localhost:9870 (Browse directory /user/wti_project/logs)")

# spark.stop()
