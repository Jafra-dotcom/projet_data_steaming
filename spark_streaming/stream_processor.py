import os
import sys
import logging
import psycopg2
import psycopg2.extras

# ─── Fix Windows / Hadoop ─────────────────────────────────────────────────────
os.environ["HADOOP_HOME"]    = "C:\\hadoop"
os.environ["HADOOP_CONF_DIR"] = "C:\\hadoop"

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    from_json, col, to_timestamp, avg, max, min, sum,
    count, stddev, window
)
from pyspark.sql.types import (
    StructType, StructField,
    StringType, DoubleType, LongType
)

from ml_model import make_features, classify_trend, get_label_name

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [SPARK] %(levelname)s — %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

# ─── Configuration ────────────────────────────────────────────────────────────
KAFKA_BROKER = "127.0.0.1:9092"
KAFKA_TOPIC  = "crypto-prices"

DB_CONFIG = {
    "host":     "localhost",
    "port":     5432,
    "dbname":   "cryptostream",
    "user":     "admin",
    "password": "admin123",
}

CHECKPOINT_AGG = "C:/tmp/spark_checkpoint/agg"
CHECKPOINT_RAW = "C:/tmp/spark_checkpoint/raw"

# ─── Spark Session ────────────────────────────────────────────────────────────
spark = SparkSession.builder \
    .appName("CryptoStreamProcessor") \
    .config("spark.sql.shuffle.partitions", "2") \
    .config("spark.hadoop.io.native.lib.available", "false") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

# ─── Schéma JSON ──────────────────────────────────────────────────────────────
schema = StructType([
    StructField("timestamp",        StringType()),
    StructField("symbol",           StringType()),
    StructField("price",            DoubleType()),
    StructField("volume",           DoubleType()),
    StructField("quote_volume",     DoubleType()),
    StructField("price_change_pct", DoubleType()),
    StructField("price_change_abs", DoubleType()),
    StructField("high_24h",         DoubleType()),
    StructField("low_24h",          DoubleType()),
    StructField("open_price",       DoubleType()),
    StructField("trades_count",     LongType()),
    StructField("bid_price",        DoubleType()),
    StructField("ask_price",        DoubleType()),
])

# ─── Lecture Kafka ────────────────────────────────────────────────────────────
log.info(f"📡 Connexion à Kafka : {KAFKA_BROKER} — topic : {KAFKA_TOPIC}")

raw_stream = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", KAFKA_BROKER) \
    .option("subscribe", KAFKA_TOPIC) \
    .option("startingOffsets", "latest") \
    .option("failOnDataLoss", "false") \
    .load()

# ─── Parsing + Data Cleaning ──────────────────────────────────────────────────
parsed = raw_stream \
    .select(from_json(col("value").cast("string"), schema).alias("d")) \
    .select("d.*") \
    .withColumn("event_time", to_timestamp(col("timestamp"))) \
    .filter(col("price") > 0) \
    .filter(col("symbol").isNotNull()) \
    .filter(col("volume") > 0) \
    .filter(col("price_change_pct").between(-50, 50))

# ─── Agrégations avec Windowing ───────────────────────────────────────────────
windowed_agg = parsed \
    .withWatermark("event_time", "2 minutes") \
    .groupBy(
        window(col("event_time"), "1 minute", "30 seconds"),
        col("symbol")
    ).agg(
        avg("price").alias("avg_price"),
        max("price").alias("max_price"),
        min("price").alias("min_price"),
        sum("volume").alias("total_volume"),
        avg("price_change_pct").alias("avg_change_pct"),
        count("*").alias("tick_count"),
        stddev("price").alias("price_stddev"),
    )

# ─── PostgreSQL helpers ───────────────────────────────────────────────────────
def get_pg_conn():
    return psycopg2.connect(**DB_CONFIG)

def init_db():
    conn = get_pg_conn()
    cur  = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS crypto_aggregates (
            id SERIAL PRIMARY KEY,
            window_start TIMESTAMP, window_end TIMESTAMP, symbol VARCHAR(20),
            avg_price FLOAT, max_price FLOAT, min_price FLOAT,
            total_volume FLOAT, avg_change_pct FLOAT, tick_count INT,
            price_stddev FLOAT, predicted_trend INT,
            trend_label VARCHAR(20), confidence FLOAT,
            created_at TIMESTAMP DEFAULT NOW()
        );
        CREATE TABLE IF NOT EXISTS raw_ticks (
            id SERIAL PRIMARY KEY,
            event_time TIMESTAMP, symbol VARCHAR(20),
            price FLOAT, volume FLOAT, price_change_pct FLOAT,
            high_24h FLOAT, low_24h FLOAT, trades_count INT,
            created_at TIMESTAMP DEFAULT NOW()
        );
    """)
    conn.commit()
    cur.close()
    conn.close()
    log.info("✅ Tables PostgreSQL prêtes")

# ─── foreachBatch : ML + écriture PostgreSQL ─────────────────────────────────
def process_aggregated_batch(batch_df, batch_id):
    if batch_df.isEmpty():
        return

    rows = batch_df.collect()
    log.info(f"Batch #{batch_id} — {len(rows)} ligne(s)")

    conn = get_pg_conn()
    cur  = conn.cursor()

    for row in rows:
        features = make_features(
            avg_price      = row.avg_price,
            max_price      = row.max_price,
            min_price      = row.min_price,
            price_stddev   = row.price_stddev,
            avg_change_pct = row.avg_change_pct,
            total_volume   = row.total_volume,
            tick_count     = row.tick_count,
        )
        pred_label, confidence = classify_trend(
            symbol    = row.symbol,
            features  = features,
            avg_price = row.avg_price,
        )
        trend_label = get_label_name(pred_label)

        cur.execute("""
            INSERT INTO crypto_aggregates (
                window_start, window_end, symbol,
                avg_price, max_price, min_price,
                total_volume, avg_change_pct, tick_count, price_stddev,
                predicted_trend, trend_label, confidence
            ) VALUES (%s,%s,%s, %s,%s,%s, %s,%s,%s,%s, %s,%s,%s)
        """, (
            row.window.start, row.window.end, row.symbol,
            row.avg_price, row.max_price, row.min_price,
            row.total_volume, row.avg_change_pct,
            row.tick_count, row.price_stddev,
            pred_label, trend_label, confidence,
        ))

    conn.commit()
    cur.close()
    conn.close()
    log.info(f"Batch #{batch_id} — ✅ PostgreSQL OK")


def write_raw_batch(batch_df, batch_id):
    if batch_df.isEmpty():
        return
    conn = get_pg_conn()
    cur  = conn.cursor()
    for row in batch_df.collect():
        cur.execute("""
            INSERT INTO raw_ticks (
                event_time, symbol, price, volume,
                price_change_pct, high_24h, low_24h, trades_count
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
        """, (
            row.event_time, row.symbol, row.price, row.volume,
            row.price_change_pct, row.high_24h, row.low_24h, row.trades_count,
        ))
    conn.commit()
    cur.close()
    conn.close()

# ─── Init DB + Démarrage ──────────────────────────────────────────────────────
init_db()

log.info("🚀 Démarrage des queries Spark Streaming...")

query_agg = windowed_agg.writeStream \
    .foreachBatch(process_aggregated_batch) \
    .outputMode("update") \
    .trigger(processingTime="30 seconds") \
    .option("checkpointLocation", CHECKPOINT_AGG) \
    .start()

query_raw = parsed.writeStream \
    .foreachBatch(write_raw_batch) \
    .outputMode("append") \
    .trigger(processingTime="15 seconds") \
    .option("checkpointLocation", CHECKPOINT_RAW) \
    .start()

log.info("✅ Queries actives — en attente de données...")
spark.streams.awaitAnyTermination()