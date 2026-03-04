"""
spark_streaming/stream_processor.py
-------------------------------------
Job Spark Structured Streaming — CryptoStream Analytics

Modifications apportées :
  - Suppression du fix Windows/Hadoop hardcodé → variable d'env configurable
  - Ajout d'un champ `bid_ask_spread` calculé dans le parsing
  - Watermark augmenté à 3 minutes pour tolérer les retards Kafka
  - Fenêtre glissante configurable via variables d'env
  - Ajout d'une agrégation MAX(trades_count) dans windowed_agg
  - Fonction write_raw_batch : filtre anti-doublons sur event_time + symbol
  - Meilleure gestion des erreurs dans process_aggregated_batch (par ligne)
  - Logs enrichis avec durée d'exécution du batch
"""

import os
import time
import logging
import psycopg2
import psycopg2.extras

# ─── Variables d'environnement configurables ──────────────────────────────────
HADOOP_HOME = os.environ.get("HADOOP_HOME", "")
if HADOOP_HOME:
    os.environ["HADOOP_HOME"]     = HADOOP_HOME
    os.environ["HADOOP_CONF_DIR"] = HADOOP_HOME

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    from_json, col, to_timestamp, avg, max, min, sum,
    count, stddev, window, expr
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
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─── Configuration (override via variables d'env) ─────────────────────────────
KAFKA_BROKER    = os.environ.get("KAFKA_BROKER",   "127.0.0.1:9092")
KAFKA_TOPIC     = os.environ.get("KAFKA_TOPIC",    "crypto-prices")
CHECKPOINT_AGG  = os.environ.get("CHECKPOINT_AGG", "/tmp/spark_checkpoint/agg")
CHECKPOINT_RAW  = os.environ.get("CHECKPOINT_RAW", "/tmp/spark_checkpoint/raw")
WINDOW_DURATION = os.environ.get("WINDOW_DURATION", "1 minute")
SLIDE_DURATION  = os.environ.get("SLIDE_DURATION",  "30 seconds")

DB_CONFIG = {
    "host":     os.environ.get("PG_HOST",     "localhost"),
    "port":     int(os.environ.get("PG_PORT", 5432)),
    "dbname":   os.environ.get("PG_DB",       "cryptostream"),
    "user":     os.environ.get("PG_USER",     "admin"),
    "password": os.environ.get("PG_PASSWORD", "admin123"),
}

# ─── Spark Session ────────────────────────────────────────────────────────────
spark = SparkSession.builder \
    .appName("CryptoStreamProcessor") \
    .config("spark.sql.shuffle.partitions", "4") \
    .config("spark.sql.streaming.statefulOperator.checkCorrectness.enabled", "false") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")
log.info(f"✅ SparkSession démarrée — version {spark.version}")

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
log.info(f"📡 Connexion Kafka : {KAFKA_BROKER} — topic : {KAFKA_TOPIC}")

raw_stream = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", KAFKA_BROKER) \
    .option("subscribe", KAFKA_TOPIC) \
    .option("startingOffsets", "latest") \
    .option("failOnDataLoss", "false") \
    .option("kafka.session.timeout.ms", "30000") \
    .load()

# ─── Parsing + Data Cleaning ──────────────────────────────────────────────────
parsed = raw_stream \
    .select(from_json(col("value").cast("string"), schema).alias("d")) \
    .select("d.*") \
    .withColumn("event_time",     to_timestamp(col("timestamp"))) \
    .withColumn("bid_ask_spread", col("ask_price") - col("bid_price")) \
    .filter(col("price") > 0) \
    .filter(col("symbol").isNotNull()) \
    .filter(col("volume") > 0) \
    .filter(col("price_change_pct").between(-50, 50)) \
    .filter(col("bid_ask_spread") >= 0)  # spread négatif = donnée corrompue

# ─── Agrégations avec Windowing ───────────────────────────────────────────────
windowed_agg = parsed \
    .withWatermark("event_time", "3 minutes") \
    .groupBy(
        window(col("event_time"), WINDOW_DURATION, SLIDE_DURATION),
        col("symbol")
    ).agg(
        avg("price").alias("avg_price"),
        max("price").alias("max_price"),
        min("price").alias("min_price"),
        sum("volume").alias("total_volume"),
        avg("price_change_pct").alias("avg_change_pct"),
        count("*").alias("tick_count"),
        stddev("price").alias("price_stddev"),
        avg("bid_ask_spread").alias("avg_spread"),   # nouveau
        max("trades_count").alias("max_trades"),     # nouveau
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
            avg_spread FLOAT, max_trades BIGINT,
            created_at TIMESTAMP DEFAULT NOW()
        );
        CREATE TABLE IF NOT EXISTS raw_ticks (
            id SERIAL PRIMARY KEY,
            event_time TIMESTAMP, symbol VARCHAR(20),
            price FLOAT, volume FLOAT, price_change_pct FLOAT,
            high_24h FLOAT, low_24h FLOAT, trades_count INT,
            created_at TIMESTAMP DEFAULT NOW(),
            UNIQUE (event_time, symbol)
        );
        CREATE INDEX IF NOT EXISTS idx_agg_symbol_time
            ON crypto_aggregates(symbol, window_start DESC);
        CREATE INDEX IF NOT EXISTS idx_raw_symbol_time
            ON raw_ticks(symbol, event_time DESC);
    """)
    conn.commit()
    cur.close()
    conn.close()
    log.info("✅ Tables PostgreSQL initialisées")


# ─── foreachBatch : ML + écriture PostgreSQL ─────────────────────────────────
def process_aggregated_batch(batch_df, batch_id: int):
    if batch_df.isEmpty():
        return

    t0   = time.time()
    rows = batch_df.collect()
    log.info(f"Batch #{batch_id} — {len(rows)} ligne(s) à traiter")

    conn = get_pg_conn()
    cur  = conn.cursor()
    ok = err = 0

    for row in rows:
        try:
            prev_price = None
            buf = __import__("ml_model").history_buffer.get(row.symbol)
            if buf:
                prev_price = buf[-1][1]

            features = make_features(
                avg_price       = row.avg_price,
                max_price       = row.max_price,
                min_price       = row.min_price,
                price_stddev    = row.price_stddev,
                avg_change_pct  = row.avg_change_pct,
                total_volume    = row.total_volume,
                tick_count      = row.tick_count,
                prev_avg_price  = prev_price,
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
                    predicted_trend, trend_label, confidence,
                    avg_spread, max_trades
                ) VALUES (%s,%s,%s, %s,%s,%s, %s,%s,%s,%s, %s,%s,%s, %s,%s)
            """, (
                row.window.start, row.window.end, row.symbol,
                row.avg_price, row.max_price, row.min_price,
                row.total_volume, row.avg_change_pct,
                row.tick_count, row.price_stddev,
                pred_label, trend_label, confidence,
                getattr(row, "avg_spread", None),
                getattr(row, "max_trades", None),
            ))
            ok += 1
        except Exception as e:
            log.error(f"  ❌ Erreur ligne {row.symbol} : {e}")
            err += 1

    conn.commit()
    cur.close()
    conn.close()
    elapsed = time.time() - t0
    log.info(f"Batch #{batch_id} — ✅ {ok} insérés, {err} erreurs — {elapsed:.2f}s")


def write_raw_batch(batch_df, batch_id: int):
    if batch_df.isEmpty():
        return

    conn = get_pg_conn()
    cur  = conn.cursor()
    ok = skipped = 0

    for row in batch_df.collect():
        try:
            # ON CONFLICT : ignore les doublons (même event_time + symbol)
            cur.execute("""
                INSERT INTO raw_ticks (
                    event_time, symbol, price, volume,
                    price_change_pct, high_24h, low_24h, trades_count
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (event_time, symbol) DO NOTHING
            """, (
                row.event_time, row.symbol, row.price, row.volume,
                row.price_change_pct, row.high_24h, row.low_24h, row.trades_count,
            ))
            if cur.rowcount > 0:
                ok += 1
            else:
                skipped += 1
        except Exception as e:
            log.warning(f"write_raw_batch erreur ({row.symbol}) : {e}")

    conn.commit()
    cur.close()
    conn.close()
    if skipped:
        log.debug(f"Raw batch #{batch_id} — {ok} insérés, {skipped} doublons ignorés")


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

log.info("✅ Queries actives — en attente de données Kafka...")
spark.streams.awaitAnyTermination()