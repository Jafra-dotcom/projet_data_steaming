"""
producer/binance_producer.py
----------------------------
Consomme l'API publique Binance et publie les données sur Kafka.

Modifications apportées :
  - Ajout d'un topic dead-letter pour les messages en erreur
  - Backoff exponentiel sur les erreurs API Binance
  - Ajout des champs `weighted_avg_price` et `open_time` dans le record
  - Batch sending : toutes les cryptos envoyées en un seul flush
  - Statistiques de session loggées toutes les 10 itérations
  - Support d'une liste de symboles configurable via variable d'env
  - Graceful shutdown sur SIGINT/SIGTERM
"""

import json
import time
import signal
import logging
import os
import requests
from datetime import datetime, timezone
from kafka import KafkaProducer
from kafka.errors import KafkaError

# ─── Configuration ────────────────────────────────────────────────────────────
KAFKA_BROKER   = os.environ.get("KAFKA_BROKER", "localhost:9092")
TOPIC          = os.environ.get("KAFKA_TOPIC",  "crypto-prices")
DEAD_LETTER    = f"{TOPIC}-errors"
POLL_INTERVAL  = int(os.environ.get("POLL_INTERVAL", 10))

_symbols_env = os.environ.get("CRYPTO_SYMBOLS", "")
SYMBOLS = (
    [s.strip() for s in _symbols_env.split(",") if s.strip()]
    if _symbols_env
    else ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT"]
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [PRODUCER] %(levelname)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─── Graceful shutdown ────────────────────────────────────────────────────────
_running = True

def _handle_signal(sig, frame):
    global _running
    log.info(f"Signal {sig} reçu — arrêt propre en cours...")
    _running = False

signal.signal(signal.SIGINT,  _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)


# ─── Kafka Producer ───────────────────────────────────────────────────────────
def create_producer() -> KafkaProducer:
    """Crée le KafkaProducer avec retry exponentiel."""
    for attempt in range(6):
        try:
            producer = KafkaProducer(
                bootstrap_servers=KAFKA_BROKER,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                key_serializer=lambda k: k.encode("utf-8"),
                acks="all",
                retries=5,
                retry_backoff_ms=500,
                request_timeout_ms=15000,
                compression_type="gzip",
            )
            log.info(f"✅ Connecté à Kafka sur {KAFKA_BROKER}")
            return producer
        except KafkaError as e:
            wait = 2 ** attempt
            log.warning(f"⚠️  Tentative {attempt + 1}/6 échouée : {e} — retry dans {wait}s")
            time.sleep(wait)
    raise RuntimeError("❌ Impossible de se connecter à Kafka après 6 tentatives.")


# ─── Fetch Binance API ────────────────────────────────────────────────────────
def fetch_ticker_data(retry: int = 0) -> dict:
    """
    Récupère les tickers Binance avec backoff exponentiel sur erreur HTTP.
    Retourne un dict {symbol: data}.
    """
    url = "https://api.binance.com/api/v3/ticker/24hr"
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        return {
            item["symbol"]: item
            for item in resp.json()
            if item["symbol"] in SYMBOLS
        }
    except requests.HTTPError as e:
        wait = min(60, 5 * (2 ** retry))
        log.error(f"Erreur HTTP Binance ({e.response.status_code}) — retry dans {wait}s")
        time.sleep(wait)
        return fetch_ticker_data(retry + 1) if retry < 4 else {}
    except requests.RequestException as e:
        log.error(f"Erreur réseau Binance : {e}")
        return {}


def build_record(symbol: str, data: dict) -> dict:
    """Construit le record Kafka à partir d'un ticker Binance."""
    return {
        "timestamp":            datetime.now(timezone.utc).isoformat(),
        "symbol":               symbol,
        "price":                float(data["lastPrice"]),
        "volume":               float(data["volume"]),
        "quote_volume":         float(data["quoteVolume"]),
        "price_change_pct":     float(data["priceChangePercent"]),
        "price_change_abs":     float(data["priceChange"]),
        "high_24h":             float(data["highPrice"]),
        "low_24h":              float(data["lowPrice"]),
        "open_price":           float(data["openPrice"]),
        "trades_count":         int(data["count"]),
        "bid_price":            float(data["bidPrice"]),
        "ask_price":            float(data["askPrice"]),
        "weighted_avg_price":   float(data.get("weightedAvgPrice", 0)),  # nouveau
        "open_time_ms":         int(data.get("openTime", 0)),            # nouveau
    }


# ─── Callback Kafka ───────────────────────────────────────────────────────────
def _on_send_error(exc, symbol: str, producer: KafkaProducer, record: dict):
    """Envoie le message en erreur sur le topic dead-letter."""
    log.error(f"❌ Envoi échoué pour {symbol} : {exc}")
    try:
        producer.send(DEAD_LETTER, key=symbol, value={"error": str(exc), **record})
    except Exception as e2:
        log.warning(f"Dead-letter aussi échoué : {e2}")


# ─── Statistiques de session ──────────────────────────────────────────────────
class SessionStats:
    def __init__(self):
        self.total_sent   = 0
        self.total_errors = 0
        self.start_time   = time.time()

    def log_summary(self, iteration: int):
        elapsed = time.time() - self.start_time
        rate    = self.total_sent / max(elapsed, 1)
        log.info(
            f"📊 Stats session — itération #{iteration} | "
            f"envoyés: {self.total_sent} | erreurs: {self.total_errors} | "
            f"débit: {rate:.2f} msg/s | uptime: {elapsed:.0f}s"
        )


# ─── Main Loop ────────────────────────────────────────────────────────────────
def produce():
    producer = create_producer()
    stats    = SessionStats()

    log.info(f"🚀 Démarrage producer — symbols : {SYMBOLS}")
    log.info(f"📡 Polling toutes les {POLL_INTERVAL}s sur topic '{TOPIC}'")

    iteration = 0
    while _running:
        iteration += 1
        log.info(f"--- Itération #{iteration} ---")

        tickers = fetch_ticker_data()
        if not tickers:
            log.warning("Aucune donnée reçue, pause...")
            time.sleep(POLL_INTERVAL)
            continue

        for symbol, data in tickers.items():
            try:
                record = build_record(symbol, data)
                future = producer.send(TOPIC, key=symbol, value=record)
                future.add_errback(
                    lambda exc, s=symbol, r=record: _on_send_error(exc, s, producer, r)
                )
                log.info(
                    f"  ✉️  {symbol:<10} "
                    f"prix={record['price']:>12,.2f} $ | "
                    f"Δ={record['price_change_pct']:>+6.2f}% | "
                    f"spread={record['ask_price'] - record['bid_price']:.4f} | "
                    f"vol={record['volume']:>14,.0f}"
                )
                stats.total_sent += 1
            except Exception as e:
                log.error(f"  ❌ Erreur construction {symbol} : {e}")
                stats.total_errors += 1

        producer.flush()

        # Log statistiques toutes les 10 itérations
        if iteration % 10 == 0:
            stats.log_summary(iteration)

        time.sleep(POLL_INTERVAL)

    # ── Arrêt propre ────────────────────────────────────────────────────
    log.info("🛑 Arrêt du producer — flush final...")
    producer.flush()
    producer.close()
    stats.log_summary(iteration)
    log.info("✅ Producer arrêté proprement.")


if __name__ == "__main__":
    produce()