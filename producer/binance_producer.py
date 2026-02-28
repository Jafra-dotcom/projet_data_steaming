"""
producer/binance_producer.py
----------------------------
Consomme l'API publique Binance (sans clé API) et publie les données
de prix en temps réel sur le topic Kafka 'crypto-prices'.

Données collectées toutes les 10 secondes pour 5 cryptos :
BTC, ETH, BNB, SOL, XRP
"""

import json
import time
import logging
import requests
from kafka import KafkaProducer
from kafka.errors import KafkaError
from datetime import datetime, timezone

# ─── Configuration ────────────────────────────────────────────────────────────
KAFKA_BROKER = "localhost:9092"
TOPIC        = "crypto-prices"
SYMBOLS      = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT"]
POLL_INTERVAL = 10  # secondes

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [PRODUCER] %(levelname)s — %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

# ─── Kafka Producer ───────────────────────────────────────────────────────────
def create_producer():
    """Crée et retourne un KafkaProducer avec retry."""
    for attempt in range(5):
        try:
            producer = KafkaProducer(
                bootstrap_servers=KAFKA_BROKER,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                key_serializer=lambda k: k.encode("utf-8"),
                acks="all",
                retries=3,
            )
            log.info(f"✅ Connecté à Kafka sur {KAFKA_BROKER}")
            return producer
        except KafkaError as e:
            log.warning(f"⚠️  Tentative {attempt+1}/5 échouée : {e}")
            time.sleep(5)
    raise RuntimeError("❌ Impossible de se connecter à Kafka après 5 tentatives.")


# ─── Fetch Binance API ────────────────────────────────────────────────────────
def fetch_ticker_data():
    """
    Récupère les données 24h ticker de Binance pour les symboles cibles.
    API publique, sans authentification requise.
    """
    url = "https://api.binance.com/api/v3/ticker/24hr"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        all_tickers = response.json()
        return {
            item["symbol"]: item
            for item in all_tickers
            if item["symbol"] in SYMBOLS
        }
    except requests.RequestException as e:
        log.error(f"Erreur API Binance : {e}")
        return {}


def build_record(symbol: str, data: dict) -> dict:
    """Construit le dictionnaire de données à envoyer sur Kafka."""
    return {
        "timestamp":         datetime.now(timezone.utc).isoformat(),
        "symbol":            symbol,
        "price":             float(data["lastPrice"]),
        "volume":            float(data["volume"]),
        "quote_volume":      float(data["quoteVolume"]),
        "price_change_pct":  float(data["priceChangePercent"]),
        "price_change_abs":  float(data["priceChange"]),
        "high_24h":          float(data["highPrice"]),
        "low_24h":           float(data["lowPrice"]),
        "open_price":        float(data["openPrice"]),
        "trades_count":      int(data["count"]),
        "bid_price":         float(data["bidPrice"]),
        "ask_price":         float(data["askPrice"]),
    }


# ─── Main Loop ────────────────────────────────────────────────────────────────
def produce():
    producer = create_producer()
    log.info(f"🚀 Démarrage du producer — symbols : {SYMBOLS}")
    log.info(f"📡 Polling toutes les {POLL_INTERVAL} secondes")

    iteration = 0
    while True:
        iteration += 1
        log.info(f"--- Itération #{iteration} ---")

        tickers = fetch_ticker_data()
        if not tickers:
            log.warning("Aucune donnée reçue, nouvelle tentative dans 10s...")
            time.sleep(POLL_INTERVAL)
            continue

        sent_count = 0
        for symbol, data in tickers.items():
            try:
                record = build_record(symbol, data)
                producer.send(
                    TOPIC,
                    key=symbol,
                    value=record
                )
                log.info(
                    f"  ✉️  {symbol:<10} "
                    f"prix={record['price']:>12,.2f} $ | "
                    f"variation={record['price_change_pct']:>+6.2f}% | "
                    f"vol={record['volume']:>14,.0f}"
                )
                sent_count += 1
            except Exception as e:
                log.error(f"  ❌ Erreur envoi {symbol} : {e}")

        producer.flush()
        log.info(f"  ✅ {sent_count}/{len(SYMBOLS)} messages envoyés sur '{TOPIC}'")
        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    produce()
