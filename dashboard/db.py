"""
dashboard/db.py
----------------
Couche d'accès aux données PostgreSQL pour le dashboard Streamlit.
Toutes les requêtes utilisent psycopg2 avec RealDictCursor
pour retourner des listes de dictionnaires.
"""

import logging
import psycopg2
import psycopg2.extras

log = logging.getLogger(__name__)

DB_CONFIG = {
    "host":     "localhost",
    "port":     5432,
    "dbname":   "cryptostream",
    "user":     "admin",
    "password": "admin123",
}


def get_conn():
    """Retourne une connexion PostgreSQL avec RealDictCursor."""
    return psycopg2.connect(**DB_CONFIG, cursor_factory=psycopg2.extras.RealDictCursor)


# ─── KPIs temps réel ─────────────────────────────────────────────────────────
def get_latest_prices() -> list[dict]:
    """
    Dernière valeur connue pour chaque symbole.
    Utilisé pour les métriques KPI en haut du dashboard.
    """
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT DISTINCT ON (symbol)
                        symbol,
                        avg_price,
                        avg_change_pct,
                        trend_label,
                        confidence,
                        window_start
                    FROM crypto_aggregates
                    ORDER BY symbol, window_start DESC
                """)
                return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        log.error(f"get_latest_prices : {e}")
        return []


# ─── Historique des prix ──────────────────────────────────────────────────────
def get_price_history(symbol: str, limit: int = 60) -> list[dict]:
    """
    Historique des agrégats pour un symbole donné.
    Retourné en ordre chronologique (le plus ancien en premier).
    """
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT
                        window_start,
                        window_end,
                        avg_price,
                        max_price,
                        min_price,
                        price_stddev,
                        avg_change_pct,
                        total_volume,
                        trend_label,
                        confidence,
                        predicted_trend
                    FROM crypto_aggregates
                    WHERE symbol = %s
                    ORDER BY window_start DESC
                    LIMIT %s
                """, (symbol, limit))
                rows = cur.fetchall()
                return [dict(r) for r in reversed(rows)]
    except Exception as e:
        log.error(f"get_price_history({symbol}) : {e}")
        return []


# ─── Agrégats multi-symboles ──────────────────────────────────────────────────
def get_aggregates(hours: int = 1) -> list[dict]:
    """
    Tous les agrégats des N dernières heures (tous symboles).
    Utilisé pour les graphiques de volume et volatilité.
    """
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT
                        symbol,
                        window_start,
                        total_volume,
                        price_stddev,
                        trend_label,
                        avg_price
                    FROM crypto_aggregates
                    WHERE window_start >= NOW() - INTERVAL '%s hours'
                    ORDER BY window_start ASC
                """, (hours,))
                return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        log.error(f"get_aggregates(hours={hours}) : {e}")
        return []


# ─── Ticks bruts ─────────────────────────────────────────────────────────────
def get_raw_ticks(symbol: str, limit: int = 100) -> list[dict]:
    """
    Ticks bruts pour un symbole (après cleaning Spark).
    Utilisé pour le graphique de prix haute fréquence.
    """
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT event_time, price, volume, price_change_pct
                    FROM raw_ticks
                    WHERE symbol = %s
                    ORDER BY event_time DESC
                    LIMIT %s
                """, (symbol, limit))
                rows = cur.fetchall()
                return [dict(r) for r in reversed(rows)]
    except Exception as e:
        log.error(f"get_raw_ticks({symbol}) : {e}")
        return []


# ─── Statistiques du modèle ML ───────────────────────────────────────────────
def get_model_stats() -> list[dict]:
    """
    Distribution des prédictions par symbole sur la dernière heure.
    Utilisé pour évaluer la qualité du classifieur.
    """
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT
                        symbol,
                        trend_label,
                        COUNT(*) AS count,
                        AVG(confidence) AS avg_confidence
                    FROM crypto_aggregates
                    WHERE window_start >= NOW() - INTERVAL '1 hour'
                      AND trend_label != 'En apprentissage'
                    GROUP BY symbol, trend_label
                    ORDER BY symbol, trend_label
                """)
                return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        log.error(f"get_model_stats : {e}")
        return []


# ─── Santé de la pipeline ─────────────────────────────────────────────────────
def get_pipeline_health() -> dict:
    """
    Retourne des indicateurs de santé de la pipeline :
    - nombre total de ticks reçus
    - dernier tick reçu
    - nombre d'agrégats calculés
    """
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) AS total FROM raw_ticks")
                total_ticks = cur.fetchone()["total"]

                cur.execute("SELECT MAX(event_time) AS last_tick FROM raw_ticks")
                last_tick = cur.fetchone()["last_tick"]

                cur.execute("SELECT COUNT(*) AS total FROM crypto_aggregates")
                total_agg = cur.fetchone()["total"]

                return {
                    "total_ticks":   total_ticks,
                    "last_tick":     last_tick,
                    "total_aggregates": total_agg,
                }
    except Exception as e:
        log.error(f"get_pipeline_health : {e}")
        return {}
