"""
dashboard/db.py
----------------
Couche d'accès aux données PostgreSQL pour le dashboard Streamlit.
Utilise psycopg2 avec RealDictCursor + connection pooling simple.

Modifications :
  - Ajout d'un système de retry sur connexion
  - Nouvelle fonction get_correlation_data()
  - Nouvelle fonction get_alert_history()
  - get_aggregates() supporte maintenant un filtre par symboles
  - Meilleure gestion des erreurs avec contexte
"""

import logging
import time
from contextlib import contextmanager
from typing import Optional

import psycopg2
import psycopg2.extras
import psycopg2.pool

log = logging.getLogger(__name__)

DB_CONFIG = {
    "host":     "localhost",
    "port":     5432,
    "dbname":   "cryptostream",
    "user":     "admin",
    "password": "admin123",
    "connect_timeout": 5,
}

# ─── Pool de connexions ───────────────────────────────────────────────────────
_pool: Optional[psycopg2.pool.SimpleConnectionPool] = None

def _get_pool() -> psycopg2.pool.SimpleConnectionPool:
    global _pool
    if _pool is None or _pool.closed:
        _pool = psycopg2.pool.SimpleConnectionPool(
            minconn=1, maxconn=5, **DB_CONFIG,
            cursor_factory=psycopg2.extras.RealDictCursor
        )
    return _pool


@contextmanager
def get_conn():
    """Context manager avec retry automatique (3 tentatives)."""
    pool = _get_pool()
    conn = None
    for attempt in range(3):
        try:
            conn = pool.getconn()
            yield conn
            return
        except psycopg2.OperationalError as e:
            log.warning(f"Connexion échouée (tentative {attempt + 1}/3) : {e}")
            if conn:
                pool.putconn(conn, close=True)
                conn = None
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError("Impossible de se connecter à PostgreSQL après 3 tentatives.")
    if conn:
        pool.putconn(conn)


# ─── KPIs temps réel ─────────────────────────────────────────────────────────
def get_latest_prices() -> list[dict]:
    """Dernière valeur connue pour chaque symbole (KPI cards)."""
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT DISTINCT ON (symbol)
                        symbol,
                        avg_price,
                        min_price,
                        max_price,
                        avg_change_pct,
                        trend_label,
                        confidence,
                        tick_count,
                        window_start
                    FROM crypto_aggregates
                    ORDER BY symbol, window_start DESC
                """)
                return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        log.error(f"get_latest_prices : {e}", exc_info=True)
        return []


# ─── Historique des prix ──────────────────────────────────────────────────────
def get_price_history(symbol: str, limit: int = 60) -> list[dict]:
    """
    Historique des agrégats pour un symbole, ordre chronologique.
    Inclut désormais tick_count pour le graphique de volume/fenêtre.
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
                        tick_count,
                        trend_label,
                        confidence,
                        predicted_trend
                    FROM crypto_aggregates
                    WHERE symbol = %s
                    ORDER BY window_start DESC
                    LIMIT %s
                """, (symbol, limit))
                return [dict(r) for r in reversed(cur.fetchall())]
    except Exception as e:
        log.error(f"get_price_history({symbol}) : {e}", exc_info=True)
        return []


# ─── Agrégats multi-symboles ──────────────────────────────────────────────────
def get_aggregates(hours: int = 1, symbols: list[str] | None = None) -> list[dict]:
    """
    Agrégats des N dernières heures.
    Paramètre `symbols` optionnel pour filtrer sur un sous-ensemble.
    """
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                if symbols:
                    placeholders = ",".join(["%s"] * len(symbols))
                    cur.execute(f"""
                        SELECT symbol, window_start, total_volume,
                               price_stddev, trend_label, avg_price, avg_change_pct
                        FROM crypto_aggregates
                        WHERE window_start >= NOW() - INTERVAL '{hours} hours'
                          AND symbol IN ({placeholders})
                        ORDER BY window_start ASC
                    """, symbols)
                else:
                    cur.execute(f"""
                        SELECT symbol, window_start, total_volume,
                               price_stddev, trend_label, avg_price, avg_change_pct
                        FROM crypto_aggregates
                        WHERE window_start >= NOW() - INTERVAL '{hours} hours'
                        ORDER BY window_start ASC
                    """)
                return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        log.error(f"get_aggregates(hours={hours}) : {e}", exc_info=True)
        return []


# ─── Ticks bruts ─────────────────────────────────────────────────────────────
def get_raw_ticks(symbol: str, limit: int = 100) -> list[dict]:
    """Ticks bruts haute fréquence pour un symbole (ordre chrono)."""
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT event_time, price, volume,
                           price_change_pct, high_24h, low_24h
                    FROM raw_ticks
                    WHERE symbol = %s
                    ORDER BY event_time DESC
                    LIMIT %s
                """, (symbol, limit))
                return [dict(r) for r in reversed(cur.fetchall())]
    except Exception as e:
        log.error(f"get_raw_ticks({symbol}) : {e}", exc_info=True)
        return []


# ─── Statistiques du modèle ML ───────────────────────────────────────────────
def get_model_stats() -> list[dict]:
    """Distribution des prédictions par symbole sur la dernière heure."""
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT
                        symbol,
                        trend_label,
                        COUNT(*) AS count,
                        AVG(confidence)      AS avg_confidence,
                        MIN(confidence)      AS min_confidence,
                        MAX(confidence)      AS max_confidence
                    FROM crypto_aggregates
                    WHERE window_start >= NOW() - INTERVAL '1 hour'
                      AND trend_label != 'En apprentissage'
                    GROUP BY symbol, trend_label
                    ORDER BY symbol, trend_label
                """)
                return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        log.error(f"get_model_stats : {e}", exc_info=True)
        return []


# ─── NOUVEAU : Corrélation inter-symboles ─────────────────────────────────────
def get_correlation_data(hours: int = 2) -> dict[str, list]:
    """
    Retourne un dict { symbol: [avg_price, ...] } aligné sur les mêmes
    fenêtres temporelles — utilisé pour calculer la matrice de corrélation.
    """
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(f"""
                    SELECT symbol, window_start, avg_price
                    FROM crypto_aggregates
                    WHERE window_start >= NOW() - INTERVAL '{hours} hours'
                    ORDER BY symbol, window_start
                """)
                rows = cur.fetchall()
                result: dict[str, list] = {}
                for r in rows:
                    result.setdefault(r["symbol"], []).append(
                        {"ts": r["window_start"], "price": r["avg_price"]}
                    )
                return result
    except Exception as e:
        log.error(f"get_correlation_data : {e}", exc_info=True)
        return {}


# ─── NOUVEAU : Historique des alertes de variation brusque ───────────────────
def get_price_alerts(threshold_pct: float = 1.5, limit: int = 20) -> list[dict]:
    """
    Retourne les fenêtres où |avg_change_pct| dépasse le seuil donné.
    Utilisé pour la section "Alertes" du dashboard.
    """
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT symbol, window_start, avg_price,
                           avg_change_pct, trend_label, confidence
                    FROM crypto_aggregates
                    WHERE ABS(avg_change_pct) >= %s
                    ORDER BY window_start DESC
                    LIMIT %s
                """, (threshold_pct, limit))
                return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        log.error(f"get_price_alerts : {e}", exc_info=True)
        return []


# ─── Santé de la pipeline ─────────────────────────────────────────────────────
def get_pipeline_health() -> dict:
    """Indicateurs de santé : ticks reçus, dernier tick, agrégats calculés."""
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) AS total FROM raw_ticks")
                total_ticks = cur.fetchone()["total"]

                cur.execute("SELECT MAX(event_time) AS last_tick FROM raw_ticks")
                last_tick = cur.fetchone()["last_tick"]

                cur.execute("SELECT COUNT(*) AS total FROM crypto_aggregates")
                total_agg = cur.fetchone()["total"]

                # Nouveau : calcul du lag moyen (secondes entre ticks)
                cur.execute("""
                    SELECT EXTRACT(EPOCH FROM (MAX(event_time) - MIN(event_time)))
                           / NULLIF(COUNT(*) - 1, 0) AS avg_lag_s
                    FROM (
                        SELECT event_time FROM raw_ticks
                        ORDER BY event_time DESC LIMIT 20
                    ) sub
                """)
                avg_lag = cur.fetchone()["avg_lag_s"]

                return {
                    "total_ticks":       total_ticks,
                    "last_tick":         last_tick,
                    "total_aggregates":  total_agg,
                    "avg_tick_lag_s":    round(avg_lag, 2) if avg_lag else None,
                }
    except Exception as e:
        log.error(f"get_pipeline_health : {e}", exc_info=True)
        return {}