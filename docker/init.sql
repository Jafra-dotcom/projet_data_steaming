-- ─── CryptoStream Analytics — Init PostgreSQL ────────────────────────────────
-- Modifications :
--   - Ajout colonnes avg_spread et max_trades dans crypto_aggregates
--   - Contrainte UNIQUE sur raw_ticks (event_time, symbol) pour éviter les doublons
--   - Table alerts pour historique des alertes générées
--   - Index supplémentaires pour les requêtes dashboard
--   - Vue matérialisée crypto_latest pour les KPI (optionnel, commentée)

-- ─── Table principale des agrégats Spark ─────────────────────────────────────
CREATE TABLE IF NOT EXISTS crypto_aggregates (
    id              SERIAL PRIMARY KEY,
    window_start    TIMESTAMP NOT NULL,
    window_end      TIMESTAMP NOT NULL,
    symbol          VARCHAR(20) NOT NULL,
    avg_price       FLOAT,
    max_price       FLOAT,
    min_price       FLOAT,
    total_volume    FLOAT,
    avg_change_pct  FLOAT,
    tick_count      INT,
    price_stddev    FLOAT,
    predicted_trend INT,           -- 0=baisse, 1=stable, 2=hausse
    trend_label     VARCHAR(25),   -- "HAUSSE ↑", "STABLE →", "BAISSE ↓"
    confidence      FLOAT,         -- probabilité max du classifieur
    avg_spread      FLOAT,         -- spread bid/ask moyen (nouveau)
    max_trades      BIGINT,        -- nombre max de trades sur la fenêtre (nouveau)
    created_at      TIMESTAMP DEFAULT NOW()
);

-- ─── Table des ticks bruts ────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS raw_ticks (
    id                SERIAL PRIMARY KEY,
    event_time        TIMESTAMP NOT NULL,
    symbol            VARCHAR(20) NOT NULL,
    price             FLOAT,
    volume            FLOAT,
    price_change_pct  FLOAT,
    high_24h          FLOAT,
    low_24h           FLOAT,
    trades_count      INT,
    created_at        TIMESTAMP DEFAULT NOW(),
    CONSTRAINT uq_raw_tick UNIQUE (event_time, symbol)   -- anti-doublon (nouveau)
);

-- ─── Table des alertes de variation brusque ───────────────────────────────────
CREATE TABLE IF NOT EXISTS price_alerts (
    id              SERIAL PRIMARY KEY,
    symbol          VARCHAR(20) NOT NULL,
    triggered_at    TIMESTAMP DEFAULT NOW(),
    avg_price       FLOAT,
    avg_change_pct  FLOAT,
    threshold_pct   FLOAT,
    trend_label     VARCHAR(25)
);

-- ─── Index pour les requêtes fréquentes ──────────────────────────────────────
CREATE INDEX IF NOT EXISTS idx_agg_symbol_time
    ON crypto_aggregates(symbol, window_start DESC);

CREATE INDEX IF NOT EXISTS idx_agg_window_start
    ON crypto_aggregates(window_start DESC);

CREATE INDEX IF NOT EXISTS idx_raw_symbol_time
    ON raw_ticks(symbol, event_time DESC);

CREATE INDEX IF NOT EXISTS idx_alerts_symbol
    ON price_alerts(symbol, triggered_at DESC);

-- ─── Vue pour les KPIs (dernière valeur par symbole) ─────────────────────────
CREATE OR REPLACE VIEW v_latest_prices AS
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
ORDER BY symbol, window_start DESC;