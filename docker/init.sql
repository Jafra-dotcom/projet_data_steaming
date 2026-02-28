-- Initialisation de la base de données CryptoStream

CREATE TABLE IF NOT EXISTS crypto_aggregates (
    id SERIAL PRIMARY KEY,
    window_start TIMESTAMP,
    window_end TIMESTAMP,
    symbol VARCHAR(20),
    avg_price FLOAT,
    max_price FLOAT,
    min_price FLOAT,
    total_volume FLOAT,
    avg_change_pct FLOAT,
    tick_count INT,
    price_stddev FLOAT,
    predicted_trend INT,        -- 0=baisse, 1=stable, 2=hausse
    trend_label VARCHAR(20),    -- "HAUSSE ↑", "STABLE →", "BAISSE ↓"
    confidence FLOAT,           -- probabilité max du classifieur
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS raw_ticks (
    id SERIAL PRIMARY KEY,
    event_time TIMESTAMP,
    symbol VARCHAR(20),
    price FLOAT,
    volume FLOAT,
    price_change_pct FLOAT,
    high_24h FLOAT,
    low_24h FLOAT,
    trades_count INT,
    created_at TIMESTAMP DEFAULT NOW()
);

-- Index pour les requêtes fréquentes
CREATE INDEX IF NOT EXISTS idx_agg_symbol_time ON crypto_aggregates(symbol, window_start DESC);
CREATE INDEX IF NOT EXISTS idx_raw_symbol_time ON raw_ticks(symbol, event_time DESC);
