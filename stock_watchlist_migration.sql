BEGIN;

CREATE TABLE IF NOT EXISTS stock_watchlist_settings (
    id SMALLINT PRIMARY KEY,
    max_stocks INTEGER NOT NULL DEFAULT 50,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (max_stocks BETWEEN 1 AND 500)
);

INSERT INTO stock_watchlist_settings (id, max_stocks)
VALUES (1, 10)
ON CONFLICT (id) DO NOTHING;

CREATE TABLE IF NOT EXISTS stock_watchlist (
    symbol VARCHAR(32) PRIMARY KEY REFERENCES stock_master(symbol)
        ON UPDATE CASCADE ON DELETE CASCADE,
    added_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

COMMIT;
