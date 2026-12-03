<?php
declare(strict_types=1);

require_once __DIR__ . DIRECTORY_SEPARATOR . 'stock_alert_lib.php';

function stock_master_ensure_schema($connection): void
{
    stock_alert_query(
        $connection,
        "CREATE TABLE IF NOT EXISTS stock_master (
            id BIGSERIAL PRIMARY KEY,
            symbol VARCHAR(32) NOT NULL UNIQUE,
            company_name VARCHAR(120) NOT NULL DEFAULT '',
            enabled BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            CHECK (symbol = UPPER(symbol)),
            CHECK (symbol ~ '^[A-Z0-9][A-Z0-9.&-]{0,28}\\.(NS|BO)$')
        )"
    );

    $seedPath = __DIR__ . DIRECTORY_SEPARATOR . 'stock_master_seed.json';
    $seed = json_decode((string)file_get_contents($seedPath), true, 512, JSON_THROW_ON_ERROR);
    if (!is_array($seed)) {
        throw new RuntimeException('Stock master seed list is invalid.');
    }

    foreach ($seed as $symbol) {
        if (!is_string($symbol)) {
            throw new RuntimeException('Stock master seed contains an invalid symbol.');
        }
    }
    stock_alert_query(
        $connection,
        'INSERT INTO stock_master (symbol)
         SELECT jsonb_array_elements_text($1::jsonb)
         ON CONFLICT (symbol) DO NOTHING',
        [json_encode($seed, JSON_THROW_ON_ERROR)]
    );

    stock_alert_query(
        $connection,
        "CREATE TABLE IF NOT EXISTS stock_watchlist_settings (
            id SMALLINT PRIMARY KEY,
            max_stocks INTEGER NOT NULL DEFAULT 50,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            CHECK (max_stocks BETWEEN 1 AND 500)
        )"
    );
    stock_alert_query(
        $connection,
        "INSERT INTO stock_watchlist_settings (id, max_stocks)
         VALUES (1, 50)
         ON CONFLICT (id) DO NOTHING"
    );
    stock_alert_query(
        $connection,
        "CREATE TABLE IF NOT EXISTS stock_watchlist (
            symbol VARCHAR(32) PRIMARY KEY REFERENCES stock_master(symbol)
                ON UPDATE CASCADE ON DELETE CASCADE,
            added_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )"
    );
}

function stock_master_symbols($connection, bool $enabledOnly = true): array
{
    $query = $enabledOnly
        ? 'SELECT symbol FROM stock_master WHERE enabled = TRUE ORDER BY id'
        : 'SELECT symbol FROM stock_master ORDER BY id';
    $result = stock_alert_query($connection, $query);
    $rows = pg_fetch_all($result) ?: [];
    return array_map(static fn(array $row): string => $row['symbol'], $rows);
}

function stock_watchlist_maximum($connection): int
{
    $result = stock_alert_query(
        $connection,
        'SELECT max_stocks FROM stock_watchlist_settings WHERE id = 1'
    );
    $row = pg_fetch_assoc($result);
    return $row ? max(1, min(500, (int)$row['max_stocks'])) : 50;
}

function stock_watchlist_symbols($connection): array
{
    $result = stock_alert_query(
        $connection,
        'SELECT w.symbol
         FROM stock_watchlist w
         JOIN stock_master s ON s.symbol = w.symbol
         WHERE s.enabled = TRUE
         ORDER BY w.added_at, w.symbol'
    );
    $rows = pg_fetch_all($result) ?: [];
    return array_map(static fn(array $row): string => $row['symbol'], $rows);
}

function stock_watchlist_count($connection): int
{
    $result = stock_alert_query(
        $connection,
        'SELECT COUNT(*)::int AS count FROM stock_watchlist'
    );
    $row = pg_fetch_assoc($result);
    return $row ? (int)$row['count'] : 0;
}

function stock_watchlist_add($connection, string $symbol): array
{
    stock_alert_query($connection, 'BEGIN');
    try {
        stock_alert_query($connection, 'SELECT pg_advisory_xact_lock(135792468)');

        $existing = stock_watchlist_symbols($connection);
        if (in_array($symbol, $existing, true)) {
            stock_alert_query($connection, 'COMMIT');
            return ['added' => false, 'already_watched' => true];
        }

        $maximum = stock_watchlist_maximum($connection);
        $count = stock_watchlist_count($connection);
        if ($count >= $maximum) {
            throw new InvalidArgumentException("Watchlist limit of $maximum stocks has been reached.");
        }

        $result = stock_alert_query(
            $connection,
            'INSERT INTO stock_watchlist (symbol)
             SELECT symbol FROM stock_master WHERE symbol = $1 AND enabled = TRUE
             ON CONFLICT (symbol) DO NOTHING
             RETURNING symbol',
            [$symbol]
        );
        $row = pg_fetch_assoc($result);
        if ($row === false) {
            throw new InvalidArgumentException('That stock is not active in the Stock List.');
        }
        stock_alert_query($connection, 'COMMIT');
        return ['added' => true];
    } catch (Throwable $error) {
        stock_alert_query($connection, 'ROLLBACK');
        throw $error;
    }
}

function stock_watchlist_remove($connection, string $symbol): array
{
    stock_alert_query(
        $connection,
        'DELETE FROM stock_watchlist WHERE symbol = $1',
        [$symbol]
    );
    return ['removed' => true];
}
