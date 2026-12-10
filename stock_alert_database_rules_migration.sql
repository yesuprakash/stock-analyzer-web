BEGIN;

CREATE TABLE IF NOT EXISTS public.stock_alert_rules (
    scope TEXT NOT NULL CHECK (scope IN ('general', 'watchlist')),
    lookback_sessions SMALLINT NOT NULL CHECK (lookback_sessions BETWEEN 1 AND 180),
    active BOOLEAN NOT NULL DEFAULT FALSE,
    fall_threshold NUMERIC(6,2) NOT NULL CHECK (fall_threshold BETWEEN 0.1 AND 100),
    rise_threshold NUMERIC(6,2) NOT NULL CHECK (rise_threshold BETWEEN 0.1 AND 100),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (scope, lookback_sessions)
);

DO $migration$
BEGIN
    IF to_regclass('public.stock_alert_settings') IS NOT NULL THEN
        EXECUTE $sql$
            INSERT INTO public.stock_alert_rules
                (scope, lookback_sessions, active, fall_threshold, rise_threshold)
            SELECT
                'general',
                rule.key::SMALLINT,
                settings.enabled AND rule.key IN ('1', '3', '5'),
                COALESCE((rule.value->>'fall')::NUMERIC, 5.0),
                COALESCE((rule.value->>'rise')::NUMERIC, 5.0)
            FROM public.stock_alert_settings AS settings
            CROSS JOIN LATERAL jsonb_each(COALESCE(settings.thresholds, '{}'::JSONB)) AS rule(key, value)
            WHERE settings.id = 1
              AND CASE
                    WHEN rule.key ~ '^[0-9]+$' THEN rule.key::INTEGER BETWEEN 1 AND 180
                    ELSE FALSE
                  END
            ON CONFLICT (scope, lookback_sessions) DO UPDATE SET
                active = EXCLUDED.active,
                fall_threshold = EXCLUDED.fall_threshold,
                rise_threshold = EXCLUDED.rise_threshold,
                updated_at = NOW()
        $sql$;
    END IF;
END;
$migration$;

INSERT INTO public.stock_alert_rules
    (scope, lookback_sessions, active, fall_threshold, rise_threshold)
VALUES
    ('general', 1, TRUE, 5.0, 5.0),
    ('general', 2, FALSE, 6.5, 6.5),
    ('general', 3, TRUE, 8.0, 8.0),
    ('general', 4, FALSE, 10.0, 10.0),
    ('general', 5, TRUE, 12.0, 12.0)
ON CONFLICT (scope, lookback_sessions) DO NOTHING;

INSERT INTO public.stock_alert_rules
    (scope, lookback_sessions, active, fall_threshold, rise_threshold)
VALUES
    ('general', 10, FALSE, 15.0, 15.0),
    ('general', 15, FALSE, 20.0, 20.0)
ON CONFLICT (scope, lookback_sessions) DO NOTHING;

INSERT INTO public.stock_alert_rules
    (scope, lookback_sessions, active, fall_threshold, rise_threshold)
SELECT
    'watchlist', lookback_sessions, FALSE, fall_threshold, rise_threshold
FROM public.stock_alert_rules
WHERE scope = 'general'
ON CONFLICT (scope, lookback_sessions) DO NOTHING;

INSERT INTO public.stock_alert_rules
    (scope, lookback_sessions, active, fall_threshold, rise_threshold)
VALUES
    ('watchlist', 1, FALSE, 5.0, 5.0),
    ('watchlist', 2, FALSE, 6.5, 6.5),
    ('watchlist', 3, FALSE, 8.0, 8.0),
    ('watchlist', 4, FALSE, 10.0, 10.0),
    ('watchlist', 5, FALSE, 12.0, 12.0),
    ('watchlist', 10, FALSE, 15.0, 15.0),
    ('watchlist', 15, FALSE, 20.0, 20.0)
ON CONFLICT (scope, lookback_sessions) DO NOTHING;

DROP TABLE IF EXISTS public.stock_alert_settings;

ALTER TABLE public.stock_alert_events
    ADD COLUMN IF NOT EXISTS alert_scope TEXT NOT NULL DEFAULT 'general';

ALTER TABLE public.stock_alert_events
    DROP CONSTRAINT IF EXISTS stock_alert_events_alert_scope_check;

ALTER TABLE public.stock_alert_events
    ADD CONSTRAINT stock_alert_events_alert_scope_check
    CHECK (alert_scope IN ('general', 'watchlist'));

ALTER TABLE public.stock_alert_events
    DROP CONSTRAINT IF EXISTS stock_alert_events_period_sessions_check;

ALTER TABLE public.stock_alert_events
    ADD CONSTRAINT stock_alert_events_period_sessions_check
    CHECK (period_sessions BETWEEN 1 AND 180);

ALTER TABLE public.stock_alert_events
    DROP CONSTRAINT IF EXISTS stock_alert_events_symbol_direction_period_sessions_end_date_key;

ALTER TABLE public.stock_alert_events
    DROP CONSTRAINT IF EXISTS stock_alert_events_alert_scope_symbol_direction_period_sessions_end_date_key;

ALTER TABLE public.stock_alert_events
    ADD CONSTRAINT stock_alert_events_alert_scope_symbol_direction_period_sessions_end_date_key
    UNIQUE (alert_scope, symbol, direction, period_sessions, end_date);

COMMIT;
