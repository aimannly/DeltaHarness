PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 5000;

CREATE TABLE IF NOT EXISTS llm_usage_events (
    request_id TEXT NOT NULL,
    project_hash TEXT NOT NULL,
    session_id TEXT NOT NULL,
    execution_mode TEXT NOT NULL CHECK (execution_mode IN ('coding', 'workflow', 'multi-agent')),
    agent_tier TEXT NOT NULL CHECK (agent_tier IN ('planner', 'executor', 'worker_free', 'subagent', 'fallback')),
    source TEXT NOT NULL DEFAULT 'delta_harness' CHECK (source IN ('delta_harness', '9router', 'provider_api')),
    provider TEXT NOT NULL,
    model_id TEXT NOT NULL,
    raw_input_tokens INTEGER,
    gateway_buffer_applied INTEGER NOT NULL DEFAULT 0,
    gateway_version TEXT,
    input_tokens INTEGER,
    cached_tokens INTEGER,
    output_tokens INTEGER,
    tier0_saved_tokens_est INTEGER NOT NULL DEFAULT 0,
    esgl_saved_tokens_est INTEGER NOT NULL DEFAULT 0,
    cost_usd_est REAL,
    usage_status TEXT NOT NULL DEFAULT 'exact' CHECK (usage_status IN ('exact', 'estimated', 'unknown', 'failed')),
    latency_ms INTEGER,
    recorded_date TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    task_id TEXT,
    run_id TEXT,
    scenario TEXT,
    variant TEXT,
    lane TEXT,
    epoch_number INTEGER,
    flush_reason TEXT,
    reasoning_tokens INTEGER,
    cache_write_tokens INTEGER,
    rehydration_count INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 1,
    failed_attempts_json TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY (source, request_id)
);

CREATE TABLE IF NOT EXISTS exchange_rates (
    rate_date TEXT PRIMARY KEY,
    usd_to_idr REAL NOT NULL,
    source_name TEXT NOT NULL,
    fetched_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS model_pricing_history (
    pricing_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    currency TEXT NOT NULL DEFAULT 'IDR',
    price_miss_per_1m REAL NOT NULL,
    price_hit_per_1m REAL NOT NULL,
    price_write_per_1m REAL NOT NULL DEFAULT 0,
    price_out_per_1m REAL NOT NULL,
    effective_from TEXT NOT NULL,
    UNIQUE (model_id, provider, effective_from)
);

CREATE INDEX IF NOT EXISTS idx_usage_date_source ON llm_usage_events(recorded_date, source, provider, model_id);
CREATE INDEX IF NOT EXISTS idx_usage_session ON llm_usage_events(session_id);
