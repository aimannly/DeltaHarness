PRAGMA journal_mode = WAL;
PRAGMA user_version = 1;
-- tiga PRAGMA berikut wajib diset ulang di setiap koneksi
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 5000;

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    active_mode TEXT NOT NULL CHECK (active_mode IN ('coding', 'workflow', 'multi-agent')),
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'paused', 'completed', 'aborted')),
    pinned_prefix_hash TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    total_turns INTEGER NOT NULL DEFAULT 0,
    total_tokens_used INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS lane_bindings (
    session_id TEXT NOT NULL,
    lane TEXT NOT NULL CHECK (lane IN ('planner', 'executor', 'worker')),
    role TEXT NOT NULL,
    model_id TEXT NOT NULL,
    pinned_prefix_hash TEXT NOT NULL,
    context_limit INTEGER NOT NULL DEFAULT 120000,
    output_limit INTEGER NOT NULL DEFAULT 16000,
    provider TEXT,
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (session_id, lane),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'paused', 'completed', 'cancelled')),
    budget_used INTEGER NOT NULL DEFAULT 0,
    escalation_count INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS epoch_snapshots (
    epoch_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    lane TEXT NOT NULL DEFAULT 'executor' CHECK (lane IN ('planner', 'executor', 'worker')),
    epoch_number INTEGER NOT NULL,
    mode_at_epoch TEXT NOT NULL,
    pinned_prefix_hash TEXT NOT NULL,
    repo_map_l0 TEXT,
    handoff_summary TEXT,
    capsule_token_estimate INTEGER NOT NULL DEFAULT 0,
    flush_reason TEXT CHECK (flush_reason IN ('init', 'context_limit', 'mode_switch', 'model_swap', 'manual')),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE,
    UNIQUE (session_id, lane, epoch_number)
);

CREATE TABLE IF NOT EXISTS execution_transcript (
    turn_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    lane TEXT NOT NULL DEFAULT 'executor' CHECK (lane IN ('planner', 'executor', 'worker')),
    epoch_number INTEGER NOT NULL,
    turn_index INTEGER NOT NULL,
    agent_role TEXT NOT NULL DEFAULT 'executor',
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool', 'system_jit')),
    content_scrubbed TEXT NOT NULL,
    included_in_window INTEGER NOT NULL DEFAULT 1,
    token_estimate INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    tool_calls_json_scrubbed TEXT,
    tool_call_id TEXT,
    task_id TEXT,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE,
    FOREIGN KEY (task_id) REFERENCES tasks(task_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS plan_artifacts (
    plan_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    planner_model TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'approved', 'executing', 'superseded', 'completed', 'cancelled')),
    target_files_json TEXT NOT NULL,
    plan_markdown_scrubbed TEXT NOT NULL,
    user_feedback_scrubbed TEXT,
    token_estimate INTEGER NOT NULL DEFAULT 0,
    plan_sha256 TEXT NOT NULL DEFAULT '',
    approved_by TEXT,
    approved_at TEXT,
    approval_hash TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    task_id TEXT,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE,
    FOREIGN KEY (task_id) REFERENCES tasks(task_id) ON DELETE SET NULL,
    PRIMARY KEY (session_id, plan_id, version)
);

CREATE TABLE IF NOT EXISTS agent_learnings (
    learning_id TEXT PRIMARY KEY,
    signature_hash TEXT NOT NULL UNIQUE,
    category TEXT NOT NULL CHECK (category IN ('code_error', 'deprecated_api', 'runtime_env', 'security', 'tool_usage')),
    scope_tags TEXT NOT NULL,
    dep_constraint TEXT,
    rule_line_scrubbed TEXT,
    hits INTEGER NOT NULL DEFAULT 1,
    tier_status TEXT NOT NULL DEFAULT 'cold' CHECK (tier_status IN ('cold', 'proposed', 'rejected', 'hot_md', 'graduated_tier0', 'archived')),
    last_hit_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS file_registry (
    session_id TEXT NOT NULL,
    file_id TEXT NOT NULL,
    canonical_path TEXT NOT NULL,
    PRIMARY KEY (session_id, file_id),
    UNIQUE (session_id, canonical_path),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS file_blobs (
    session_id TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    content_scrubbed TEXT NOT NULL,
    PRIMARY KEY (session_id, content_sha256),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS file_ledger (
    file_id TEXT NOT NULL,
    lane TEXT NOT NULL CHECK (lane IN ('planner', 'executor', 'worker')),
    session_id TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    zoom_level TEXT NOT NULL CHECK (zoom_level IN ('L0', 'L1', 'L2', 'L3')),
    visible_line_ranges TEXT NOT NULL,
    in_active_context INTEGER NOT NULL DEFAULT 1,
    rehydrate_count INTEGER NOT NULL DEFAULT 0,
    promote_pending INTEGER NOT NULL DEFAULT 0,
    promote_ranges TEXT NOT NULL DEFAULT '',
    last_seen_epoch INTEGER NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE,
    PRIMARY KEY (session_id, lane, file_id),
    FOREIGN KEY (session_id, file_id) REFERENCES file_registry(session_id, file_id) ON DELETE CASCADE,
    FOREIGN KEY (session_id, content_sha256) REFERENCES file_blobs(session_id, content_sha256)
);

CREATE TABLE IF NOT EXISTS action_receipts (
    receipt_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    epoch_number INTEGER NOT NULL,
    tool_name TEXT NOT NULL,
    command_or_target TEXT NOT NULL,
    exit_code INTEGER,
    summary_pointer TEXT NOT NULL,
    top_error TEXT,
    raw_bytes INTEGER NOT NULL,
    compiled_bytes INTEGER NOT NULL,
    artifact_scrubbed TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    lane TEXT NOT NULL DEFAULT 'executor',
    turn_id INTEGER,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE,
    PRIMARY KEY (session_id, receipt_id)
);

CREATE TABLE IF NOT EXISTS agent_tasks (
    task_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    parent_task_id TEXT,
    assigned_agent TEXT NOT NULL,
    mode TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'running', 'completed', 'failed', 'conflict')),
    input_spec_json TEXT NOT NULL,
    output_payload_json TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    completed_at TEXT,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS file_mutex_locks (
    canonical_path TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    locked_by_task_id TEXT NOT NULL,
    base_sha256 TEXT NOT NULL,
    acquired_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    expires_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE,
    FOREIGN KEY (locked_by_task_id) REFERENCES agent_tasks(task_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS blackboard_entries (
    session_id TEXT NOT NULL,
    key TEXT NOT NULL,
    value_scrubbed TEXT NOT NULL,
    written_by_task_id TEXT,
    version INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (session_id, key),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS workflow_steps (
    step_run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    workflow_name TEXT NOT NULL,
    step_id TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'passed', 'schema_failed', 'aborted')),
    output_json TEXT,
    validation_errors TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_transcript_session_lane_window ON execution_transcript(session_id, lane, included_in_window, turn_id);
CREATE INDEX IF NOT EXISTS idx_lane_bindings_session ON lane_bindings(session_id);
CREATE INDEX IF NOT EXISTS idx_plans_session_status ON plan_artifacts(session_id, status);
CREATE INDEX IF NOT EXISTS idx_learnings_status_hits ON agent_learnings(tier_status, hits DESC);
CREATE INDEX IF NOT EXISTS idx_file_ledger_session ON file_ledger(session_id, in_active_context);
CREATE INDEX IF NOT EXISTS idx_receipts_session ON action_receipts(session_id, epoch_number);
CREATE INDEX IF NOT EXISTS idx_agent_tasks_status ON agent_tasks(session_id, status);
CREATE INDEX IF NOT EXISTS idx_blackboard_session ON blackboard_entries(session_id);
