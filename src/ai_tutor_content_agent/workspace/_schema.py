"""SQLite schema for the course workspace."""

from sqlite3 import Connection

_SCHEMA = """
CREATE TABLE IF NOT EXISTS workspace (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    course_id TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 0,
    source_root_sha256 TEXT NOT NULL DEFAULT '',
    inventory_frozen_at TEXT,
    inventory_source_root_sha256 TEXT
);
CREATE TRIGGER IF NOT EXISTS inventory_freeze_marker_immutable
BEFORE UPDATE OF inventory_frozen_at, inventory_source_root_sha256 ON workspace
WHEN OLD.inventory_frozen_at IS NOT NULL
BEGIN
    SELECT RAISE(ABORT, 'target_inventory freeze marker is immutable');
END;
CREATE TABLE IF NOT EXISTS source_documents (
    doc_id TEXT PRIMARY KEY,
    relative_path TEXT NOT NULL UNIQUE,
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS source_spans (
    span_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES source_documents ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS spans_by_doc ON source_spans (doc_id, ordinal);
CREATE TABLE IF NOT EXISTS target_inventory (
    target_id TEXT PRIMARY KEY,
    ordinal INTEGER NOT NULL UNIQUE,
    data TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS inventory_frozen_insert
BEFORE INSERT ON target_inventory
WHEN (SELECT inventory_frozen_at FROM workspace WHERE singleton = 1) IS NOT NULL
BEGIN
    SELECT RAISE(ABORT, 'target_inventory is frozen');
END;
CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS edges (
    src TEXT NOT NULL REFERENCES nodes ON DELETE CASCADE,
    relation TEXT NOT NULL,
    dst TEXT NOT NULL REFERENCES nodes ON DELETE CASCADE,
    PRIMARY KEY (src, relation, dst)
);
CREATE INDEX IF NOT EXISTS edges_by_destination ON edges (dst, relation, src);
CREATE TABLE IF NOT EXISTS materials (
    id TEXT PRIMARY KEY,
    node_id TEXT NOT NULL REFERENCES nodes ON DELETE CASCADE,
    data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS materials_by_node ON materials (node_id, id);
CREATE TABLE IF NOT EXISTS aliases (
    term TEXT NOT NULL,
    node_id TEXT NOT NULL REFERENCES nodes ON DELETE CASCADE,
    PRIMARY KEY (term, node_id)
);
CREATE TABLE IF NOT EXISTS practice_families (
    task_id TEXT PRIMARY KEY REFERENCES nodes ON DELETE CASCADE,
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS media_assets (
    id TEXT PRIMARY KEY,
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS checks (
    step_id TEXT PRIMARY KEY REFERENCES nodes ON DELETE CASCADE,
    target_id TEXT NOT NULL REFERENCES nodes ON DELETE CASCADE,
    task_id TEXT NOT NULL REFERENCES nodes ON DELETE CASCADE,
    aspect_id TEXT REFERENCES nodes ON DELETE CASCADE,
    data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS checks_by_target ON checks (target_id);
CREATE INDEX IF NOT EXISTS checks_by_task ON checks (task_id);
CREATE INDEX IF NOT EXISTS checks_by_aspect ON checks (aspect_id);
CREATE TABLE IF NOT EXISTS quarantine (
    item_id TEXT PRIMARY KEY,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL,
    active INTEGER NOT NULL CHECK (active IN (0, 1))
);
CREATE TABLE IF NOT EXISTS ops_log (
    seq INTEGER PRIMARY KEY CHECK (seq > 0),
    op_key TEXT NOT NULL UNIQUE,
    op_name TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,
    workspace_revision INTEGER NOT NULL,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS ops_log_no_replace
BEFORE INSERT ON ops_log
WHEN EXISTS (SELECT 1 FROM ops_log WHERE seq = NEW.seq OR op_key = NEW.op_key)
BEGIN
    SELECT RAISE(ABORT, 'ops_log entries cannot be replaced');
END;
CREATE TABLE IF NOT EXISTS budget_ledger (
    seq INTEGER PRIMARY KEY CHECK (seq > 0),
    job_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    role TEXT NOT NULL,
    model_id TEXT NOT NULL,
    input_tokens INTEGER NOT NULL CHECK (input_tokens >= 0),
    output_tokens INTEGER NOT NULL CHECK (output_tokens >= 0),
    requests INTEGER NOT NULL CHECK (requests >= 0),
    estimated_usd REAL NOT NULL CHECK (estimated_usd >= 0),
    created_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS budget_ledger_no_replace
BEFORE INSERT ON budget_ledger
WHEN EXISTS (SELECT 1 FROM budget_ledger WHERE seq = NEW.seq)
BEGIN
    SELECT RAISE(ABORT, 'budget_ledger entries cannot be replaced');
END;
CREATE TABLE IF NOT EXISTS verification (
    seq INTEGER PRIMARY KEY,
    verification_id TEXT NOT NULL UNIQUE,
    data TEXT NOT NULL
);
"""


def initialize_schema(connection: Connection) -> None:
    """Create workspace tables and install append-only guards."""
    connection.executescript(_SCHEMA)
    for table in ("ops_log", "budget_ledger", "target_inventory"):
        for operation in ("UPDATE", "DELETE"):
            connection.execute(f"""
                CREATE TRIGGER IF NOT EXISTS {table}_no_{operation.lower()}
                BEFORE {operation} ON {table}
                BEGIN
                    SELECT RAISE(ABORT, '{table} is append-only');
                END
                """)
