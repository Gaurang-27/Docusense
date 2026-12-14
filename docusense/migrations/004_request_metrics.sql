CREATE TABLE request_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    request_id TEXT NOT NULL,
    method TEXT NOT NULL,
    route TEXT NOT NULL,
    status_code INTEGER NOT NULL,
    duration_ms REAL NOT NULL,
    timings_ms TEXT NOT NULL,
    failed_stages TEXT NOT NULL,
    answer_status TEXT,
    retrieval_mode TEXT,
    model_calls INTEGER,
    model_error_kind TEXT,
    retrieval_error_kind TEXT
);
CREATE INDEX request_metrics_timestamp ON request_metrics(timestamp);
