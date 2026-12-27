CREATE TABLE IF NOT EXISTS daily_quota(day TEXT PRIMARY KEY, calls INTEGER NOT NULL CHECK(calls>=0));
CREATE TABLE IF NOT EXISTS auth_attempts(bucket TEXT PRIMARY KEY, attempts INTEGER NOT NULL CHECK(attempts>=0));
CREATE TABLE IF NOT EXISTS results(run_id TEXT PRIMARY KEY, created TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS guest_access(username TEXT PRIMARY KEY CHECK(username!='admin'),salt TEXT NOT NULL,password_hash TEXT NOT NULL,expires TEXT NOT NULL,max_calls INTEGER NOT NULL CHECK(max_calls>=6 AND max_calls<=60 AND max_calls%6=0),used_calls INTEGER NOT NULL DEFAULT 0 CHECK(used_calls>=0),revoked INTEGER NOT NULL DEFAULT 0 CHECK(revoked IN(0,1)));

CREATE TABLE IF NOT EXISTS operator_sessions (
 token_hash TEXT PRIMARY KEY, session_id TEXT NOT NULL UNIQUE, username TEXT NOT NULL,
 signed_in TEXT NOT NULL, expires TEXT NOT NULL, last_seen TEXT NOT NULL,
 signed_out TEXT, end_reason TEXT, remote_runs INTEGER NOT NULL DEFAULT 0,
 reserved_calls INTEGER NOT NULL DEFAULT 0, local_runs INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS operator_sessions_time ON operator_sessions(signed_in);
CREATE TABLE IF NOT EXISTS operator_session_runs (
 run_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, created TEXT NOT NULL, provider TEXT NOT NULL,
 model TEXT NOT NULL, status TEXT NOT NULL, calls_reserved INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS operator_session_runs_session ON operator_session_runs(session_id,created);

CREATE TABLE IF NOT EXISTS user_daily_quota (day TEXT NOT NULL, username TEXT NOT NULL, calls INTEGER NOT NULL DEFAULT 0 CHECK(calls>=0), PRIMARY KEY(day,username));
CREATE TABLE IF NOT EXISTS cf_safety_quota (day TEXT PRIMARY KEY,calls INTEGER NOT NULL DEFAULT 0 CHECK(calls>=0));

-- Reconstructed from deployed Worker v49cb923f… prepared SQL for offline tests.
-- DDL only: no production records or secret-bearing configuration.
CREATE TABLE IF NOT EXISTS member_datasets (
 owner_key TEXT PRIMARY KEY NOT NULL,
 records_json TEXT NOT NULL,
 records_count INTEGER NOT NULL CHECK(records_count BETWEEN 1 AND 150),
 updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS member_dataset_sessions (
 session_id TEXT PRIMARY KEY NOT NULL,
 owner_key TEXT NOT NULL,
 created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS member_dataset_sessions_created ON member_dataset_sessions(created_at);

-- Additive migration: no existing dataset or session row is modified.
CREATE TABLE IF NOT EXISTS admin_session_bindings (
 session_id TEXT PRIMARY KEY NOT NULL,
 binding_digest TEXT NOT NULL,
 created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS admin_session_bindings_created ON admin_session_bindings(created_at);
