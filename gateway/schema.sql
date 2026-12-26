CREATE TABLE IF NOT EXISTS daily_quota(day TEXT PRIMARY KEY, calls INTEGER NOT NULL CHECK(calls>=0));
CREATE TABLE IF NOT EXISTS auth_attempts(bucket TEXT PRIMARY KEY, attempts INTEGER NOT NULL CHECK(attempts>=0));
CREATE TABLE IF NOT EXISTS results(run_id TEXT PRIMARY KEY, created TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS guest_access(username TEXT PRIMARY KEY CHECK(username!='admin'),salt TEXT NOT NULL,password_hash TEXT NOT NULL,expires TEXT NOT NULL,max_calls INTEGER NOT NULL CHECK(max_calls>=6 AND max_calls<=60 AND max_calls%6=0),used_calls INTEGER NOT NULL DEFAULT 0 CHECK(used_calls>=0),revoked INTEGER NOT NULL DEFAULT 0 CHECK(revoked IN(0,1)));
