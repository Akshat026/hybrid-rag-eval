# PostgreSQL Replication Lag, Deadlocks (`40P01`) & Vacuum Bloat Runbook

**Service Scope:** PostgreSQL 16 Primary + Read Replicas + PgBouncer  
**Document ID:** `postgres-replication-deadlocks`  
**Owner:** Database Reliability Engineering (DBRE)  

## 1. Resolving Deadlocks (`SQLSTATE 40P01`)

PostgreSQL detects circular lock waits every `deadlock_timeout` (default `1s`) and aborts one transaction with `ERROR: deadlock detected (SQLSTATE 40P01)`.

### Triage & Prevention
1. Inspect `pg_stat_activity` and PostgreSQL logs (`log_lock_waits = on`) to identify the two conflicting statements and their lock modes (`RowExclusiveLock`, `ShareLock`).
2. **Enforce deterministic lock ordering:** When updating multiple rows (e.g., transferring balances or updating batch chunks), sort primary keys in ascending order before issuing `SELECT ... FOR UPDATE` or `UPDATE`.
3. Keep transactions short and implement bounded exponential backoff retries specifically on transient `SQLSTATE 40P01` and `40001` (serialization failure).

## 2. Read-Replica Replication Lag (`pg_stat_replication`)

If read-replica queries return stale data or fail with `ERROR: canceling statement due to conflict with recovery`:
- Check byte/time lag on the primary:
  ```sql
  SELECT client_addr, state,
         pg_wal_lsn_diff(pg_current_wal_lsn(), replay_lsn) AS replay_lag_bytes,
         replay_lag
  FROM pg_stat_replication;
  ```
- **Common Causes:**
  1. Long-running analytical queries on the replica blocking WAL replay (`hot_standby_feedback = on` or `max_standby_streaming_delay` exceeded).
  2. Large unbatched `UPDATE`/`DELETE` on the primary generating multi-GB WAL bursts. **Fix:** Batch writes in chunks of `5,000–10,000` rows with short sleeps.
  3. Insufficient `wal_sender_timeout` or network saturation between AZs.

## 3. Autovacuum Starvation & Transaction ID Wraparound

When `n_dead_tup` climbs and query latency degrades despite indexes, check whether long-lived `idle in transaction` sessions are pinning the `xmin` horizon and preventing `autovacuum` from reclaiming dead tuples:
- Enforce `idle_in_transaction_session_timeout = '60s'` globally.
- Tune `autovacuum_vacuum_scale_factor = 0.02` (2%) on high-churn tables (>10M rows) instead of the default `0.2` (20%) so vacuum runs frequently before table bloat or XID wraparound alarms fire.
