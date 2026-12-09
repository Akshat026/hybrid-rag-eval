# Legacy PostgreSQL 12 Vacuum & Session Notes (DEPRECATED)

**Service Scope:** Legacy PostgreSQL 12 Clusters (Superseded by `postgres-replication-deadlocks`)  
**Document ID:** `postgres-legacy-vacuum`  
**Owner:** Database Reliability Engineering (DBRE)  

> **DEPRECATED:** Retained for migration audits. Active PostgreSQL 16 clusters follow `postgres-replication-deadlocks`.

## 1. Legacy Autovacuum & Idle Session Defaults (Superseded)

PostgreSQL 12 clusters previously relied on global defaults:
- `autovacuum_vacuum_scale_factor = 0.2` (20%) on high-churn tables, which allowed severe dead-tuple bloat before vacuum triggered. **Superseded:** PostgreSQL 16 high-churn tables (>10M rows) must tune `autovacuum_vacuum_scale_factor = 0.02` (2%).
- `idle_in_transaction_session_timeout` was left unset (`0`), letting idle transactions pin `xmin` and starve `autovacuum`. **Superseded:** enforce `idle_in_transaction_session_timeout = '60s'`.
- Batch migrations previously ran single large `UPDATE` statements instead of 5,000–10,000 row batches, saturating `pg_stat_replication` WAL replay on read replicas.
