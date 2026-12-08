# Redis Cache Stampede, Eviction (`OOM`) & Hot-Key Runbook

**Service Scope:** Redis 7.2 Cluster / Semantic & Session Cache  
**Document ID:** `redis-cache-runbook`  
**Owner:** Distributed Caching & Storage Team  

## 1. Handling `OOM command not allowed when used memory > 'maxmemory'`

When Redis hits `maxmemory` and `maxmemory-policy` is set to `noeviction` (the default for primary state stores), write commands fail with `OOM command not allowed when used memory > 'maxmemory'`.
- For **pure caches** (session cache, semantic LLM response cache), set `maxmemory-policy allkeys-lru` or `allkeys-lfu` so least-frequently-used keys are evicted gracefully instead of throwing write errors.
- Inspect top memory consumers safely without blocking the single-threaded event loop:
  `redis-cli --bigkeys --i 0.1` or `MEMORY USAGE <key> SAMPLES 5`.
- Never run `KEYS *` in production—it executes in `O(N)` and stalls all client commands; always use `SCAN 0 MATCH <prefix>* COUNT 500`.

## 2. Preventing Cache Stampede (Thundering Herd)

When a popular cached key expires or is invalidated under high QPS, hundreds of concurrent workers simultaneously miss the cache and hammer the origin database or LLM provider.
### Mitigations
1. **Singleflight / Distributed Mutex Lock:** Only one request acquires `SET lock:<key> 1 NX PX 5000` to recompute the value while peers wait briefly (jittered backoff) or serve stale data.
2. **Probabilistic Early Expiration (PER / XFetch):** Recompute keys slightly before TTL expiry based on remaining TTL and recomputation latency.
3. **TTL Jitter:** Add +/-15% random jitter to every TTL (`ttl + random.uniform(-0.15, 0.15) * ttl`) so batch-warmed keys do not expire simultaneously.

## 3. Mitigating Hot Keys & Connection Exhaustion

If one shard hits 100% CPU in a Redis Cluster while sibling shards sit idle:
- Enable `client-side tracking` or short-lived in-process L1 LRU cache (e.g., 5-second TTL) for read-heavy hot keys (`config:feature_flags`).
- Watch `connected_clients` and `rejected_connections`. Set `timeout 300` for idle client connections and `tcp-keepalive 60`.
