"""Deterministic technical query expansion for SRE/platform acronyms and error codes."""

from __future__ import annotations

from hybrid_rag.retrieval.sparse import tokenize_technical

_SYNONYM_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "k8s": ("kubernetes",),
    "oom": ("oomkilled", "137", "sigkill", "limits.memory"),
    "oomkilled": ("137", "sigkill", "limits.memory"),
    "137": ("oomkilled", "sigkill"),
    "143": ("sigterm", "terminationgraceperiodseconds"),
    "sigkill": ("137", "oomkilled"),
    "sigterm": ("143", "terminationgraceperiodseconds"),
    "pg": ("postgresql", "postgres"),
    "postgres": ("postgresql",),
    "40p01": ("deadlock", "sqlstate"),
    "alb": ("keep-alive", "502"),
    "502": ("bad gateway", "keep-alive"),
    "504": ("gateway timeout", "proxy-read-timeout"),
    "ndots": ("coredns", "ndots:5", "dnsconfig"),
    "ndots:5": ("coredns", "dnsconfig", "nodelocal"),
    "wal": ("pg_stat_replication", "replay_lag"),
    "slo": ("error budget", "burn rate"),
    "hpa": ("horizontalpodautoscaler",),
    "eviction": ("maxmemory-policy", "allkeys-lru"),
}


def expand_technical_query(query: str) -> str:
    """Append missing SRE domain synonyms/codes to improve recall on terse queries."""
    tokens = tokenize_technical(query)
    existing = set(tokens)
    additions: list[str] = []
    seen_additions: set[str] = set()

    for tok in tokens:
        for exp in _SYNONYM_EXPANSIONS.get(tok, ()):
            exp_low = exp.lower()
            if exp_low not in existing and exp_low not in seen_additions:
                seen_additions.add(exp_low)
                additions.append(exp)

    if not additions:
        return query
    return f"{query} {' '.join(additions)}"
