"""Deterministic technical query expansion and multi-turn query condensation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from hybrid_rag.models import ChatTurn
from hybrid_rag.retrieval.sparse import tokenize_technical

if TYPE_CHECKING:
    from hybrid_rag.generation.llm import LLMProvider

_FOLLOWUP_CUES = frozenset({
    "it", "its", "that", "this", "these", "those", "they", "them",
    "there", "same", "above", "helm", "instead", "also", "then",
})

_FILLER_TOKENS = frozenset({
    "can", "could", "did", "do", "does", "explain", "fix", "get", "happen",
    "happens", "hello", "help", "me", "more", "please", "should", "tell",
    "use", "using", "way", "would", "you", "your",
})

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


def condense_follow_up_query(query: str, history: list[ChatTurn]) -> str:
    """Rewrite a follow-up question into a standalone retrieval query using recent user turns."""
    user_turns = [t.content for t in history if t.role == "user" and t.content.strip()]
    if not user_turns:
        return query

    q_words = [w.strip(".,?!:;()[]\"'").lower() for w in query.split()]
    q_tokens = set(tokenize_technical(query))
    has_followup_cue = any(w in _FOLLOWUP_CUES for w in q_words) or len(q_words) <= 6
    if not has_followup_cue:
        return query

    carry_terms: list[str] = []
    seen = set(q_tokens)
    for prev in reversed(user_turns[-2:]):
        for tok in tokenize_technical(prev):
            if tok not in seen and tok not in _FILLER_TOKENS and len(tok) >= 2:
                seen.add(tok)
                carry_terms.append(tok)
                if len(carry_terms) >= 8:
                    break
        if len(carry_terms) >= 8:
            break

    if not carry_terms:
        return query
    return f"{' '.join(carry_terms)} {query}"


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


_SCOPE_ROUTES: tuple[tuple[tuple[str, ...], str | list[str]], ...] = (
    (("postgresql", "postgres", "pgbouncer", "40p01", "pg_locks", "pg_stat_activity", "autovacuum", "relfrozenxid", "wal"), "PostgreSQL"),
    (("redis", "allkeys-lru", "allkeys-lfu", "noeviction", "singleflight", "stampede"), "Redis"),
    (("fastapi", "uvicorn", "gunicorn", "asyncsession", "pool_pre_ping", "threadpool"), "FastAPI"),
    (("canary", "argo", "rollouts", "expand-and-contract"), "Argo Rollouts"),
    (("prometheus", "burn rate", "opentelemetry", "trace_id", "span_id", "cardinality"), "RAG API"),
    (("sev-1", "sev-2", "incident commander", "postmortem", "blameless"), "Tier-0"),
    (("kubernetes", "crashloopbackoff", "oomkilled", "137", "sigkill", "livenessprobe", "startupprobe", "coredns", "ndots", "ingress-nginx", "alb", "kubectl"), ["Kubernetes", "CoreDNS", "Ingress"]),
)

_HYDE_DOMAIN_HINTS: dict[str, str] = {
    "PostgreSQL": "Inspect pg_stat_activity with pg_blocking_pids(pid) and pg_locks; configure PgBouncer transaction pooling, max_standby_streaming_delay, hot_standby_feedback, and per-table autovacuum_freeze_max_age.",
    "Redis": "Avoid O(N) KEYS * and switch to SCAN; set maxmemory-policy allkeys-lru or noeviction and add +/- 15% TTL jitter with mutex or singleflight protection against thundering herds.",
    "FastAPI": "Avoid blocking calls inside async def; offload sync I/O via asyncio.to_thread, size 1 Uvicorn worker under HPA, and manage AsyncSession with yield, pool_pre_ping=True, and --timeout-keep-alive 75.",
    "Argo Rollouts": "Step canary rollouts through 5%, 25%, 50%, 100%, abort if 5xx > 1% or p99 >30%, run kubectl argo rollouts abort and undo, and apply expand-and-contract DDL migrations.",
    "RAG API": "Monitor 30-day SLO multi-window burn rate (1h > 14.4 and 5m > 14.4), bound Prometheus label cardinality, and propagate OpenTelemetry trace_id and span_id into JSON logs.",
    "Tier-0": "For SEV-1 incidents acknowledge within 5 minutes, separate Incident Commander, Communications Lead, and Operations Lead, send updates within 15 minutes, and finish blameless postmortems in 48 business hours.",
    "Kubernetes": "Check kubectl describe pod for Exit Code 137 OOMKilled and limits.memory, inspect kubectl logs --previous, guard slow startup with startupProbe, and mitigate Alpine musl CoreDNS delays using ndots:2 and single-request-reopen.",
}


def infer_metadata_filters(query: str) -> dict[str, str | list[str]] | None:
    """Infer a service_scope__contains metadata filter when the query targets one clear domain."""
    q_low = query.lower()
    q_tokens = set(tokenize_technical(query))
    matched_scopes: list[str | list[str]] = []

    for keywords, scope in _SCOPE_ROUTES:
        if any((kw in q_tokens or kw in q_low) for kw in keywords):
            matched_scopes.append(scope)

    # Multi-hop or cross-service queries spanning >=2 domains should remain unfiltered
    if len(matched_scopes) != 1:
        return None
    return {"service_scope__contains": matched_scopes[0]}


def generate_multi_queries(query: str, max_variants: int = 3) -> list[str]:
    """Generate complementary technical query reformulations for multi-query retrieval."""
    cleaned = query.strip()
    if not cleaned:
        return []

    tokens = tokenize_technical(cleaned)
    core_terms = [t for t in tokens if t not in _FILLER_TOKENS]
    expanded = expand_technical_query(cleaned)

    candidates = [
        cleaned,
        expanded,
        f"{' '.join(core_terms[:10])} root cause troubleshooting command".strip(),
        f"{' '.join(core_terms[:10])} configuration threshold runbook".strip(),
    ]
    unique: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        norm = " ".join(item.lower().split())
        if norm and norm not in seen:
            seen.add(norm)
            unique.append(item)
            if len(unique) >= max_variants:
                break
    return unique


def generate_hypothetical_passage(query: str, llm: LLMProvider | None = None) -> str:
    """Produce a HyDE hypothetical runbook passage (via generative LLM if non-mock, else deterministic synthesis)."""
    if llm is not None and type(llm).__name__ != "GroundedMockLLM":
        hyde_prompt = (
            "Write one concise 3-sentence SRE engineering runbook excerpt that directly answers this question. "
            "Include concrete technical terms, commands, or failure modes without meta commentary.\n\n"
            f"Question: {query}"
        )
        try:
            gen = llm.generate(hyde_prompt, [])
            if gen.answer and len(gen.answer.strip()) >= 30:
                return gen.answer.strip()
        except Exception:
            pass

    q_low = query.lower()
    q_tokens = set(tokenize_technical(query))
    hints: list[str] = []
    for keywords, scope in _SCOPE_ROUTES:
        if any((kw in q_tokens or kw in q_low) for kw in keywords):
            key = scope[0] if isinstance(scope, list) else scope
            hint = _HYDE_DOMAIN_HINTS.get(key)
            if hint and hint not in hints:
                hints.append(hint)

    expanded = expand_technical_query(query)
    if hints:
        return f"Production Runbook Guidance for {expanded}. " + " ".join(hints[:2])
    return (
        f"Engineering Runbook Reference: {expanded}. Diagnose root cause via telemetry, "
        "verify configuration limits, apply mitigation steps, and confirm recovery within SLO targets."
    )
