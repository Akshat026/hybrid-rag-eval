"""Deterministic technical query expansion and multi-turn query condensation."""

from __future__ import annotations

from hybrid_rag.models import ChatTurn
from hybrid_rag.retrieval.sparse import tokenize_technical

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
