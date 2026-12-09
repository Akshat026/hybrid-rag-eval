"""Public SRE/Kubernetes runbook corpus fetcher and reproducible scale corpus generator."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx

from hybrid_rag.ingestion.chunker import chunk_documents
from hybrid_rag.ingestion.loader import load_corpus_directory
from hybrid_rag.models import Document

_YAML_FRONTMATTER_RE = re.compile(r"^---\s*\n.*?\n---\s*\n", re.DOTALL)
_HUGO_SHORTCODE_RE = re.compile(r"\{\{[<%].*?[>%]\}\}", re.DOTALL)


@dataclass(frozen=True)
class PublicSourceSpec:
    """Reproducible public Markdown runbook/documentation source."""

    slug: str
    preset: str
    title: str
    url: str
    service_scope: str


PUBLIC_CORPUS_SOURCES: tuple[PublicSourceSpec, ...] = (
    PublicSourceSpec(
        slug="k8s-pods",
        preset="k8s",
        title="Kubernetes Pods Concept",
        url="https://raw.githubusercontent.com/kubernetes/website/main/content/en/docs/concepts/workloads/pods/_index.md",
        service_scope="kubernetes",
    ),
    PublicSourceSpec(
        slug="k8s-pod-lifecycle",
        preset="k8s",
        title="Kubernetes Pod Lifecycle",
        url="https://raw.githubusercontent.com/kubernetes/website/main/content/en/docs/concepts/workloads/pods/pod-lifecycle.md",
        service_scope="kubernetes",
    ),
    PublicSourceSpec(
        slug="k8s-debug-application",
        preset="k8s",
        title="Kubernetes Debug Running Pods",
        url="https://raw.githubusercontent.com/kubernetes/website/main/content/en/docs/tasks/debug/debug-application/debug-running-pod.md",
        service_scope="kubernetes",
    ),
    PublicSourceSpec(
        slug="k8s-debug-dns",
        preset="k8s",
        title="Kubernetes Debugging DNS Resolution",
        url="https://raw.githubusercontent.com/kubernetes/website/main/content/en/docs/tasks/administer-cluster/dns-debugging-resolution.md",
        service_scope="kubernetes",
    ),
    PublicSourceSpec(
        slug="k8s-probes",
        preset="k8s",
        title="Kubernetes Liveness, Readiness and Startup Probes",
        url="https://raw.githubusercontent.com/kubernetes/website/main/content/en/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes.md",
        service_scope="kubernetes",
    ),
    PublicSourceSpec(
        slug="k8s-ingress",
        preset="k8s",
        title="Kubernetes Ingress Concepts",
        url="https://raw.githubusercontent.com/kubernetes/website/main/content/en/docs/concepts/services-networking/ingress.md",
        service_scope="kubernetes",
    ),
    PublicSourceSpec(
        slug="k8s-dns-services",
        preset="k8s",
        title="Kubernetes DNS for Services and Pods",
        url="https://raw.githubusercontent.com/kubernetes/website/main/content/en/docs/concepts/services-networking/dns-pod-service.md",
        service_scope="kubernetes",
    ),
    PublicSourceSpec(
        slug="postmortems-danluu",
        preset="postmortems",
        title="Public Post-Mortems Index",
        url="https://raw.githubusercontent.com/danluu/post-mortems/master/README.md",
        service_scope="sre",
    ),
    PublicSourceSpec(
        slug="postmortem-templates",
        preset="postmortems",
        title="SRE Postmortem Templates",
        url="https://raw.githubusercontent.com/dastergon/postmortem-templates/master/README.md",
        service_scope="sre",
    ),
    PublicSourceSpec(
        slug="sre-howtheysre",
        preset="sre",
        title="How They SRE Case Studies",
        url="https://raw.githubusercontent.com/upgundecha/howtheysre/master/README.md",
        service_scope="sre",
    ),
)

_SERVICES = (
    ("payments-api", "fastapi", "tier-0"),
    ("checkout-gateway", "ingress", "tier-0"),
    ("ledger-db", "postgres", "tier-0"),
    ("session-store", "redis", "tier-1"),
    ("fraud-scorer", "kubernetes", "tier-1"),
    ("webhook-dispatcher", "cicd", "tier-1"),
    ("metrics-ingester", "observability", "tier-2"),
    ("search-indexer", "kubernetes", "tier-1"),
    ("billing-reconciler", "postgres", "tier-1"),
    ("auth-token-service", "fastapi", "tier-0"),
)

_REGIONS = ("us-east-1", "us-west-2", "eu-west-1", "ap-south-1")


def _clean_public_markdown(raw_text: str, spec: PublicSourceSpec) -> str:
    title = spec.title
    fm_match = _YAML_FRONTMATTER_RE.match(raw_text)
    if fm_match:
        for line in fm_match.group(0).splitlines():
            if line.lower().startswith("title:"):
                title = line.split(":", maxsplit=1)[1].strip().strip("\"'")
                break
        body = raw_text[fm_match.end() :]
    else:
        body = raw_text
    body = _HUGO_SHORTCODE_RE.sub("", body).strip()
    header = (
        f"# {title}\n\n"
        f"**Document ID:** `{spec.slug}`\n"
        f"**Service Scope:** `{spec.service_scope}`\n"
        f"**Source URL:** {spec.url}\n\n"
    )
    return header + body + "\n"


def fetch_public_corpus(
    out_dir: str | Path,
    presets: tuple[str, ...] = ("k8s", "postmortems", "sre"),
    max_docs: int | None = None,
    timeout: float = 20.0,
    client: httpx.Client | None = None,
) -> list[Path]:
    """Download public Kubernetes/SRE/postmortem Markdown docs into out_dir."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    selected = [s for s in PUBLIC_CORPUS_SOURCES if s.preset in presets]
    if max_docs is not None:
        selected = selected[:max_docs]

    saved_paths: list[Path] = []
    owns_client = client is None
    http = client or httpx.Client(timeout=timeout, follow_redirects=True)
    try:
        for spec in selected:
            try:
                resp = http.get(spec.url)
                if resp.status_code != 200 or not resp.text.strip():
                    continue
                cleaned = _clean_public_markdown(resp.text, spec)
                dest = target_dir / f"public_{spec.slug}.md"
                dest.write_text(cleaned, encoding="utf-8")
                saved_paths.append(dest)
            except httpx.HTTPError:
                continue
    finally:
        if owns_client:
            http.close()

    return saved_paths


def _make_synthetic_runbook(idx: int, rng: random.Random) -> Document:
    svc, scope, tier = _SERVICES[idx % len(_SERVICES)]
    region = _REGIONS[(idx // len(_SERVICES)) % len(_REGIONS)]
    cluster = f"prod-{region}-c{(idx % 12) + 1:02d}"
    namespace = f"{svc}-{region}"
    port = 8000 + (idx % 900)
    err_code = f"ERR-{scope[:3].upper()}-{1000 + (idx % 8999)}"
    p99_budget_ms = rng.choice([45, 80, 120, 200, 350, 500])
    mem_limit_mi = rng.choice([512, 1024, 2048, 4096])
    pool_max = rng.choice([25, 50, 100, 150])
    ttl_sec = rng.choice([60, 180, 300, 900])
    doc_id = f"scale-runbook-{idx:05d}"

    content = (
        f"# Service Runbook {svc} ({region} / {cluster})\n\n"
        f"**Document ID:** `{doc_id}`\n"
        f"**Service Scope:** `{scope}`\n"
        f"**Owner:** `sre-{svc}`\n\n"
        f"## Failure Signature {err_code} & Triage\n"
        f"Service `{svc}` runs in Kubernetes namespace `{namespace}` on cluster `{cluster}` (`{tier}`) "
        f"listening on TCP port `{port}` with memory ceiling `{mem_limit_mi}Mi`. "
        f"Error code `{err_code}` occurs when upstream saturation pushes p99 latency above `{p99_budget_ms}ms` "
        f"or worker queues exceed capacity. Check `kubectl logs -n {namespace} deploy/{svc} --tail=150` "
        f"and inspect Prometheus series `http_request_duration_seconds_bucket{{service=\"{svc}\",region=\"{region}\"}}`.\n\n"
        f"## Connection Pooling, Cache TTL & Rollback Procedure\n"
        f"Keep PgBouncer pool size below `{pool_max}` per shard in transaction pooling mode and enforce Redis key "
        f"expiration at `{ttl_sec}s` with +/- 15% jitter to prevent hot-key stampedes. "
        f"If error rate exceeds 1% across two consecutive 5-minute windows in `{cluster}`, execute "
        f"`kubectl argo rollouts abort {svc} -n {namespace}` followed by `kubectl argo rollouts undo {svc}` "
        f"and post a status update referencing incident token `{err_code}` within 15 minutes.\n"
    )
    return Document(
        doc_id=doc_id,
        title=f"Service Runbook {svc} ({region} / {cluster})",
        source=f"scale/{doc_id}.md",
        content=content,
        doc_type="markdown",
        metadata={"doc_type": "markdown", "service_scope": scope, "region": region, "tier": tier},
    )


def generate_scale_runbooks(
    seed_docs: list[Document],
    target_chunks: int,
    chunk_size: int = 450,
    chunk_overlap: int = 80,
    chunk_unit: str = "chars",
    seed: int = 42,
) -> list[Document]:
    """Expand seed_docs with deterministic service runbooks until >= target_chunks chunks."""
    docs = list(seed_docs)
    unit: Literal["chars", "tokens"] = "tokens" if chunk_unit == "tokens" else "chars"
    current_chunks = len(
        chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap, chunk_unit=unit)
    )
    if current_chunks >= target_chunks:
        return docs

    rng = random.Random(seed)
    sample_doc = _make_synthetic_runbook(0, random.Random(seed))
    chunks_per_doc = max(
        1,
        len(chunk_documents([sample_doc], chunk_size=chunk_size, chunk_overlap=chunk_overlap, chunk_unit=unit)),
    )

    idx = 0
    while current_chunks < target_chunks:
        deficit = target_chunks - current_chunks
        batch_count = max(1, (deficit // chunks_per_doc) + 1)
        new_docs = [_make_synthetic_runbook(idx + offset, rng) for offset in range(batch_count)]
        new_chunks = len(
            chunk_documents(new_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap, chunk_unit=unit)
        )
        docs.extend(new_docs)
        current_chunks += new_chunks
        idx += batch_count

    return docs


def load_or_build_scale_corpus(
    seed_dir: str | Path,
    target_chunks: int,
    public_dir: str | Path | None = None,
    chunk_size: int = 450,
    chunk_overlap: int = 80,
) -> list[Document]:
    """Load bundled seed corpus (+ optional fetched public docs) and expand to target_chunks."""
    seed_docs = load_corpus_directory(seed_dir)
    if public_dir is not None and Path(public_dir).exists():
        existing_ids = {d.doc_id for d in seed_docs}
        for doc in load_corpus_directory(public_dir):
            if doc.doc_id not in existing_ids:
                seed_docs.append(doc)
                existing_ids.add(doc.doc_id)
    return generate_scale_runbooks(
        seed_docs=seed_docs,
        target_chunks=target_chunks,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
