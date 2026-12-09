"""Command-line interface for ingestion, querying, CI evaluation, and API serving."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn
from rich.console import Console
from rich.table import Table

from hybrid_rag.config import Settings
from hybrid_rag.evaluation import render_ablation_markdown, run_ablation_suite, sweep_hyperparameters
from hybrid_rag.ingestion import load_corpus_directory
from hybrid_rag.models import QueryRequest
from hybrid_rag.retrieval.pipeline import HybridRAGPipeline

console = Console()


def cmd_ingest(args: argparse.Namespace) -> int:
    settings = Settings()
    pipeline = HybridRAGPipeline(settings=settings)
    docs = load_corpus_directory(args.corpus_dir or settings.corpus_dir)
    count = pipeline.ingest_documents(docs, rebuild=args.rebuild)
    console.print(f"[green]Indexed {count} chunks from {len(docs)} documents.[/green]")
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    settings = Settings()
    pipeline = HybridRAGPipeline(settings=settings)
    pipeline.ensure_corpus_loaded()
    resp = pipeline.query(
        QueryRequest(
            query=args.question,
            strategy=args.strategy,
            top_k=args.top_k,
            use_cache=not args.no_cache,
        )
    )
    console.print(f"\n[bold cyan]Answer ({resp.strategy} | cache_hit={resp.cache_hit} | {resp.latency.total_ms:.1f} ms):[/bold cyan]")
    console.print(resp.answer)
    console.print(f"\n[dim]Citations: {', '.join(resp.citations)} | Est. Cost: ${resp.estimated_cost_usd:.6f}[/dim]")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    base = Settings()
    settings = Settings(
        embedding_backend=args.embedding_backend or base.embedding_backend,
        sparse_backend=args.sparse_backend or base.sparse_backend,
        reranker_backend=args.reranker_backend or base.reranker_backend,
        vector_store_backend=args.vector_store or base.vector_store_backend,
        qdrant_path=":memory:",
        fts5_db_path=":memory:",
        cache_db_path=":memory:",
    )
    if args.ci_fast:
        settings.embedding_backend = "tfidf"
        settings.reranker_backend = "lexical"
        settings.vector_store_backend = "memory"
        settings.thresholds_path = str(Path(settings.thresholds_path).with_name("eval_thresholds_fast.yaml"))

    pipeline = HybridRAGPipeline(settings=settings)
    pipeline.ingest_documents(load_corpus_directory(settings.corpus_dir), rebuild=True)
    report = run_ablation_suite(
        pipeline,
        top_k=args.top_k,
        save_reports=True,
        use_llm_judge=getattr(args, "llm_judge", False),
    )

    table = Table(title="4-Way Hybrid RAG Ablation Benchmark")
    for col in ("Strategy", "Recall@k", "MRR@k", "NDCG@k", "Ctx Prec", "Ctx Rec", "Faithful", "Ans Rel", "p95 (ms)"):
        table.add_column(col, justify="right" if col != "Strategy" else "left")

    for s in report.summaries:
        table.add_row(
            s.strategy,
            f"{s.recall_at_k:.3f}",
            f"{s.mrr_at_k:.3f}",
            f"{s.ndcg_at_k:.3f}",
            f"{s.context_precision:.3f}",
            f"{s.context_recall:.3f}",
            f"{s.faithfulness:.3f}",
            f"{s.answer_relevance:.3f}",
            f"{s.p95_latency_ms:.1f}",
        )
    console.print(table)
    console.print("\n" + render_ablation_markdown(report))

    if args.ci and report.gate_check is not None and not report.gate_check.passed:
        console.print("[bold red]CI Regression Gate FAILED[/bold red]")
        return 1
    return 0


def cmd_tune(args: argparse.Namespace) -> int:
    settings = Settings(
        embedding_backend=args.embedding_backend or Settings().embedding_backend,
        reranker_backend=args.reranker_backend or Settings().reranker_backend,
        vector_store_backend="memory",
        cache_enabled=False,
    )
    if args.fast:
        settings.embedding_backend = "tfidf"
        settings.reranker_backend = "lexical"

    chunk_sizes = tuple(int(x.strip()) for x in args.chunk_sizes.split(",") if x.strip())
    rrf_ks = tuple(int(x.strip()) for x in args.rrf_ks.split(",") if x.strip())
    save_path = Path(settings.reports_dir) / "tuning_results.json"

    trials = sweep_hyperparameters(
        base_settings=settings,
        chunk_sizes=chunk_sizes,
        rrf_ks=rrf_ks,
        strategy=args.strategy,
        top_k=args.top_k,
        max_cases=args.max_cases,
        save_path=save_path,
    )

    table = Table(title=f"Hyperparameter Sweep ({args.strategy})")
    for col in ("Chunk", "Overlap", "RRF k", "Dense W", "Sparse W", "Recall@k", "MRR@k", "Ctx Rec", "Faithful", "p95 (ms)", "Score"):
        table.add_column(col, justify="right")

    for t in trials[:10]:
        table.add_row(
            str(t.chunk_size),
            str(t.chunk_overlap),
            str(t.rrf_k),
            f"{t.dense_weight:.1f}",
            f"{t.sparse_weight:.1f}",
            f"{t.recall_at_k:.3f}",
            f"{t.mrr_at_k:.3f}",
            f"{t.context_recall:.3f}",
            f"{t.faithfulness:.3f}",
            f"{t.p95_latency_ms:.1f}",
            f"{t.composite_score:.4f}",
        )
    console.print(table)
    console.print(f"[green]Saved {len(trials)} trials to {save_path}[/green]")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    uvicorn.run("hybrid_rag.api.app:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hybrid-rag", description="Evaluated Hybrid-Search RAG CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest corpus documents into Qdrant + BM25")
    p_ing.add_argument("--corpus-dir", default=None)
    p_ing.add_argument("--rebuild", action="store_true")
    p_ing.set_defaults(func=cmd_ingest)

    p_q = sub.add_parser("query", help="Run a RAG query")
    p_q.add_argument("question")
    p_q.add_argument("--strategy", default="hybrid_rrf_rerank", choices=["dense_only", "sparse_only", "hybrid_rrf", "hybrid_rrf_rerank"])
    p_q.add_argument("--top-k", type=int, default=5)
    p_q.add_argument("--no-cache", action="store_true")
    p_q.set_defaults(func=cmd_query)

    p_ev = sub.add_parser("eval", help="Run 4-way ablation benchmark and regression gate")
    p_ev.add_argument("--top-k", type=int, default=5)
    p_ev.add_argument("--ci", action="store_true", help="Exit non-zero if regression gate fails")
    p_ev.add_argument("--ci-fast", action="store_true", help="Use deterministic fast tfidf/lexical/memory backends")
    p_ev.add_argument("--embedding-backend", default=None)
    p_ev.add_argument("--sparse-backend", default=None, choices=["bm25", "fts5"])
    p_ev.add_argument("--reranker-backend", default=None)
    p_ev.add_argument("--vector-store", default=None)
    p_ev.add_argument("--llm-judge", action="store_true", help="Score faithfulness/relevance using configured LLM")
    p_ev.set_defaults(func=cmd_eval)

    p_tune = sub.add_parser("tune", help="Sweep chunk_size, rrf_k, and dense/sparse weights")
    p_tune.add_argument("--strategy", default="hybrid_rrf_rerank", choices=["dense_only", "sparse_only", "hybrid_rrf", "hybrid_rrf_rerank"])
    p_tune.add_argument("--top-k", type=int, default=5)
    p_tune.add_argument("--chunk-sizes", default="350,450,600")
    p_tune.add_argument("--rrf-ks", default="20,60")
    p_tune.add_argument("--max-cases", type=int, default=None)
    p_tune.add_argument("--fast", action="store_true", help="Use deterministic fast tfidf/lexical backends")
    p_tune.add_argument("--embedding-backend", default=None)
    p_tune.add_argument("--reranker-backend", default=None)
    p_tune.set_defaults(func=cmd_tune)

    p_srv = sub.add_parser("serve", help="Start FastAPI server and dashboard UI")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--reload", action="store_true")
    p_srv.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
