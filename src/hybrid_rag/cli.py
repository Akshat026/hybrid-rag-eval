"""Command-line interface for ingestion, querying, CI evaluation, and API serving."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn
from rich.console import Console
from rich.table import Table

from hybrid_rag.config import Settings
from hybrid_rag.evaluation import (
    ALL_STRATEGIES,
    CORE_STRATEGIES,
    calibrate_judge,
    render_ablation_markdown,
    render_calibration_markdown,
    render_scale_benchmark_markdown,
    run_ablation_suite,
    run_scale_benchmark,
    sweep_hyperparameters,
)
from hybrid_rag.generation.llm import build_llm_provider
from hybrid_rag.ingestion import fetch_public_corpus, load_corpus_directory, load_or_build_scale_corpus
from hybrid_rag.models import QueryRequest
from hybrid_rag.retrieval.embeddings import build_embedder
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
        entailment_backend=args.entailment_backend or base.entailment_backend,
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

    compare_specs: list[tuple[str, str]] | None = None
    raw_cmp = getattr(args, "compare_embedders", None)
    if raw_cmp:
        compare_specs = []
        for entry in raw_cmp.split(","):
            item = entry.strip()
            if not item:
                continue
            if ":" in item:
                b, m = item.split(":", maxsplit=1)
                compare_specs.append((b.strip(), m.strip()))
            else:
                compare_specs.append(("huggingface", item))

    strategies = CORE_STRATEGIES if getattr(args, "core_only", False) else ALL_STRATEGIES
    report = run_ablation_suite(
        pipeline,
        strategies=strategies,
        top_k=args.top_k,
        save_reports=True,
        use_llm_judge=getattr(args, "llm_judge", False),
        split=getattr(args, "split", "all"),
        compare_embedder_specs=compare_specs,
    )

    table = Table(title="Hybrid RAG Retrieval Ablation Benchmark")
    for col in ("Strategy", "Recall@k", "MRR@k", "NDCG@k", "Ctx Prec", "Ctx Rec", "Faithful", "Entail", "Ans Rel", "p95 (ms)"):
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
            f"{s.citation_entailment_rate:.3f}" if s.citation_entailment_rate is not None else "-",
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

    table = Table(title=f"Hyperparameter Sweep ({args.strategy} | tune -> held_out)")
    for col in ("Chunk", "Overlap", "RRF k", "Dense W", "Sparse W", "Tune Rec", "Tune MRR", "Tune Score", "HO Rec", "HO MRR", "HO Score"):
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
            f"{t.composite_score:.4f}",
            f"{t.held_out_recall_at_k:.3f}" if t.held_out_recall_at_k is not None else "-",
            f"{t.held_out_mrr_at_k:.3f}" if t.held_out_mrr_at_k is not None else "-",
            f"{t.held_out_composite_score:.4f}" if t.held_out_composite_score is not None else "-",
        )
    console.print(table)
    console.print(f"[green]Saved {len(trials)} trials to {save_path}[/green]")
    return 0


def cmd_calibrate_judge(args: argparse.Namespace) -> int:
    base = Settings()
    settings = Settings(
        llm_provider=args.llm_provider or ("mock" if args.fast else base.llm_provider),
        embedding_backend="tfidf" if args.fast else base.embedding_backend,
    )
    cal_path = Path(args.dataset or (Path(settings.golden_dataset_path).parent / "judge_calibration_set.json"))
    save_json = Path(settings.reports_dir) / "judge_calibration.json"
    save_md = Path(settings.reports_dir) / "judge_calibration.md"

    llm = build_llm_provider(settings) if settings.llm_provider != "mock" else None
    embedder = build_embedder(settings.embedding_backend, settings.embedding_model) if settings.embedding_backend == "tfidf" else None
    report = calibrate_judge(
        judge_or_llm=llm,
        calibration_path=cal_path,
        embedder=embedder,
        threshold=args.threshold,
        save_path=save_json,
    )
    md = render_calibration_markdown(report)
    save_md.parent.mkdir(parents=True, exist_ok=True)
    save_md.write_text(md + "\n", encoding="utf-8")
    console.print(md)
    console.print(f"[green]Saved calibration report to {save_json} and {save_md}[/green]")
    return 0


def cmd_fetch_corpus(args: argparse.Namespace) -> int:
    base = Settings()
    out_dir = Path(args.out_dir or (Path(base.corpus_dir).parent / "public_corpus"))
    presets = tuple(p.strip() for p in args.presets.split(",") if p.strip())
    saved: list[Path] = []
    if not args.offline_only:
        saved = fetch_public_corpus(out_dir=out_dir, presets=presets, max_docs=args.max_docs)
        console.print(f"[cyan]Fetched {len(saved)} public runbook files into {out_dir}[/cyan]")

    if args.target_chunks:
        docs = load_or_build_scale_corpus(
            seed_dir=base.corpus_dir,
            target_chunks=args.target_chunks,
            public_dir=out_dir if out_dir.exists() else None,
            chunk_size=base.chunk_size,
            chunk_overlap=base.chunk_overlap,
        )
        scale_dir = out_dir / f"scale_{args.target_chunks}"
        scale_dir.mkdir(parents=True, exist_ok=True)
        for doc in docs:
            (scale_dir / f"{doc.doc_id}.md").write_text(doc.content, encoding="utf-8")
        console.print(f"[green]Materialized {len(docs)} documents (>= {args.target_chunks} chunks) in {scale_dir}[/green]")
    return 0


def cmd_scale_bench(args: argparse.Namespace) -> int:
    base = Settings()
    settings = Settings(
        embedding_backend="tfidf" if args.fast else (args.embedding_backend or base.embedding_backend),
        reranker_backend="lexical" if args.fast else (args.reranker_backend or base.reranker_backend),
        vector_store_backend=args.vector_store or ("memory" if args.fast else base.vector_store_backend),
        sparse_backend=args.sparse_backend or base.sparse_backend,
        corpus_dir=args.corpus_dir or base.corpus_dir,
        qdrant_path=":memory:",
        fts5_db_path=":memory:",
        cache_db_path=":memory:",
        cache_enabled=False,
    )
    tiers = [int(x.strip()) for x in args.tiers.split(",") if x.strip()]
    save_dir = Path(args.save_dir or settings.reports_dir)
    public_dir = Path(args.public_dir) if args.public_dir else None

    report = run_scale_benchmark(
        tiers=tiers,
        base_settings=settings,
        public_corpus_dir=public_dir,
        num_queries=args.queries,
        top_k=args.top_k,
        save_dir=save_dir,
    )
    md = render_scale_benchmark_markdown(report)
    console.print(md)
    console.print(f"[green]Saved scale benchmark to {save_dir / 'scale_benchmark.json'} and {save_dir / 'scale_benchmark.md'}[/green]")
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
    p_q.add_argument("--strategy", default="hybrid_rrf_rerank", choices=list(ALL_STRATEGIES))
    p_q.add_argument("--top-k", type=int, default=5)
    p_q.add_argument("--no-cache", action="store_true")
    p_q.set_defaults(func=cmd_query)

    p_ev = sub.add_parser("eval", help="Run multi-strategy ablation benchmark and regression gate")
    p_ev.add_argument("--top-k", type=int, default=5)
    p_ev.add_argument("--ci", action="store_true", help="Exit non-zero if regression gate fails")
    p_ev.add_argument("--ci-fast", action="store_true", help="Use deterministic fast tfidf/lexical/memory backends")
    p_ev.add_argument("--core-only", action="store_true", help="Evaluate only the 4 core baseline strategies")
    p_ev.add_argument("--embedding-backend", default=None)
    p_ev.add_argument("--sparse-backend", default=None, choices=["bm25", "fts5"])
    p_ev.add_argument("--reranker-backend", default=None)
    p_ev.add_argument("--vector-store", default=None)
    p_ev.add_argument("--entailment-backend", default=None, choices=["lexical", "nli"])
    p_ev.add_argument("--split", default="all", choices=["all", "tune", "held_out"])
    p_ev.add_argument("--llm-judge", action="store_true", help="Score faithfulness/relevance using configured LLM")
    p_ev.add_argument(
        "--compare-embedders",
        default=None,
        help="Comma-separated backend:model pairs (e.g. huggingface:BAAI/bge-small-en-v1.5,huggingface:BAAI/bge-base-en-v1.5)",
    )
    p_ev.set_defaults(func=cmd_eval)

    p_cal = sub.add_parser("calibrate-judge", help="Calibrate LLMJudge against 50 human-labeled answers")
    p_cal.add_argument("--dataset", default=None, help="Path to judge_calibration_set.json")
    p_cal.add_argument("--llm-provider", default=None, choices=["mock", "gemini", "openai", "ollama"])
    p_cal.add_argument("--threshold", type=float, default=0.60)
    p_cal.add_argument("--fast", action="store_true", help="Run offline using entailment + tfidf fallback")
    p_cal.set_defaults(func=cmd_calibrate_judge)

    p_fetch = sub.add_parser("fetch-corpus", help="Download public K8s/SRE/postmortem docs and optionally expand corpus")
    p_fetch.add_argument("--presets", default="k8s,postmortems,sre")
    p_fetch.add_argument("--max-docs", type=int, default=None)
    p_fetch.add_argument("--target-chunks", type=int, default=None, help="Materialize expanded scale corpus (e.g. 5000)")
    p_fetch.add_argument("--out-dir", default=None)
    p_fetch.add_argument("--offline-only", action="store_true", help="Skip network downloads and expand local seed corpus only")
    p_fetch.set_defaults(func=cmd_fetch_corpus)

    p_scale = sub.add_parser("scale-bench", help="Benchmark ingest throughput, RSS memory, and latency across 5k-50k chunks")
    p_scale.add_argument("--tiers", default="5000,15000,50000", help="Comma-separated chunk targets")
    p_scale.add_argument("--queries", type=int, default=25, help="Number of held-out queries per strategy")
    p_scale.add_argument("--top-k", type=int, default=5)
    p_scale.add_argument("--fast", action="store_true", help="Use tfidf/lexical/memory backends")
    p_scale.add_argument("--embedding-backend", default=None)
    p_scale.add_argument("--reranker-backend", default=None)
    p_scale.add_argument("--vector-store", default=None)
    p_scale.add_argument("--sparse-backend", default=None, choices=["bm25", "fts5"])
    p_scale.add_argument("--corpus-dir", default=None)
    p_scale.add_argument("--public-dir", default=None)
    p_scale.add_argument("--save-dir", default=None)
    p_scale.set_defaults(func=cmd_scale_bench)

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
