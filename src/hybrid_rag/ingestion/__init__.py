"""Document ingestion and section-aware chunking."""

from hybrid_rag.ingestion.chunker import chunk_document, chunk_documents
from hybrid_rag.ingestion.loader import load_corpus_directory, load_document_from_bytes
from hybrid_rag.ingestion.public_corpus import (
    PUBLIC_CORPUS_SOURCES,
    fetch_public_corpus,
    generate_scale_runbooks,
    load_or_build_scale_corpus,
)

__all__ = [
    "PUBLIC_CORPUS_SOURCES",
    "chunk_document",
    "chunk_documents",
    "fetch_public_corpus",
    "generate_scale_runbooks",
    "load_corpus_directory",
    "load_document_from_bytes",
    "load_or_build_scale_corpus",
]
