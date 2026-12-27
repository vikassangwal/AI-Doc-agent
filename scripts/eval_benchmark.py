"""Repeatable evaluation & benchmark suite for DocForge AI.

Measures parsing latency, word/table/formula counts, probe scores,
and Hybrid RAG (BM25 + SQLite Vector RRF + Rerank) Hit@1 / Hit@3 accuracy.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from docforge.core.schema import ProcessingOptions
from docforge.engines import engine_router
from docforge.pipeline import chunk_document, extract_entities
from docforge.probe import run_full_probe
from docforge.rag import HybridRetriever

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"

EVAL_QUERIES = [
    ("GSTIN grand total CGST SGST", "sample_invoice_in.txt"),
    ("DPDP Act 2023 AI model training", "sample_contract_v2.md"),
    ("99.5% monthly availability Bengaluru", "sample_contract_v1.md"),
    ("OmniDocBench Docling PaddleOCR-VL MinerU", "sample_research_paper.md"),
    ("Hindi_OCR_Acc Table_F1 Latency_ms", "sample_metrics.csv"),
]


def main() -> int:
    console = Console()
    parse_table = Table(title="DocForge AI — Sample Parsing & Probe Benchmark")
    parse_table.add_column("File", style="cyan")
    parse_table.add_column("Latency (ms)", justify="right")
    parse_table.add_column("Words", justify="right")
    parse_table.add_column("Tables", justify="right")
    parse_table.add_column("Chunks", justify="right")
    parse_table.add_column("Doc Type")
    parse_table.add_column("Probe Score", justify="right")

    with tempfile.TemporaryDirectory() as tmp:
        retriever = HybridRetriever(db_path=Path(tmp) / "bench_vec.db")
        for path in sorted(SAMPLES_DIR.iterdir()):
            if not path.is_file():
                continue
            t0 = time.perf_counter()
            doc = engine_router.process(path, ProcessingOptions(), original_filename=path.name)
            chunks = chunk_document(doc, chunk_size=180, chunk_overlap=30, strategy="semantic")
            entities = extract_entities(doc)
            probe = run_full_probe(doc, entities)
            retriever.index_document(doc, chunks)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            parse_table.add_row(
                path.name,
                f"{elapsed_ms:.1f}",
                str(doc.metadata.word_count),
                str(len(doc.tables)),
                str(len(chunks)),
                entities.doc_type_detected,
                f"{probe['overall_score']}/100",
            )

        console.print(parse_table)

        rag_table = Table(title="Hybrid RAG Retrieval Accuracy (BM25 + Vector RRF + Rerank)")
        rag_table.add_column("Query", style="white")
        rag_table.add_column("Expected")
        rag_table.add_column("Top-1", style="cyan")
        rag_table.add_column("Hit@1")
        rag_table.add_column("Hit@3")

        hit1 = 0
        hit3 = 0
        for q, expected in EVAL_QUERIES:
            hits = retriever.search(q, top_k=3, use_rerank=True)
            names = [h["filename"] for h in hits]
            top1 = names[0] if names else "—"
            is_h1 = top1 == expected
            is_h3 = expected in names
            hit1 += int(is_h1)
            hit3 += int(is_h3)
            rag_table.add_row(
                q,
                expected,
                top1,
                "[green]PASS[/green]" if is_h1 else "[red]FAIL[/red]",
                "[green]PASS[/green]" if is_h3 else "[red]FAIL[/red]",
            )

        console.print(rag_table)
        total = len(EVAL_QUERIES)
        console.print(
            f"[bold]Summary:[/bold] Hit@1 = [green]{hit1}/{total} ({hit1*100//total}%)[/green] | "
            f"Hit@3 = [green]{hit3}/{total} ({hit3*100//total}%)[/green]"
        )
        return 0 if hit3 == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
