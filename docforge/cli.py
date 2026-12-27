"""Rich CLI for DocForge AI."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from docforge.core.schema import ProcessingOptions
from docforge.engines import engine_router
from docforge.pipeline import chunk_document, export_json, export_markdown, extract_entities

app = typer.Typer(
    name="docforge",
    help="DocForge AI — Unified AI Document Processing Studio CLI",
    add_completion=False,
)
console = Console()


@app.command()
def engines() -> None:
    """List all registered document processing engines and their status."""
    table = Table(title="DocForge AI — Pluggable Engines")
    table.add_column("ID", style="cyan bold")
    table.add_column("Name")
    table.add_column("Status")
    table.add_column("License")
    table.add_column("Install Command", style="dim")
    for eng in engine_router.list_engines():
        status = "[green]Active[/green]" if eng.available else "[yellow]Optional[/yellow]"
        table.add_row(eng.id, eng.name, status, eng.license, eng.install_command)
    console.print(table)


@app.command()
def parse(
    file: Path = typer.Argument(..., exists=True, readable=True, help="Input document path"),
    engine: str = typer.Option("auto", "--engine", "-e", help="Engine ID or 'auto'"),
    fmt: str = typer.Option("markdown", "--format", "-f", help="Output: markdown | json"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Optional output file"),
) -> None:
    """Parse a document into structured Markdown or JSON."""
    opts = ProcessingOptions(engine=engine)
    doc = engine_router.process(file, opts, original_filename=file.name)
    text = export_json(doc) if fmt.lower() == "json" else export_markdown(doc)
    if output:
        output.write_text(text, encoding="utf-8")
        console.print(f"[green]Saved[/green] {output} (engine={doc.metadata.engine_used}, {doc.metadata.word_count} words)")
    else:
        console.print(text)


@app.command()
def extract(
    file: Path = typer.Argument(..., exists=True, readable=True, help="Input document path"),
    hint: str = typer.Option("auto", "--type", "-t", help="Doc type hint: auto | invoice | contract | research"),
) -> None:
    """Extract structured entities, key-value pairs, and line items."""
    doc = engine_router.process(file, ProcessingOptions(doc_type_hint=hint), original_filename=file.name)
    ent = extract_entities(doc, doc_type_hint=hint)
    console.print_json(ent.model_dump_json(indent=2))


@app.command()
def chunk(
    file: Path = typer.Argument(..., exists=True, readable=True, help="Input document path"),
    size: int = typer.Option(200, "--size", "-s", help="Chunk size in words"),
    overlap: int = typer.Option(30, "--overlap", help="Overlap in words"),
    strategy: str = typer.Option("semantic", "--strategy", help="semantic | recursive | sliding"),
) -> None:
    """Split a document into RAG-ready chunks."""
    doc = engine_router.process(file, ProcessingOptions(), original_filename=file.name)
    chunks = chunk_document(doc, chunk_size=size, chunk_overlap=overlap, strategy=strategy)
    console.print(f"[bold]{len(chunks)}[/bold] chunks generated ({strategy}):")
    for c in chunks:
        console.print(f"\n[cyan]--- Chunk #{c.index + 1} ({c.word_count}w, ~{c.token_estimate} tok) ---[/cyan]")
        console.print(c.text)


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host", "-h", help="Bind host"),
    port: int = typer.Option(8000, "--port", "-p", help="Bind port"),
    reload: bool = typer.Option(False, "--reload", help="Auto-reload on code changes"),
) -> None:
    """Start the DocForge AI Web UI Studio and REST API server."""
    console.print(f"[green bold]Starting DocForge AI Studio[/green bold] at http://{host}:{port}")
    uvicorn.run("docforge.api.server:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
