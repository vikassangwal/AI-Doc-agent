"""Export helpers for Markdown, JSON, standalone HTML, CSV tables, and RAG JSONL."""

from __future__ import annotations

import csv
import html
import io
import json
import re

from docforge.core.schema import ChunkResult, DocumentResult

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_LIST_RE = re.compile(r"^[-*+]\s+(.*)$")
_ORDERED_LIST_RE = re.compile(r"^\d+[.)]\s+(.*)$")
_TABLE_SEP_RE = re.compile(r"^\|[\s:|-]+\|$")
_INLINE_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")


def _format_inline(text: str) -> str:
    escaped = html.escape(text)
    escaped = _INLINE_CODE_RE.sub(r"<code>\1</code>", escaped)
    escaped = _INLINE_BOLD_RE.sub(r"<strong>\1</strong>", escaped)
    return escaped


def _markdown_to_html_body(markdown: str) -> str:
    lines = markdown.splitlines()
    out: list[str] = []
    i = 0
    in_code = False
    code_buf: list[str] = []

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            if in_code:
                out.append(f"<pre><code>{html.escape(chr(10).join(code_buf))}</code></pre>")
                code_buf = []
                in_code = False
            else:
                in_code = True
            i += 1
            continue

        if in_code:
            code_buf.append(line)
            i += 1
            continue

        if not stripped:
            i += 1
            continue

        heading_match = _HEADING_RE.match(stripped)
        if heading_match:
            level = len(heading_match.group(1))
            out.append(f"<h{level}>{_format_inline(heading_match.group(2).strip())}</h{level}>")
            i += 1
            continue

        # Markdown table block
        if stripped.startswith("|") and stripped.endswith("|"):
            table_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            if table_lines:
                rows = [
                    [cell.strip() for cell in tl.strip("|").split("|")]
                    for tl in table_lines
                    if not _TABLE_SEP_RE.match(tl)
                ]
                if rows:
                    table_html = ["<table>", "<thead><tr>"]
                    for cell in rows[0]:
                        table_html.append(f"<th>{_format_inline(cell)}</th>")
                    table_html.append("</tr></thead>")
                    if len(rows) > 1:
                        table_html.append("<tbody>")
                        for row in rows[1:]:
                            table_html.append("<tr>")
                            for cell in row:
                                table_html.append(f"<td>{_format_inline(cell)}</td>")
                            table_html.append("</tr>")
                        table_html.append("</tbody>")
                    table_html.append("</table>")
                    out.append("".join(table_html))
            continue

        if stripped.startswith(">"):
            quote_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append(f"<blockquote>{_format_inline(' '.join(quote_lines))}</blockquote>")
            continue

        if _LIST_RE.match(stripped):
            items: list[str] = []
            while i < len(lines):
                m = _LIST_RE.match(lines[i].strip())
                if not m:
                    break
                items.append(f"<li>{_format_inline(m.group(1))}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue

        if _ORDERED_LIST_RE.match(stripped):
            items = []
            while i < len(lines):
                m = _ORDERED_LIST_RE.match(lines[i].strip())
                if not m:
                    break
                items.append(f"<li>{_format_inline(m.group(1))}</li>")
                i += 1
            out.append("<ol>" + "".join(items) + "</ol>")
            continue

        para_lines = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith("#")
                or nxt.startswith("```")
                or nxt.startswith("|")
                or nxt.startswith(">")
                or _LIST_RE.match(nxt)
                or _ORDERED_LIST_RE.match(nxt)
            ):
                break
            para_lines.append(nxt)
            i += 1
        out.append(f"<p>{_format_inline(' '.join(para_lines))}</p>")

    if in_code and code_buf:
        out.append(f"<pre><code>{html.escape(chr(10).join(code_buf))}</code></pre>")

    return "\n".join(out)


def export_markdown(doc: DocumentResult) -> str:
    """Export document as clean Markdown."""
    if doc.markdown and doc.markdown.strip():
        return doc.markdown
    return doc.plain_text or ""


def export_json(doc: DocumentResult) -> str:
    """Export full DocumentResult as pretty-printed JSON."""
    return json.dumps(doc.model_dump(mode="json"), indent=2, ensure_ascii=False)


def export_html(doc: DocumentResult) -> str:
    """Export document as a clean standalone styled HTML document."""
    title = html.escape(doc.metadata.filename or doc.doc_id)
    meta_engine = html.escape(doc.metadata.engine_used)
    body = _markdown_to_html_body(export_markdown(doc))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title}</title>
  <style>
    :root {{ color-scheme: light dark; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      line-height: 1.65;
      max-width: 860px;
      margin: 2rem auto;
      padding: 0 1.25rem;
      color: #1f2937;
      background: #ffffff;
    }}
    header {{
      border-bottom: 1px solid #e5e7eb;
      margin-bottom: 1.75rem;
      padding-bottom: 0.75rem;
    }}
    .meta {{ color: #6b7280; font-size: 0.875rem; }}
    h1, h2, h3, h4 {{ color: #111827; margin-top: 1.5rem; }}
    table {{ border-collapse: collapse; width: 100%; margin: 1.25rem 0; font-size: 0.92rem; }}
    th, td {{ border: 1px solid #d1d5db; padding: 0.5rem 0.75rem; text-align: left; }}
    th {{ background: #f3f4f6; font-weight: 600; }}
    pre {{ background: #111827; color: #f9fafb; padding: 0.9rem 1rem; border-radius: 6px; overflow-x: auto; }}
    code {{ background: #f3f4f6; padding: 0.12rem 0.35rem; border-radius: 4px; font-size: 0.9em; }}
    pre code {{ background: transparent; padding: 0; }}
    blockquote {{ border-left: 4px solid #6366f1; margin: 1rem 0; padding: 0.25rem 1rem; color: #4b5563; }}
  </style>
</head>
<body>
  <header>
    <h1>{title}</h1>
    <div class="meta">Pages: {doc.metadata.page_count} &middot; Words: {doc.metadata.word_count} &middot; Tables: {len(doc.tables)} &middot; Engine: {meta_engine}</div>
  </header>
  <main>
{body}
  </main>
</body>
</html>
"""


def export_tables_csv(doc: DocumentResult) -> str:
    """Export all extracted tables from the document into a single CSV string."""
    if not doc.tables:
        return ""

    buf = io.StringIO()
    writer = csv.writer(buf)
    for idx, table in enumerate(doc.tables):
        if idx > 0:
            writer.writerow([])
        label = table.caption or f"Table {table.table_id} (Page {table.page})"
        writer.writerow([label])
        if table.headers:
            writer.writerow(table.headers)
        for row in table.rows:
            writer.writerow(row)
    return buf.getvalue()


def export_chunks_jsonl(doc: DocumentResult, chunks: list[ChunkResult]) -> str:
    """Export chunks as LangChain/LlamaIndex-ready JSONL records."""
    lines: list[str] = []
    for chunk in chunks:
        record = {
            "id": chunk.chunk_id,
            "text": chunk.text,
            "metadata": {
                "doc_id": doc.doc_id,
                "filename": doc.metadata.filename,
                "chunk_index": chunk.index,
                "heading": chunk.heading,
                "page": chunk.page,
                "char_count": chunk.char_count,
                "word_count": chunk.word_count,
                "token_estimate": chunk.token_estimate,
                "strategy": chunk.strategy,
                "engine_used": doc.metadata.engine_used,
            },
        }
        lines.append(json.dumps(record, ensure_ascii=False))
    return "\n".join(lines)
