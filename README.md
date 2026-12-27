# DocForge AI

**Unified AI Document Intelligence Studio** — a modular, MIT-licensed document processing platform that combines pluggable OCR/layout parsing engines behind one canonical schema, with semantic RAG chunking, structured entity extraction, offline TF–IDF search, document diffing, a FastAPI backend, a Rich/Typer CLI, and an interactive Web UI.

> Clean adapter architecture: DocForge AI does **not** fork or copy third-party engine source code. Optional backends are dynamically detected and invoked when installed.

---

## Key Features

- **Unified Multi-Engine Routing (`auto` mode):** Automatically picks the best installed adapter based on file format, language, layout complexity, and license policy.
- **Canonical Output Schema (`DocumentResult`):** Every engine returns normalized Markdown, plain text, layout blocks, structured tables, LaTeX formulas, and rich metadata.
- **RAG-Ready Chunking:** `semantic` (heading-aware), `recursive`, and `sliding` window chunking with configurable size, overlap, and token estimates.
- **Structured Extraction:** Automatic detection of document type (`invoice`, `contract`, `research`, `general`), key–value fields (GSTIN, PAN, Invoice No, Dates, Emails, Phones, Totals), entities, and line items.
- **Offline Semantic Search:** Fast local TF–IDF retrieval across parsed chunks with zero external API keys required.
- **Interactive Diff / Compare View:** Compare contract or policy revisions side-by-side (try `samples/sample_contract_v1.md` vs `samples/sample_contract_v2.md`).
- **Customizable Branding:** Rebrand app name, author, and tagline via environment variables or the Web UI.

---

## Architecture

```mermaid
flowchart LR
    UI["Web UI / CLI / REST Client"] --> API["FastAPI Server (docforge.api)"]
    API --> Router["Engine Router (auto / manual)"]

    subgraph Engines["Pluggable Engine Adapters (docforge.engines)"]
        Native["Native Engine (MIT)"]
        Docling["Docling (MIT)"]
        Paddle["PaddleOCR / VL (Apache 2.0)"]
        MinerU["MinerU (AGPL-3.0*)"]
        Marker["Marker / Surya (GPL-3.0*)"]
        Unstructured["Unstructured (Apache 2.0)"]
        PyMuPDF["PyMuPDF (AGPL-3.0*)"]
    end

    Router --> Native
    Router --> Docling
    Router --> Paddle
    Router --> MinerU
    Router --> Marker
    Router --> Unstructured
    Router --> PyMuPDF

    Engines --> Schema["Canonical DocumentResult Schema"]
    Schema --> Pipeline["Pipeline (Chunker · Extractor · Search · Diff)"]
    Pipeline --> Out["Markdown · JSON · RAG Chunks · Entities · Diff"]
```

```text
docforge-ai/
├── docforge/
│   ├── core/          # Canonical Pydantic schema, BaseEngine contract, AppSettings
│   ├── engines/       # Modular adapters (Native, Docling, PaddleOCR, MinerU, Marker, Unstructured, PyMuPDF)
│   ├── pipeline/      # Chunking, structured extraction, search, and diffing
│   ├── api/           # FastAPI application & REST endpoints
│   ├── web/           # Interactive browser studio
│   └── cli.py         # Typer + Rich command-line interface
├── samples/           # Ready-to-test invoice, research paper, contracts (v1/v2), metrics CSV
├── tests/             # Pytest suite
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── ATTRIBUTION.md
└── LICENSE
```

---

## Integrated Engine Adapters

| Engine | Adapter ID | License | GPU | Best For | Install Extra |
| --- | --- | --- | --- | --- | --- |
| **Native Engine** | `native` | MIT | No | Born-digital PDF, DOCX, XLSX, CSV, HTML, MD, TXT (built-in) | *(Included)* |
| **Docling** | `docling` | MIT | No | Enterprise RAG, complex layouts & tables on CPU | `pip install ".[docling]"` |
| **PaddleOCR / VL** | `paddleocr` | Apache 2.0 | Recommended | Scans & 100+ languages (English, Hindi, Marathi, CJK) | `pip install ".[paddleocr]"` |
| **MinerU** | `mineru` | AGPL-3.0 / Apache* | Yes | Academic PDFs, dense tables, LaTeX formulas | `pip install ".[mineru]"` |
| **Marker / Surya** | `marker` | GPL-3.0 / OpenRAIL-M* | Recommended | Fast PDF-to-Markdown with vision decoding | `pip install ".[marker]"` |
| **Unstructured** | `unstructured` | Apache 2.0 | No | Broad multi-format enterprise document ingestion | `pip install ".[unstructured]"` |
| **PyMuPDF** | `pymupdf` | AGPL-3.0 / Commercial* | No | Ultra-fast PDF text extraction | `pip install ".[pymupdf]"` |

---

## Quickstart

### 1. Local Python Installation

```bash
cd docforge-ai
python3 -m venv .venv
source .venv/bin/activate

# Install core (Native engine, FastAPI, Web UI, CLI)
pip install -e .

# Optional: add permissive engines or dev tools
pip install -e ".[docling]"
pip install -e ".[dev]"
```

### 2. Start the Web Studio & API Server

```bash
uvicorn docforge.api.app:app --host 0.0.0.0 --port 8000 --reload
```

Open `http://localhost:8000` in your browser (or `http://localhost:8000/docs` for interactive OpenAPI/Swagger docs).

### 3. Run with Docker / Docker Compose

```bash
docker compose up --build
```

The service listens on port `8000`. Optional environment variables can be placed in a `.env` file in the project root (see [Customize Branding](#customize-branding)).

---

## API Endpoints

Core REST endpoints exposed by the FastAPI server (check `/docs` for full request/response schemas):

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Service health check & active version |
| `GET` | `/api/config` | Current runtime & branding settings |
| `GET` | `/api/engines` | List all engine adapters, availability, and license metadata |
| `POST` | `/api/parse` | Upload and parse a document into the canonical `DocumentResult` schema |
| `POST` | `/api/chunk` | Generate RAG chunks (`semantic`, `recursive`, `sliding`) |
| `POST` | `/api/extract` | Run structured entity & key–value extraction |
| `POST` | `/api/search` | Offline TF–IDF semantic search across parsed document chunks |
| `POST` | `/api/diff` | Compare two documents or contract versions |
| `GET` | `/api/samples` | List built-in sample documents from `samples/` |

---

## CLI Usage

DocForge AI installs the `docforge` command via Typer + Rich:

```bash
# Show available commands and options
docforge --help

# Inspect installed engine adapters and licenses
docforge engines

# Parse a document using auto-routing (or force an engine)
docforge parse samples/sample_invoice_in.txt
docforge parse samples/sample_research_paper.md --engine native

# Launch the FastAPI server & Web Studio
docforge serve --host 0.0.0.0 --port 8000
```

---

## Sample Documents (`samples/`)

| File | Description | Great For Testing |
| --- | --- | --- |
| `sample_invoice_in.txt` | Bilingual English + Hindi Indian B2B GST Invoice (GSTIN, PAN, HSN/SAC, ₹ line items, CGST/SGST) | Entity extraction, multilingual parsing |
| `sample_research_paper.md` | AI research brief on Vision-Language Models with comparison table, `$$...$$` LaTeX formulas & citations | Markdown tables, formulas, semantic chunking |
| `sample_contract_v1.md` | SaaS Master Service Agreement (v1.0) | Contract parsing & Diff baseline |
| `sample_contract_v2.md` | Updated MSA (v2.0) with Net 45, 99.9% SLA, AI Data Processing & DPDP Act clause | Side-by-side Diff / Compare view |
| `sample_metrics.csv` | Benchmark dataset comparing latency, Table F1, Hindi OCR accuracy, GPU & license | Tabular CSV ingestion |

---

## Licensing Safety Notes

The DocForge AI core and built-in **Native Engine** are released under the **MIT License**. When installing optional third-party adapters, review each backend's license before commercial or closed-source redistribution (see [ATTRIBUTION.md](ATTRIBUTION.md) for details):

- **Permissive (Safe for Commercial Use):** Native Engine (`MIT`), Docling (`MIT`), PaddleOCR (`Apache 2.0`), Unstructured (`Apache 2.0`).
- **Copyleft / Restricted Weights (Verify Before Shipping):** MinerU (`AGPL-3.0` / Apache components), Marker / Surya (`GPL-3.0` code / `OpenRAIL-M` weights), PyMuPDF (`AGPL-3.0` / Commercial license option).

---

## Customize Branding

Replace `"Your Name"` with your own name or organization in three quick places:

1. **Environment variables** (or `.env` for Docker Compose):
   ```env
   DOCFORGE_APP_NAME="My Doc Studio"
   DOCFORGE_AUTHOR_NAME="Your Name"
   DOCFORGE_TAGLINE="Private AI Document Intelligence"
   DOCFORGE_DEFAULT_ENGINE="auto"
   DOCFORGE_DEFAULT_LANGUAGE="auto"
   ```
2. **Project metadata:** Update `authors` in [`pyproject.toml`](pyproject.toml) and the copyright holder in [`LICENSE`](LICENSE).
3. **Web UI:** Open **Branding Settings** in the studio to customize display name, author, and tagline at runtime.

---

## License

MIT License — see [LICENSE](LICENSE).
