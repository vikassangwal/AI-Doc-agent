# Third-Party Engine Attribution & License Notes

DocForge AI uses a **clean modular adapter architecture**. It does **not** copy or fork third-party source code into this repository. Instead, optional adapters invoke installed third-party packages dynamically when available.

Please review the license of each engine before commercial redistribution:

| Engine | Repository | Typical License | Notes |
| --- | --- | --- | --- |
| **Native Engine** | Built-in (DocForge AI) | MIT | Uses `pypdf` (BSD-3), `python-docx` (MIT), `openpyxl` (MIT), `beautifulsoup4` (MIT). |
| **Docling** | `docling-project/docling` | MIT | Permissive. Safe for commercial/enterprise RAG pipelines. |
| **PaddleOCR / PaddleOCR-VL** | `PaddlePaddle/PaddleOCR` | Apache 2.0 | Permissive. Excellent for 100+ languages & scans. |
| **MinerU** | `opendatalab/MinerU` | AGPL-3.0 / Apache components (verify version) | Check current model & code license for commercial deployment. |
| **Marker / Surya** | `datalab-to/marker` | GPL-3.0 code / OpenRAIL-M weights | Model weights have revenue-based commercial restrictions; verify before shipping. |
| **Unstructured** | `Unstructured-IO/unstructured` | Apache 2.0 | Permissive core ingestion library. |
| **PyMuPDF** | `pymupdf/PyMuPDF` | AGPL-3.0 / Commercial | Optional high-speed PDF engine; requires commercial license if closed-source. |

Always replace `"Your Name"` in `LICENSE`, `pyproject.toml`, and the **Branding Settings** in the Web UI with your own name or organization.
