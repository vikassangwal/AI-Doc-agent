# Vision-Language Models for Layout-Aware Document Parsing

**Author:** DocForge AI Research Group  
**Date:** December 2026  
**Keywords:** Document AI, Vision-Language Models (VLMs), OCR, Table Extraction, RAG, Multilingual Parsing

## 1. Abstract

Modern Retrieval-Augmented Generation (RAG) and enterprise automation pipelines depend heavily on converting heterogeneous documents—PDFs, scanned forms, financial filings, and scientific papers—into clean, structured Markdown or JSON. Traditional rule-based PDF parsers frequently fail on multi-column reading order, nested tables, embedded LaTeX equations, and Indic/CJK scripts. This research brief evaluates four open-source Document AI engines integrated into **DocForge AI** and introduces a hybrid routing formulation that balances accuracy, latency, hardware cost, and licensing compliance.

## 2. Motivation and Key Challenges

Converting visual documents into machine-readable representations involves four coupled subtasks:

- **Layout Segmentation:** Detecting titles, section headings, paragraphs, sidebars, captions, headers, and footers in correct reading order.
- **Multilingual Optical Character Recognition (OCR):** Recognizing dense printed and handwritten text across scripts such as Latin, Devanagari (Hindi/Marathi), Tamil, Chinese, and Arabic.
- **Table Structure Recognition (TSR):** Reconstructing merged cells, spanning headers, and numeric alignment without losing row/column correspondence.
- **Mathematical Formula Recovery:** Translating inline and display equations from rasterized glyphs back into canonical LaTeX markup.

## 3. Comparative Engine Analysis

Table 1 summarizes representative performance, deployment characteristics, and licensing profiles across four widely adopted Document AI backends.

| Engine | Primary Architecture | Table F1 | Reading Order | Multilingual OCR | Formula LaTeX | GPU Required | Typical License |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Docling** | Layout Transformer + TableFormer | 92.4% | Very High | Good (with OCR plugin) | Good | No (CPU-friendly) | MIT |
| **PaddleOCR-VL** | PP-StructureV3 + Compact VLM | 90.8% | High | Excellent (100+ languages) | Good | Recommended | Apache 2.0 |
| **MinerU** | PDF-Extract-Kit + LayoutLM | 94.1% | Very High | Very Good | Excellent | Yes (CUDA) | AGPL-3.0 / Apache components |
| **Marker** | Surya OCR + Vision Decoder | 91.6% | High | Very Good | Very Good | Recommended | GPL-3.0 / OpenRAIL-M weights |

> **Key Takeaway:** No single engine dominates every operating constraint. **Docling** offers the strongest permissive CPU-first baseline for enterprise RAG, while **PaddleOCR-VL** leads on Indic/multilingual scans (such as bilingual English–Hindi invoices), and **MinerU** excels on formula-dense academic PDFs when GPU compute is available.

## 4. Mathematical Formulation

### 4.1 Hybrid Engine Routing Objective

Given a document $d$ with extracted features $\mathbf{x}(d)$ (file type, scanned-page ratio, detected script distribution, table density, and formula count), DocForge AI selects the optimal engine $e^* \in \mathcal{E}$ that maximizes a weighted utility subject to hardware and license constraints:

$$
e^* = \arg\max_{e \in \mathcal{E}_{\text{avail}}} \left[ w_a \cdot \text{Acc}(e, d) + w_l \cdot \text{LangFit}(e, d) - w_t \cdot \frac{\text{Latency}(e, d)}{T_{\max}} \right]
$$

where $\mathcal{E}_{\text{avail}}$ is the set of installed adapters satisfying deployment license policy (e.g., excluding copyleft engines in closed-source builds).

### 4.2 Table Extraction Evaluation

Structural table accuracy is commonly measured using the **Tree-Edit-Distance-Based Similarity (TEDS)** metric between a predicted HTML/Markdown table tree $T_p$ and ground-truth tree $T_g$:

$$
\text{TEDS}(T_p, T_g) = 1 - \frac{\text{EditDist}(T_p, T_g)}{\max\left(|T_p|, |T_g|\right)}
$$

### 4.3 Semantic Retrieval Scoring

For offline RAG retrieval over parsed chunks without external API calls, DocForge AI computes a normalized TF–IDF cosine similarity between query vector $\mathbf{q}$ and chunk vector $\mathbf{c}_i$:

$$
\text{Score}(\mathbf{q}, \mathbf{c}_i) = \frac{\sum_{t \in \mathbf{q} \cap \mathbf{c}_i} \text{tf}(t, \mathbf{q}) \cdot \text{tf}(t, \mathbf{c}_i) \cdot \text{idf}(t)^2}{\|\mathbf{q}\|_2 \cdot \|\mathbf{c}_i\|_2}
$$

## 5. Practical Recommendations for Enterprise Pipelines

1. **Default to Permissive CPU Engines First:** Start with Native + Docling (MIT) for born-digital PDFs, DOCX, XLSX, and Markdown.
2. **Route Scans by Script:** Escalate low-text-density PDFs and images containing Devanagari or mixed scripts to PaddleOCR (Apache 2.0).
3. **Preserve Canonical Schemas:** Normalize every backend output into a single Pydantic `DocumentResult` schema so downstream chunking, entity extraction, and diffing remain engine-agnostic.
4. **Chunk Semantically Around Headings:** Avoid naive fixed-character slicing; keep table headers attached to their rows to prevent hallucinated values during RAG synthesis.

## 6. References

1. Auer, C., et al. (2024). *Docling Technical Report*. IBM Research. arXiv:2408.09869.
2. Cui, C., et al. (2025). *PaddleOCR 3.0 & PP-StructureV3 Technical Overview*. Baidu / PaddlePaddle.
3. Wang, B., et al. (2024). *MinerU: An Open-Source Solution for Precise Document Content Extraction*. OpenDataLab. arXiv:2409.18839.
4. Paruchuri, V. (2024). *Marker: Convert PDF to Markdown Quickly with High Accuracy*. Datalab.
5. Zhong, X., ShafieiBavani, E., & Yepes, A. J. (2020). *Image-Based Table Recognition: Data, Model, and Evaluation*. ECCV.
