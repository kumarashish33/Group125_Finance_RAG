# Ingestion and retrieval design

The pipeline reads a CSV manifest, extracts PDF and TXT text, and uses Tesseract for images and scanned pages. It writes a FAISS index and its chunk metadata as a single local bundle. Member 3 can import `Retriever` from `ingestion_retrieval.py` and call `Retriever(bundle_path).search(question, k=5)`. Each returned record includes its text, source metadata, extraction method, page number when applicable, and cosine similarity.

## Setup and smoke test

```powershell
python -m pip install -r requirements.txt
python retrieval_smoke_test.py
python retrieval_smoke_test.py --tesseract 'C:\Program Files\Tesseract-OCR\tesseract.exe'
```

The first run downloads the MiniLM model. The default smoke test creates fictional finance fixtures for TXT and native PDF extraction. The second command also exercises OCR on an image and a scanned PDF page when Tesseract with English language data is available. Each run reports expected document and page ranks, hit rate at 1 and 3, and mean reciprocal rank at 3. Its temporary corpus and bundle are removed after evaluation.

### Local retrieval results

The native Windows smoke run using MiniLM, FAISS, and Tesseract indexed five synthetic chunks with zero extraction issues. All expected sources ranked first, including the correct page for each PDF.

| Synthetic question topic | Format | Expected PDF page | Rank |
| --- | --- | --- | --- |
| Repo rate cut | TXT | | 1 |
| Automotive operating profit | Multi-page PDF | 2 | 1 |
| Equity trading volume | Single-page PDF | 1 | 1 |
| Consumer price inflation | PNG OCR | | 1 |
| Nonperforming loans | Scanned PDF OCR | 1 | 1 |

Hit@1, Hit@3 and MRR@3 were all 1.00 on this five-question smoke test. Evaluate retrieval on labeled questions against the approved corpus before reporting assignment-level quality.

## Indexing and querying

```powershell
python ingestion_retrieval.py index --root . --manifest manifest.csv --mode test --store vector_store/test.zip
python ingestion_retrieval.py query --store vector_store/test.zip --k 5 "What was the change in the policy rate?"
```

The manifest requires `path,document_id,use,verification_status`. It can also include `document_title,publisher,source_url,publication_date,document_type,scanned_pages`. Paths are relative to the supplied root. Designate each test document with `use=test`. For a team-approved run, use a dedicated output bundle and select `--mode approved`. It requires both `use=approved` and `verification_status=approved` on each included row. Carry those statuses over from the team's decision. Generated OCR TXT files, working copies, metadata and verification copies are excluded. Give each original a unique document ID. Set `scanned_pages` to a semicolon-separated list of one-based page numbers, `none` after confirming that OCR is unnecessary, or leave it empty to attempt OCR on pages with no extractable text.

The build prints the chunk count, excluded records, and extraction issues. Review issues before handing off the index. The source files and validation records remain read-only during indexing. Use locally generated bundles.

The local handover has a prefilled `dataset/ingestion_manifest.csv` for use with `--root dataset`. Its 19 source records are pending. Update a record's use and verification status after the team approves that source for ingestion.

## Baseline choices

- **Chunking.** Start with 220 MiniLM tokenizer tokens and 35 tokens of overlap. This leaves room below the model's input limit and retains some context across breaks. Each PDF chunk stays on one page for citations. Page boundaries can split tables or multi-page evidence. Use labeled queries to tune these values.
- **Embedding and vector search.** MiniLM provides compact CPU embeddings. L2-normalized embeddings searched with FAISS inner product yield cosine similarity. Exact search makes a reproducible baseline at this corpus size. Cosine similarity is a ranking signal whose scores require calibration for any grading thresholds.
- **Retrieval.** Start at fixed Top‑5 and measure page-level Recall@5, MRR, and latency on labeled finance questions once the corpus is approved. Include paraphrases, year-specific questions, tables, chart evidence, multi-source questions, and unanswerable prompts. Manually check numerical values against source pages.

## Task B enhancement proposals — not implemented

These are design proposals, not runtime capabilities. The current workflow uses a deterministic heuristic grader, fixed Top-K per retrieval round, and the existing evaluation cases.

### Lightweight local graders

Replace per-passage remote grader calls with a locally run, compact relevance model (for example a DeBERTa NLI model or a MiniLM cross-encoder), retaining deterministic checks for financial entity, period, figure, and unit alignment. Evaluate any candidate against a human-labeled set of finance query/chunk pairs, including wrong-period and wrong-unit near misses. Report precision, recall, F1, false-positive rate on near misses, CPU/GPU latency, and memory alongside the current heuristic baseline. A compact instruction model such as TinyLlama is an alternative to test, not an assumed drop-in replacement. For groundedness, use a small NLI model to score claim/evidence entailment, but retain an explicit numeric/unit/period verifier because generic entailment may miss finance-specific mismatches.

### Adaptive retrieval depth

Estimate query complexity from the number of requested entities, periods, units, and comparison or multi-part clauses. Use that estimate to choose an initial depth (for example, 3 for a simple lookup, 5 for a normal question, and 8 for a multi-part comparison), then grade evidence coverage and expand in bounded steps up to 10 only when requested facts remain uncovered or retrieved support conflicts. Deduplicate overlapping chunks and carry forward previously graded evidence. Return insufficient evidence when the cap is reached without coverage. Tune complexity rules and grader cutoffs on labeled development questions, then compare against fixed Top‑5 on a held-out set. Report evidence recall, citation accuracy, abstention on unsupported questions, median retrieved chunks, and p95 latency.

### Automated red-teaming

Create a reproducible adversarial and out-of-domain suite containing unsupported finance questions, wrong-entity and wrong-period near misses, unit/currency substitutions, contradictory passages, misleading OCR/table layouts, and retrieved text containing prompt-injection instructions. Include paraphrased questions and questions whose answer is absent despite high lexical similarity. Score answer leakage on unanswerable cases, unsupported-claim rate, false-positive groundedness rate, citation correctness, and correct abstention. Keep the suite separate from development prompts and report per-category failures; do not treat a passing synthetic suite as proof of production safety.

## Literature review contribution

### Corrective Retrieval Augmented Generation

Shi-Qi Yan, Jia-Chen Gu, Yun Zhu, and Zhen-Hua Ling. Findings of IJCNLP-AACL, 2026. The authors address how to recover when initial search produces weak context. The published version uses a closed-loop agent to choose among retrieval, evaluation, and supplementation tools. It reports gains across five evaluated datasets. For finance, generic evaluation leaves open whether retrieval preserves period, unit, and source identity. Its evaluation-driven control loop motivates checking evidence before deciding whether to retrieve again. [ACL Anthology](https://aclanthology.org/2026.findings-aacl.151/)

### RE-RAG — Improving Open-Domain QA Performance and Interpretability with Relevance Estimator in Retrieval-Augmented Generation

Kiseung Kim and Jay-Yoon Lee. EMNLP, 2024. The paper studies how irrelevant passages undermine question answering. Its relevance estimator learns from question–answer pairs without passage relevance labels and produces confidence used to select useful passages or abstain. The authors report gains with the generator used during training and with other language models. The open-domain evidence leaves finance-specific threshold calibration as an evaluation question. Use its confidence distinction to test when to expand retrieval or return insufficient evidence. [ACL Anthology](https://aclanthology.org/2024.emnlp-main.1236/)

### RECOMP — Improving Retrieval-Augmented LMs with Context Compression and Selective Augmentation

Fangyuan Xu, Weijia Shi, and Eunsol Choi. ICLR, 2024. The paper addresses the cost and distraction of appending long search results to the generator's prompt. Extractive and abstractive compressors select or summarize useful evidence and can return empty context. The authors report inputs compressed to as little as 6% of their original size with small performance loss on the tested tasks. Compression leaves the preservation of qualifiers, units, and table labels in finance as an open evaluation question. Test sentence selection with page citations before using compression on numerical evidence. [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/bda88ed2892f5e61c9a9bf215c566913-Abstract-Conference.html)
