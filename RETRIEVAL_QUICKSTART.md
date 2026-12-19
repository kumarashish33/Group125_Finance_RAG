# Run the ingestion and retrieval pipeline

The pipeline extracts text from PDF and TXT files, runs Tesseract OCR on images and scanned PDF pages, and builds a searchable MiniLM and FAISS index. Every result includes its source filename and chunk ID. Hits from PDFs also include a one-based page number.

## 1. Get the project

Ask the repository owner for access to the private GitHub repository. From a terminal, clone it and open the project folder in VS Code. If you already have a checkout of the repository, update that checkout instead.

```sh
git clone https://github.com/kumarashish33/Group125_Finance_RAG.git
cd Group125_Finance_RAG
```

The repository includes a ready-to-query FAISS bundle at `indexes/finance-approved.zip`. It contains searchable text and metadata from the 19 approved sources. The original corpus, local builds, and virtual environments stay outside Git.

## 2. Set up Python and Tesseract

Use 64-bit Python 3.12, the version used for the Windows verification. Run the commands from the project root. A fresh environment needs internet access to install dependencies and download the public MiniLM model on first use.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
```

If the Python launcher is unavailable, check that `python --version` reports Python 3.12 and use `python -m venv .venv` for the first command. Invoking the virtual environment's executable directly works without activating it.

Install Tesseract with English language data for image and scanned-PDF OCR. Set the path to match your installation and verify that `eng` is listed.

```powershell
$tesseract = 'C:\Program Files\Tesseract-OCR\tesseract.exe'
& $tesseract --version
& $tesseract --list-langs
```

### macOS or Linux

Use the Python 3.12 executable available on your machine and install Tesseract with English language data using your system's package manager. Then create the environment and run the same OCR checks.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
tesseract --version
tesseract --list-langs
```

The commands below use PowerShell. On macOS or Linux, replace `& $python` with `python` after activation and pass `--tesseract tesseract` for OCR.

## 3. Query the prebuilt finance index

After installing the Python dependencies, run this from the project root. The first query may download the public MiniLM model.

```powershell
& $python ingestion_retrieval.py query --store indexes/finance-approved.zip --k 5 "How did the drivers of imported inflation shift from the COVID-19 pandemic to the West Asia conflict?"
```

The included index has 4,151 chunks from 11 PDFs, four original charts, and four TXT summaries. Tesseract is needed when running OCR tests or rebuilding from source documents. To integrate the existing bundle into the application, see [Integrate with the application](#7-integrate-with-the-application).

## 4. Run the synthetic smoke test

The first command exercises TXT and native PDFs. The second also tests a PNG and an image-only PDF. Set `$python` and `$tesseract` again if you open a new PowerShell session.

```powershell
& $python retrieval_smoke_test.py
& $python retrieval_smoke_test.py --tesseract $tesseract
```

The OCR-enabled test should report five chunks and an empty `issues` list. The expected document and PDF page should appear at rank 1 on each of the five cases. The script reports Hit@1, Hit@3, and MRR@3 and removes its temporary test files when it finishes.

## 5. Build and query a persistent test index

Create two fictional finance notes and a test manifest under the Git-ignored `vector_store/` directory.

```powershell
$testDir = 'vector_store/team_manual_test'
$store = "$testDir/minilm-faiss.zip"
New-Item -ItemType Directory -Path $testDir -Force | Out-Null

'The central bank reduced its policy repo rate by 25 basis points.' |
    Set-Content "$testDir/policy.txt" -Encoding utf8
'Equity trading volume reached eight million shares.' |
    Set-Content "$testDir/market.txt" -Encoding utf8

@"
path,document_id,use,verification_status
policy.txt,TEST-POLICY,test,synthetic
market.txt,TEST-MARKET,test,synthetic
"@ | Set-Content "$testDir/manifest.csv" -Encoding utf8

& $python ingestion_retrieval.py index --root $testDir --manifest "$testDir/manifest.csv" --mode test --store $store
& $python ingestion_retrieval.py query --store $store --k 1 "By how many basis points did the central bank cut the repo rate?"
```

The index command should report two chunks with no issues. The first result should be `TEST-POLICY` and contain the passage about **25 basis points**. Run only the query command for each new question. Rebuild the index when the source files or indexing configuration change.

## 6. Rebuild the finance index from approved sources

1. Obtain Member 1's handover ZIP privately from the team. Put its `dataset/` directory in the project root.
2. Obtain the current ingestion manifest from the teammate maintaining it or prepare one from the handover inventory. The local manifest is Git-ignored. Use paths relative to `dataset/` and give each original a unique `document_id`.
3. Set `use=approved` and `verification_status=approved` only for sources approved by the team. Leave pending sources as `use=pending`. The pipeline excludes working copies under `pending_review/` and generated `_OCR.txt` copies.
4. If known, include `document_title`, `publisher`, `source_url`, `publication_date`, and `document_type`. For each PDF, use `scanned_pages` to list known scanned pages with one-based page numbers separated by semicolons. Use `none` for PDFs confirmed to need no OCR. A blank value attempts OCR on pages without extractable text.

After approval, build the corpus index and review the reported exclusions and extraction issues before handing it off.

```powershell
& $python ingestion_retrieval.py index --root dataset --manifest dataset/ingestion_manifest.csv --mode approved --tesseract $tesseract --store vector_store/finance-approved.zip
& $python ingestion_retrieval.py query --store vector_store/finance-approved.zip --k 5 "What evidence explains the change in inflation?"
```

Evaluate the approved index with labeled finance questions. Check the source page and exact wording of numeric evidence, and record retrieval ranks and misses. Keep experimental rebuilds in `vector_store/`. Replace the checked-in index only when the team is ready to distribute a new version.

## 7. Integrate with the application

Load the index once when the application starts and reuse the retriever for each question or rewritten query. Run the application with the same Python environment used for the smoke test.

```python
from ingestion_retrieval import Retriever

retriever = Retriever("indexes/finance-approved.zip")
hits = retriever.search("What evidence explains the change in inflation?", k=5)
```

Pass each hit's `text`, `document_id`, `filename`, `page_number`, and `score` into the grading workflow. `score` is cosine similarity. Use the returned passages and their source metadata to support answer verification.

## If a run fails

- **Missing Python package.** Run the `pip install` command and the tests using the same virtual environment executable.
- **Tesseract or English OCR data missing.** Check the executable path and run `tesseract --list-langs`. The smoke test without the OCR flag can still verify TXT and native PDF retrieval.
- **Windows Application Control blocks a native extension.** Use a team-approved Python environment or run in a Linux environment such as a Docker Desktop Linux container. MiniLM and FAISS were verified with both native Windows and Linux Docker. The Windows test also covered OCR.
- **No searchable chunks.** Check the manifest path, source paths, document statuses, and selected mode. A dataset with all items pending produces no approved bundle.
- **Missing MiniLM files on a fresh machine.** Allow the initial model download or arrange an approved model cache. The public model can be downloaded without signing in.

See [the retrieval design notes](RETRIEVAL_DESIGN.md) for the configuration rationale, validation results, and literature review.
