"""Manifest-driven ingestion and cosine retrieval for Group 125."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unicodedata
from zipfile import ZipFile

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_TOKENS = 220
OVERLAP = 35
FORMATS = {".pdf", ".txt", ".png", ".jpg", ".jpeg"}


def load_encoder(name):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device="cpu")


def resolve_tesseract(command):
    """Resolve the default executable without changing the process environment."""
    if command != "tesseract":
        return command
    configured = os.environ.get("TESSERACT_CMD")
    if configured:
        return configured
    installed = shutil.which(command)
    if installed:
        return installed
    if os.name == "nt":
        for variable in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)", "LOCALAPPDATA"):
            root = os.environ.get(variable)
            if root:
                directory = Path(root)
                if variable == "LOCALAPPDATA":
                    directory /= "Programs"
                candidate = directory / "Tesseract-OCR" / "tesseract.exe"
                if candidate.is_file():
                    return str(candidate)
    raise FileNotFoundError("Tesseract OCR was not found. Install it or set TESSERACT_CMD to its executable path.")


def ocr(command, language, *, path=None, png=None):
    source = str(path) if path is not None else "stdin"
    result = subprocess.run(
        [resolve_tesseract(command), source, "stdout", "-l", language],
        input=png, capture_output=True, timeout=90,
    )
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace").strip())
    return result.stdout.decode("utf-8")


def extract(path, scanned_pages, command, language, issues):
    suffix = path.suffix.lower()
    if suffix == ".txt":
        yield None, "text", path.read_text(encoding="utf-8-sig")
        return
    if suffix != ".pdf":
        yield None, "ocr", ocr(command, language, path=path)
        return

    import pymupdf

    with pymupdf.open(path) as pdf:
        if not pdf.is_pdf:
            raise ValueError("expected a PDF")
        for page in pdf:
            number = page.number + 1
            try:
                # Preserve the PDF content stream's reading order across columns.
                # RBI Bulletin articles repeat a running title and footer in the margins.
                bounds = page.rect
                top = page.get_text(clip=bounds + (0, 0, 0, -bounds.height * 0.09))
                bottom = page.get_text(clip=bounds + (0, bounds.height * 0.92, 0, 0))
                if re.search(r"(?m)^ARTICLE\s*$", top) and "RBI Bulletin" in bottom:
                    bounds += (0, bounds.height * 0.09, 0, -bounds.height * 0.08)
                value = page.get_text(clip=bounds, sort=False)
                method = "pdf_text"
                requires_ocr = (
                    not value.strip() if scanned_pages is None else number in scanned_pages
                )
                if requires_ocr:
                    png = page.get_pixmap(dpi=300, alpha=False).tobytes("png")
                    value = ocr(command, language, png=png)
                    method = "ocr"
                yield number, method, value
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
                issues.append({"path": path.name, "page_number": number, "issue": str(error)})


def clean(text):
    text = unicodedata.normalize("NFC", text).replace("\u00ad", "")
    return re.sub(r"\s+", " ", text).strip()


def chunks(text, tokenizer):
    text = clean(text)
    if not text:
        return
    offsets = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True,
        verbose=False, truncation=False,
    )["offset_mapping"]
    for start in range(0, len(offsets), CHUNK_TOKENS - OVERLAP):
        stop = min(start + CHUNK_TOKENS, len(offsets))
        yield text[offsets[start][0]:offsets[stop - 1][1]]
        if stop == len(offsets):
            break


def ingest(root, manifest, mode, tokenizer, command="tesseract", language="eng"):
    root = Path(root).resolve()
    records, issues, seen_paths, seen_ids = [], [], set(), set()
    with Path(manifest).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"path", "document_id", "use", "verification_status"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("manifest requires path, document_id, use, verification_status")
        for row in reader:
            relative = row["path"].strip()
            usage = row["use"].strip().lower()
            if usage != mode:
                if mode == "approved" and usage == "pending":
                    issues.append({"path": relative, "issue": "approval pending"})
                continue
            status = row["verification_status"].strip()
            document_id = row["document_id"].strip()
            path = (root / relative).resolve()
            if not path.is_relative_to(root) or Path(relative).is_absolute():
                raise ValueError(f"path must stay inside the corpus root: {relative}")
            parts = {part.lower() for part in path.relative_to(root).parts}
            if parts & {"pending_review", "verification", "metadata"}:
                issues.append({"path": relative, "issue": "excluded working or metadata file"})
                continue
            if path.name.lower().endswith("_ocr.txt") or path.suffix.lower() not in FORMATS:
                issues.append({"path": relative, "issue": "excluded format or generated OCR copy"})
                continue
            if not document_id or not status or path in seen_paths or document_id in seen_ids:
                raise ValueError(f"missing ID/status or duplicate document: {relative}")
            seen_paths.add(path)
            seen_ids.add(document_id)
            if mode == "approved" and status.casefold() != "approved":
                issues.append({"path": relative, "issue": f"approval pending ({status})"})
                continue
            metadata = {
                key: (row.get(key) or "").strip()
                for key in ("document_title", "publisher", "source_url", "publication_date", "document_type")
            }
            metadata.update(
                document_id=document_id, filename=path.name, path=relative,
                verification_status=status, corpus_mode=mode,
            )
            try:
                declared = (row.get("scanned_pages") or "").strip()
                scanned = None
                if declared.lower() == "none":
                    scanned = set()
                elif declared:
                    scanned = {int(item) for item in declared.split(";")}
                    if min(scanned) < 1:
                        raise ValueError("scanned_pages uses one-based page numbers")
                before = len(records)
                for page, method, text in extract(path, scanned, command, language, issues):
                    for number, chunk in enumerate(chunks(text, tokenizer), 1):
                        records.append(dict(
                            metadata, page_number=page, extraction_method=method,
                            chunk_id=f"{document_id}:{page or 0}:{number}", text=chunk,
                        ))
                if len(records) == before:
                    issues.append({"path": relative, "issue": "no searchable text"})
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
                issues.append({"path": relative, "issue": str(error)})
    return records, issues


def build(args):
    import faiss

    model = load_encoder(MODEL)
    records, issues = ingest(
        args.root, args.manifest, args.mode, model.tokenizer, args.tesseract, args.language,
    )
    report = {
        "mode": args.mode, "backend": "faiss", "embedding": "minilm",
        "chunks": len(records), "issues": issues,
    }
    print(json.dumps(report))
    if not records:
        raise ValueError("no searchable chunks")
    vectors = model.encode([record["text"] for record in records], normalize_embeddings=True)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    args.store.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.store.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with ZipFile(temporary, "w") as bundle:
            bundle.writestr("index.faiss", faiss.serialize_index(index).tobytes())
            bundle.writestr("metadata.json", json.dumps(
                {"model": MODEL, "backend": "faiss", "records": records, "report": report},
                ensure_ascii=False,
            ).encode("utf-8"))
        os.replace(temporary, args.store)
    finally:
        temporary.unlink(missing_ok=True)


class Retriever:
    """Open a locally generated bundle once and reuse it for multiple queries."""

    def __init__(self, store):
        import faiss
        import numpy as np

        with ZipFile(store) as bundle:
            metadata = json.loads(bundle.read("metadata.json"))
            if metadata.get("backend", "faiss") != "faiss" or "index.faiss" not in bundle.namelist():
                raise ValueError("rebuild this bundle with the MiniLM and FAISS index command")
            self.index = faiss.deserialize_index(
                np.frombuffer(bundle.read("index.faiss"), dtype=np.uint8).copy()
            )
        self.records = metadata["records"]
        if self.index.ntotal != len(self.records):
            raise ValueError("index and metadata counts differ")
        self.model = load_encoder(metadata["model"])

    def search(self, question, k=5):
        if k < 1 or not question.strip():
            raise ValueError("provide a nonempty query and a positive k")
        vector = self.model.encode([question], normalize_embeddings=True)
        scores, positions = self.index.search(vector, min(k, len(self.records)))
        return [
            dict(self.records[position], score=float(score))
            for position, score in zip(positions[0], scores[0]) if position >= 0
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index")
    for name in ("root", "manifest", "store"):
        index.add_argument(f"--{name}", type=Path, required=True)
    index.add_argument("--mode", choices=("test", "approved"), default="test")
    index.add_argument("--tesseract", default="tesseract")
    index.add_argument("--language", default="eng")
    query = commands.add_parser("query")
    query.add_argument("--store", type=Path, required=True)
    query.add_argument("--k", type=int, default=5)
    query.add_argument("question")
    args = parser.parse_args()
    try:
        if args.command == "index":
            build(args)
        else:
            print(json.dumps(Retriever(args.store).search(args.question, args.k), ensure_ascii=True, indent=2))
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
