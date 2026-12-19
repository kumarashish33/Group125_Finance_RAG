"""Render session audit records as downloadable CSV and PDF."""

import csv
from datetime import datetime, timezone
from html import escape
from io import BytesIO, StringIO
import json

import pymupdf

from rag_schemas import RAGResponse


def _events(responses):
    for number, response in enumerate(responses, 1):
        data = response.model_dump(mode="json")
        audit = data.pop("audit_log")
        citations = data.pop("citations")
        yield number, "Response", data
        yield number, "Run summary", {
            key: audit[key] for key in ("original_query", "retries_used", "max_retries", "latency_ms", "model_info")
        }
        for kind, records in (
            ("Query", audit["queries"]), ("Chunk grade", audit["chunk_grades"]),
            ("State transition", audit["state_transitions"]), ("Citation", citations),
        ):
            for record in records:
                yield number, kind, record
        verification = audit["verification"].copy()
        claims = verification.pop("claims")
        yield number, "Verification", verification
        for claim in claims:
            yield number, "Claim", claim


def audit_csv(responses: list[RAGResponse]) -> bytes:
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(("question_number", "event", "round", "details"))
    for number, kind, record in _events(responses):
        writer.writerow((number, kind, record.get("round", ""), json.dumps(record, ensure_ascii=False)))
    return stream.getvalue().encode("utf-8-sig")


def audit_pdf(responses: list[RAGResponse]) -> bytes:
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    sections = ["<h1>Group 125 RAG audit report</h1>",
                f"<p>{generated} · {len(responses)} queries</p>"]
    for number, kind, record in _events(responses):
        fields = []
        for key, value in record.items():
            label = escape(key.replace("_", " ").capitalize())
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            fields.append(f"<p><b>{label}</b> {escape(text).replace(chr(10), '<br>')}</p>")
        sections.extend((f"<h2>Question {number} · {kind}</h2>", *fields))
    story = pymupdf.Story("".join(sections), user_css="""
        body { font-family: sans-serif; font-size: 10pt; color: #182838; }
        h1 { font-size: 21pt; color: #17395a; }
        h2 { font-size: 12pt; color: #17395a; margin: 12pt 0 4pt; }
        p { margin: 0 0 4pt; }
    """)
    page = pymupdf.paper_rect("a4")
    frame = page + (42, 42, -42, -42)
    output = BytesIO()
    writer = pymupdf.DocumentWriter(output)
    story.write(writer, lambda *_: (page, frame, None))
    writer.close()
    return output.getvalue()
