"""LLM backends and deterministic local grader/rewriter/generator/verifier."""

from __future__ import annotations

import json
import re
from typing import Any, Literal, Optional, Protocol
import urllib.error
import urllib.request

from rag_config import RAGConfig
from rag_schemas import (
    ClaimVerificationRecord,
    VerificationOutcome,
)


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "shall", "must", "need",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "in", "on", "at", "to", "for", "from", "of", "by", "with", "about",
    "into", "through", "during", "between", "under", "over", "after", "before",
    "and", "or", "but", "if", "then", "than", "so", "as", "that", "this",
    "these", "those", "it", "its", "they", "their", "we", "our", "you", "your",
    "tell", "explain", "describe", "summarize", "give", "list", "please", "me",
}

FINANCE_EXPANSIONS: dict[str, list[str]] = {
    "rbi": ["Reserve Bank of India", "central bank", "monetary policy"],
    "cpi": ["Consumer Price Index", "headline inflation"],
    "gdp": ["Gross Domestic Product", "economic growth"],
    "nbfc": ["Non-Banking Financial Company", "NBFC sector"],
    "sebi": ["Securities and Exchange Board of India", "investor protection"],
    "nse": ["National Stock Exchange", "equity market"],
    "repo": ["policy repo rate", "interest rate"],
    "inflation": ["imported inflation", "CPI inflation", "price pressures"],
    "npl": ["non-performing loans", "non-performing assets", "GNPA"],
    "gnpa": ["gross non-performing assets", "asset quality"],
    "fy26": ["2025-26", "FY 2025-26"],
    "2025-26": ["FY26", "FY 2025-26"],
    "settlement": ["T+1", "T+0", "settlement cycle"],
    "inclusion": ["financial inclusion", "NSFI", "FI-Index"],
}

UNIT_ALIASES: dict[str, set[str]] = {
    "%": {"%", "per cent", "percent", "percentage"},
    "per cent": {"%", "per cent", "percent", "percentage"},
    "percent": {"%", "per cent", "percent", "percentage"},
    "bps": {"bps", "basis points", "basis point"},
    "basis points": {"bps", "basis points", "basis point"},
    "basis point": {"bps", "basis points", "basis point"},
    "crore": {"crore", "crores", "cr"},
    "crores": {"crore", "crores", "cr"},
    "lakh": {"lakh", "lakhs"},
    "lakhs": {"lakh", "lakhs"},
    "billion": {"billion", "bn"},
    "million": {"million", "mn"},
    "trillion": {"trillion", "tn"},
    "inr": {"inr", "rs", "rupees", "₹"},
    "rs": {"inr", "rs", "rupees", "₹"},
    "usd": {"usd", "$", "dollar", "dollars"},
    "percentage points": {"percentage points", "percentage point", "pp", "per cent", "%"},
}

MONTH_NAMES = (
    "january|february|march|april|may|june|july|august|september|october|november|december|"
    "jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"
)


class LLMBackend(Protocol):
    """Interface for grading, query rewriting, answer generation, and claim verification."""

    @property
    def provider_name(self) -> str:
        ...

    @property
    def model_name(self) -> str:
        ...

    def grade_passage(
        self, question: str, passage: dict[str, Any]
    ) -> tuple[Literal["Relevant", "Irrelevant"], str]:
        ...

    def rewrite_query(
        self,
        original_question: str,
        attempt: int,
        previous_queries: list[str],
        feedback: str,
    ) -> tuple[str, str]:
        ...

    def generate_answer(
        self, original_question: str, relevant_passages: list[dict[str, Any]]
    ) -> str:
        ...

    def verify_claims(
        self,
        original_question: str,
        draft_answer: str,
        relevant_passages: list[dict[str, Any]],
    ) -> VerificationOutcome:
        ...


def _tokenize_content(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:[-+][a-z0-9]+)*", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking on decimals, 'p. 5' citations, or abbreviations."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    # Protect 'p. <num>' and 'pp. <num>' inside citations or prose from sentence splitting.
    protected = re.sub(r"\b(pp?)\.\s+(\d)", r"\1<DOT> \2", cleaned)
    parts = re.split(r"(?<!\d)\.(?!\d)\s+(?=[A-Z0-9\[\(])|(?<=[!?])\s+", protected)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def _is_boilerplate_or_toc(text: str) -> bool:
    """Detect Table-of-Contents dot leaders or non-substantive fragments."""
    if len(text.strip()) < 40:
        return True
    if text.count("...") >= 3 or text.count(". .") >= 3:
        return True
    alnum = sum(ch.isalnum() for ch in text)
    if alnum / max(1, len(text)) < 0.45:
        return True
    return False


def _cpi_legend_labels(passage: dict[str, Any]) -> list[str]:
    """Read CPI legend labels despite OCR attaching adjacent marker glyphs."""
    if passage.get("extraction_method") != "ocr":
        return []
    matches = re.findall(r"CPI\s*[-–]\s*(General|Core|Food)\b", passage.get("text", ""), re.IGNORECASE)
    labels = list(dict.fromkeys(f"CPI-{item.title()}" for item in matches))
    return labels if len(labels) >= 2 else []


def _asks_for_chart_labels(question: str, passage: dict[str, Any]) -> bool:
    query = question.casefold()
    filename = str(passage.get("filename", "")).casefold()
    subject = (filename and filename in query) or re.search(
        r"\b(?:cpi|consumer price index|uploaded (?:image|chart)|this (?:image|chart))\b", query
    )
    return bool(subject and re.search(r"\b(?:series|labels|legend)\b", query))


def _extract_periods(text: str) -> list[str]:
    periods: list[str] = []
    # Month + Year (e.g., June 2026, Oct-26)
    for m in re.finditer(rf"\b(?:{MONTH_NAMES})[\s\-]+(?:20\d{{2}}|\d{{2}})\b", text, re.IGNORECASE):
        periods.append(m.group(0))
    # Quarters & Fiscal years (e.g., Q4, Q4 2026, FY26, FY2025-26, 2025-26, 2025–26)
    for m in re.finditer(r"\bQ[1-4](?:\s*(?:FY\s*\d{2,4}|20\d{2}))?\b", text, re.IGNORECASE):
        periods.append(m.group(0))
    for m in re.finditer(r"\b(?:Q[1-4]\s*)?FY\s*\d{2,4}(?:[-–]\d{2,4})?\b", text, re.IGNORECASE):
        periods.append(m.group(0))
    for m in re.finditer(r"\b(?:19|20)\d{2}[-–]\d{2,4}\b", text):
        periods.append(m.group(0))
    # Standalone 4-digit years
    for m in re.finditer(r"\b(?:19|20)\d{2}\b", text):
        val = m.group(0)
        if not any(val in p for p in periods):
            periods.append(val)
    return list(dict.fromkeys(periods))


def _extract_units(text: str) -> list[str]:
    pattern = (
        r"(?<!\w)(?:percentage\s+points?|per\s+cent|percent|basis\s+points?|bps|"
        r"crores?|lakhs?|billions?|millions?|trillions?|inr|rs\.?|rupees|usd|shares)(?!\w)|%"
    )
    units = [m.group(0).strip().rstrip(".").lower() for m in re.finditer(pattern, text, re.IGNORECASE)]
    return list(dict.fromkeys(units))


def _extract_figures(text: str, periods: list[str]) -> list[str]:
    # Strip citation brackets like [File.pdf, p. 5] before extracting figures
    no_cites = re.sub(r"\[[^\]]+\]", " ", text)
    # Strip period strings so years like 2026 in "June 2026" aren't treated as raw figures
    for p in periods:
        no_cites = no_cites.replace(p, " ")
    # Also strip T+1 / T+0 settlement notation
    no_cites = re.sub(r"\bT\+\d+\b", " ", no_cites)
    nums = re.findall(r"(?<![A-Za-z0-9.])\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9.])", no_cites)
    cleaned: list[str] = []
    for n in nums:
        norm = n.replace(",", "")
        # Skip standalone 4-digit years if any slipped through
        if re.fullmatch(r"(?:19|20)\d{2}", norm):
            continue
        cleaned.append(norm)
    return list(dict.fromkeys(cleaned))


def _extract_entities(text: str) -> list[str]:
    no_cites = re.sub(r"\[[^\]]+\]", " ", text)
    acronyms = re.findall(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)?\b", no_cites)
    ignore = {"THE", "AND", "FOR", "WITH", "FROM", "THAT", "THIS", "WHAT", "WHEN", "HOW", "FY"}
    entities = [a for a in acronyms if a not in ignore]
    return list(dict.fromkeys(entities))


def _unit_present(unit: str, passage_text_lower: str) -> bool:
    aliases = UNIT_ALIASES.get(unit.lower(), {unit.lower()})
    for alias in aliases:
        if alias == "%":
            if "%" in passage_text_lower:
                return True
        elif re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", passage_text_lower):
            return True
    return False


def _figure_present(fig: str, passage_text: str) -> bool:
    # Match either exact or comma-formatted (e.g., 1000 or 1,000)
    normalized_passage = passage_text.replace(",", "")
    return bool(re.search(rf"(?<!\d){re.escape(fig)}(?!\d)", normalized_passage))


def verify_claims_against_passages(
    draft_answer: str,
    relevant_passages: list[dict[str, Any]],
) -> VerificationOutcome:
    """Deterministic claim-level verifier checking figures, units, periods, and entities."""
    claims_text = _split_sentences(draft_answer)
    if not claims_text:
        return VerificationOutcome(
            passed=False,
            claims=[],
            unsupported_claims=["Empty answer"],
            summary="No verifiable claims were produced.",
        )

    claim_records: list[ClaimVerificationRecord] = []
    unsupported_claims: list[str] = []

    for claim in claims_text:
        periods = _extract_periods(claim)
        units = _extract_units(claim)
        figures = _extract_figures(claim, periods)
        entities = _extract_entities(claim)
        claim_tokens = set(_tokenize_content(re.sub(r"\[[^\]]+\]", " ", claim)))

        best_match: Optional[dict[str, Any]] = None
        best_missing_count = 999
        best_missing_reasons: list[str] = []
        supporting_ids: list[str] = []

        for p in relevant_passages:
            p_text = p.get("text", "")
            p_title = p.get("document_title", "") or p.get("filename", "")
            p_combined = f"{p_title} {p_text}"
            p_lower = p_combined.lower()
            p_tokens = set(_tokenize_content(p_combined + " " + " ".join(_cpi_legend_labels(p))))

            missing: list[str] = []
            missing_figs = [f for f in figures if not _figure_present(f, p_text)]
            if missing_figs:
                missing.append(f"figure(s) {missing_figs}")

            missing_units = [u for u in units if not _unit_present(u, p_lower)]
            if missing_units:
                missing.append(f"unit(s) {missing_units}")

            missing_periods = [per for per in periods if per.lower() not in p_lower]
            if missing_periods:
                missing.append(f"period(s) {missing_periods}")

            missing_entities = [ent for ent in entities if ent.lower() not in p_lower]
            if missing_entities:
                missing.append(f"entity(ies) {missing_entities}")

            overlap = len(claim_tokens & p_tokens) / max(1, len(claim_tokens))
            if overlap < 0.25 and not figures:
                missing.append(f"low lexical overlap ({overlap:.2f})")

            if not missing:
                supporting_ids.append(p["chunk_id"])
            if len(missing) < best_missing_count:
                best_missing_count = len(missing)
                best_missing_reasons = missing
                best_match = p

        if supporting_ids:
            claim_records.append(
                ClaimVerificationRecord(
                    claim=claim,
                    status="supported",
                    reason="All figures, units, reporting periods, and entities verified in cited passage(s).",
                    supporting_chunk_ids=supporting_ids,
                    checked_figures=figures,
                    checked_units=units,
                    checked_periods=periods,
                    checked_entities=entities,
                )
            )
        else:
            # Check if only across-passage entity/period split vs hard figure/unit failure
            reason = (
                f"Unsupported {', '.join(best_missing_reasons)} not found in any single relevant passage."
                if best_match is not None
                else "No relevant passages available for verification."
            )
            unsupported_claims.append(claim)
            claim_records.append(
                ClaimVerificationRecord(
                    claim=claim,
                    status="unsupported",
                    reason=reason,
                    supporting_chunk_ids=[],
                    checked_figures=figures,
                    checked_units=units,
                    checked_periods=periods,
                    checked_entities=entities,
                )
            )

    passed = len(unsupported_claims) == 0 and len(claim_records) > 0
    summary = (
        f"Verified {len(claim_records) - len(unsupported_claims)}/{len(claim_records)} claims."
        if passed
        else f"Verification flagged {len(unsupported_claims)}/{len(claim_records)} unsupported claim(s)."
    )
    return VerificationOutcome(
        passed=passed,
        claims=claim_records,
        unsupported_claims=unsupported_claims,
        summary=summary,
    )


class LocalHeuristicBackend:
    """Deterministic, zero-API-key backend for grading, rewriting, generation, and verification."""

    def __init__(self, config: RAGConfig) -> None:
        self.config = config

    @property
    def provider_name(self) -> str:
        return "local"

    @property
    def model_name(self) -> str:
        return self.config.llm_model or "local-heuristic-v1"

    def grade_passage(
        self, question: str, passage: dict[str, Any]
    ) -> tuple[Literal["Relevant", "Irrelevant"], str]:
        text = (passage.get("text") or "").strip()
        title = (passage.get("document_title") or passage.get("filename") or "").strip()
        score = float(passage.get("score", 0.0))

        if _asks_for_chart_labels(question, passage) and _cpi_legend_labels(passage):
            return "Relevant", "OCR contains explicit CPI series labels from the chart legend."

        if _is_boilerplate_or_toc(text):
            return "Irrelevant", "Passage appears to be a table of contents or non-substantive fragment."

        q_tokens = _tokenize_content(question)
        if not q_tokens:
            return "Irrelevant", "Question contains no searchable content terms."

        # Expand query tokens with known finance aliases for matching
        p_text_lower = text.lower()
        p_combined_lower = f"{title} {text}".lower()
        p_tokens = set(_tokenize_content(p_combined_lower))

        matched_terms: list[str] = []
        for qt in q_tokens:
            if qt in p_tokens or qt in p_text_lower:
                matched_terms.append(qt)
                continue
            aliases = FINANCE_EXPANSIONS.get(qt, [])
            if any(alias.lower() in p_combined_lower for alias in aliases):
                matched_terms.append(qt)

        coverage = len(matched_terms) / len(q_tokens)

        # Check entities & periods explicitly mentioned in the question
        q_entities = _extract_entities(question)
        q_periods = _extract_periods(question)
        has_numeric_in_passage = bool(re.search(r"\d", text))

        # Quantitative questions benefit from numeric/fact-bearing passages
        asks_quantitative = bool(
            re.search(
                r"\b(how much|how many|what was|rate|percent|per cent|percentage|basis points|"
                r"crore|lakh|billion|million|gdp|inflation|profit|volume|index|growth)\b",
                question.lower(),
            )
        )

        if score < self.config.min_cosine_score and coverage < 0.5:
            return (
                "Irrelevant",
                f"Cosine similarity {score:.3f} below floor {self.config.min_cosine_score:.2f} "
                f"with insufficient term coverage ({len(matched_terms)}/{len(q_tokens)}).",
            )

        min_matches = 1 if len(q_tokens) <= 2 else 2
        if len(matched_terms) < min_matches or coverage < 0.35:
            return (
                "Irrelevant",
                f"Insufficient evidence: only {len(matched_terms)}/{len(q_tokens)} question terms "
                f"matched (coverage {coverage:.2f}, cosine {score:.3f}).",
            )

        # Guard against matching only a generic year (e.g. '2026') when the main subject is absent
        non_period_q = [t for t in q_tokens if not any(t in p.lower() for p in q_periods)]
        non_period_matches = [t for t in matched_terms if t in non_period_q]
        if non_period_q and not non_period_matches:
            return (
                "Irrelevant",
                "Passage only matched reporting period/year without matching the core subject.",
            )

        # If question names specific entities not aliased in FINANCE_EXPANSIONS, ensure at least one appears
        if q_entities:
            entity_hit = any(
                ent.lower() in p_combined_lower
                or any(a.lower() in p_combined_lower for a in FINANCE_EXPANSIONS.get(ent.lower(), []))
                for ent in q_entities
            )
            if not entity_hit and coverage < 0.5:
                return (
                    "Irrelevant",
                    f"Named entity {q_entities} not found in passage (cosine {score:.3f}).",
                )

        if asks_quantitative and not has_numeric_in_passage and coverage < 0.5:
            return (
                "Irrelevant",
                f"Quantitative question requires numeric evidence, none found (cosine {score:.3f}).",
            )

        return (
            "Relevant",
            f"Contains answer-bearing evidence: matched {len(matched_terms)}/{len(q_tokens)} key terms "
            f"{matched_terms[:5]} (cosine ranking {score:.3f}).",
        )

    def rewrite_query(
        self,
        original_question: str,
        attempt: int,
        previous_queries: list[str],
        feedback: str,
    ) -> tuple[str, str]:
        q_tokens = _tokenize_content(original_question)
        expanded_terms: list[str] = []
        used = set()

        for tok in q_tokens:
            if tok not in used:
                expanded_terms.append(tok)
                used.add(tok)
            if tok in FINANCE_EXPANSIONS:
                for alias in FINANCE_EXPANSIONS[tok]:
                    if alias.lower() not in used:
                        expanded_terms.append(alias)
                        used.add(alias.lower())

        if attempt == 1:
            candidate = " ".join(expanded_terms)
            reason = "Expanded financial acronyms/synonyms and removed conversational filler."
        else:
            # Attempt 2+: focus on core entities + periods + financial metrics
            entities = _extract_entities(original_question)
            periods = _extract_periods(original_question)
            core = entities + periods + [t for t in expanded_terms if t.lower() not in {e.lower() for e in entities}]
            candidate = " ".join(core[:12]) if core else original_question
            if candidate in previous_queries:
                candidate = f"{candidate} India financial report data"
            reason = "Focused query on core financial entities, periods, and metric keywords."

        if candidate.strip() in {q.strip() for q in previous_queries}:
            candidate = f"{original_question.strip()} financial evidence figures"
            reason = "Added domain-specific evidence terms to avoid duplicate query."

        return candidate.strip(), reason

    def generate_answer(
        self, original_question: str, relevant_passages: list[dict[str, Any]]
    ) -> str:
        for passage in relevant_passages:
            if not _asks_for_chart_labels(original_question, passage):
                continue
            labels = _cpi_legend_labels(passage)
            if labels:
                filename = passage["filename"]
                return f"The chart legend shows {', '.join(labels[:-1])} and {labels[-1]} [{filename}]."

        q_tokens = set(_tokenize_content(original_question))
        asks_for_number = bool(re.search(r'\b(how (much|many)|what (was|is) the (rate|amount|percentage))\b', original_question, re.IGNORECASE))
        scored_sentences: list[tuple[float, str, str, set[str]]] = []
        seen_sentences: set[str] = set()

        for p in relevant_passages:
            filename = p.get("filename", p.get("document_id", "unknown"))
            page = p.get("page_number")
            cite = f"[{filename}, p. {page}]" if page is not None else f"[{filename}]"
            p_score = float(p.get("score", 0.0))

            text = re.sub(r"\s+", " ", p.get("text", "")).strip()
            for sent in re.split(r"(?<=[.!?])\s+(?=(?:\d+\.?\s+)?[A-Z])", text):
                sent = re.sub(r"^\d+\.?\s+", "", sent)
                sent = re.sub(r"^(?:[A-Z]{3,}\s+){2,}(?=[A-Z])", "", sent)
                sent = re.sub(r"^Imported Inflation(?=\s+The\b)\s+", "", sent)
                words = sent.split()
                if not 7 <= len(words) <= 65 or _is_boilerplate_or_toc(sent):
                    continue
                if not sent[0].isupper() or sent[-1] not in ".!?":
                    continue
                if sent.startswith(("ARTICLE ", "Chart ", "Table ", "Sources:", "Notes:", "DOCUMENT TITLE:", "SOURCE URL:")) or re.search(
                    r"\bthis (?:article|paper|study) (?:aims|examines)\b", sent, re.IGNORECASE
                ):
                    continue
                norm_sent = sent.casefold()
                if norm_sent in seen_sentences:
                    continue
                seen_sentences.add(norm_sent)
                s_tokens = set(_tokenize_content(sent))
                overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
                num_bonus = 0.25 if asks_for_number and re.search(r"\d", sent) else 0.0
                length_bonus = 0.15 if len(sent.split()) >= 12 else 0.0
                rank = overlap * 2.0 + p_score + num_bonus + length_bonus
                scored_sentences.append((rank, sent, cite, q_tokens & s_tokens))

        # Favor evidence that covers a different part of the question.
        remaining = q_tokens.copy()
        parts = []
        for _ in range(min(3, len(scored_sentences))):
            best = max(range(len(scored_sentences)), key=lambda i: (
                scored_sentences[i][0]
                + 2 * len(scored_sentences[i][3] & remaining) / max(1, len(q_tokens))
            ))
            _, sent, cite, matched = scored_sentences.pop(best)
            remaining.difference_update(matched)
            parts.append(f"{sent.rstrip('.')} {cite}.")
        return " ".join(parts)

    def verify_claims(
        self,
        original_question: str,
        draft_answer: str,
        relevant_passages: list[dict[str, Any]],
    ) -> VerificationOutcome:
        return verify_claims_against_passages(draft_answer, relevant_passages)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from an LLM response, tolerating markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    return json.loads(cleaned)


class BaseHTTPChatLLMBackend:
    """Shared prompt logic for OpenAI-compatible and Gemini HTTP backends."""

    def __init__(self, config: RAGConfig) -> None:
        self.config = config
        self._fallback = LocalHeuristicBackend(config)

    @property
    def provider_name(self) -> str:
        return self.config.llm_provider

    @property
    def model_name(self) -> str:
        return self.config.llm_model

    def _chat(self, system_prompt: str, user_prompt: str) -> str:
        raise NotImplementedError

    def grade_passage(
        self, question: str, passage: dict[str, Any]
    ) -> tuple[Literal["Relevant", "Irrelevant"], str]:
        system_prompt = (
            "You are a strict financial evidence grader. Determine whether the passage contains "
            "direct evidence that can help answer the user's question. Treat cosine similarity only "
            "as a ranking signal, not proof. Respond strictly in JSON: "
            '{"grade": "Relevant" | "Irrelevant", "reason": "<one concise sentence>"}.'
        )
        user_prompt = (
            f"Question: {question}\n"
            f"Document: {passage.get('filename', '')} (page {passage.get('page_number')})\n"
            f"Cosine similarity: {passage.get('score', 0.0):.3f}\n"
            f"Passage:\n{passage.get('text', '')}"
        )
        try:
            data = _extract_json_object(self._chat(system_prompt, user_prompt))
            grade = "Relevant" if str(data.get("grade", "")).strip().lower() == "relevant" else "Irrelevant"
            reason = str(data.get("reason", "Graded by LLM.")).strip()
            return grade, reason
        except Exception:
            return self._fallback.grade_passage(question, passage)

    def rewrite_query(
        self,
        original_question: str,
        attempt: int,
        previous_queries: list[str],
        feedback: str,
    ) -> tuple[str, str]:
        system_prompt = (
            "You are a financial search query rewriter. Rewrite the query to improve dense vector "
            "retrieval over Indian and global finance reports (RBI, SEBI, NSE, economic reviews). "
            "Keep the original intent intact and do not repeat previous queries. Respond strictly in JSON: "
            '{"rewritten_query": "<query>", "reason": "<why this rewrite helps>"}.'
        )
        user_prompt = (
            f"Original question: {original_question}\n"
            f"Retry attempt: {attempt}\n"
            f"Previous queries: {json.dumps(previous_queries)}\n"
            f"Why previous retrieval was insufficient: {feedback}"
        )
        try:
            data = _extract_json_object(self._chat(system_prompt, user_prompt))
            rewritten = str(data.get("rewritten_query", "")).strip()
            reason = str(data.get("reason", "Rewritten by LLM.")).strip()
            if not rewritten or rewritten in previous_queries:
                return self._fallback.rewrite_query(original_question, attempt, previous_queries, feedback)
            return rewritten, reason
        except Exception:
            return self._fallback.rewrite_query(original_question, attempt, previous_queries, feedback)

    def generate_answer(
        self, original_question: str, relevant_passages: list[dict[str, Any]]
    ) -> str:
        context_blocks = []
        for p in relevant_passages:
            cite = f"{p.get('filename', '')}, p. {p.get('page_number')}" if p.get("page_number") else p.get("filename", "")
            context_blocks.append(f"[{p.get('chunk_id')}] ({cite}): {p.get('text', '')}")
        system_prompt = (
            "You are a grounded financial research assistant. Answer the original question using ONLY "
            "the provided passages. Preserve exact figures, units, reporting periods, and entities. "
            "Cite every factual sentence inline as [filename, p. page] (or [filename] if no page). "
            "Do not invent or extrapolate any numbers."
        )
        user_prompt = f"Question: {original_question}\n\nPassages:\n" + "\n".join(context_blocks)
        try:
            answer = self._chat(system_prompt, user_prompt).strip()
            return answer or self._fallback.generate_answer(original_question, relevant_passages)
        except Exception:
            return self._fallback.generate_answer(original_question, relevant_passages)

    def verify_claims(
        self,
        original_question: str,
        draft_answer: str,
        relevant_passages: list[dict[str, Any]],
    ) -> VerificationOutcome:
        # Always run deterministic numerical/unit/period/entity verification as a hard guardrail.
        return verify_claims_against_passages(draft_answer, relevant_passages)


class OpenAICompatibleBackend(BaseHTTPChatLLMBackend):
    """Calls OpenAI or any OpenAI-compatible /v1/chat/completions endpoint (e.g., Ollama, vLLM)."""

    def _chat(self, system_prompt: str, user_prompt: str) -> str:
        base = (self.config.api_base or "https://api.openai.com/v1").rstrip("/")
        url = f"{base}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        payload = {
            "model": self.config.llm_model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
        )
        with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"]


class GeminiBackend(BaseHTTPChatLLMBackend):
    """Calls Google Gemini generateContent REST API using GEMINI_API_KEY."""

    def _chat(self, system_prompt: str, user_prompt: str) -> str:
        if not self.config.api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiBackend")
        model = self.config.llm_model or "gemini-2.5-flash"
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}"
            f":generateContent?key={self.config.api_key}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.0},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body["candidates"][0]["content"]["parts"][0]["text"]


def build_llm_backend(config: RAGConfig) -> LLMBackend:
    """Instantiate the configured LLM backend (with safe local fallback)."""
    provider = config.llm_provider.lower()
    if provider in ("openai", "openai_compatible"):
        if config.api_key or config.api_base:
            return OpenAICompatibleBackend(config)
    elif provider == "gemini":
        if config.api_key:
            return GeminiBackend(config)
    return LocalHeuristicBackend(config)
