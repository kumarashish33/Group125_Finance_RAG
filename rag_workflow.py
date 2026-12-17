"""Self-Corrective Agentic RAG workflow for Group 125 (Member 3)."""

from __future__ import annotations

import time
from typing import Any, Callable, Optional

from ingestion_retrieval import Retriever
from rag_config import RAGConfig, validate_max_retries
from rag_llm import LLMBackend, build_llm_backend
from rag_schemas import (
    AuditLog,
    ChunkGradeRecord,
    Citation,
    ConfidenceLevel,
    QueryRecord,
    RAGResponse,
    StateTransitionRecord,
    VerificationOutcome,
)


INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Insufficient verified evidence in the approved finance corpus to answer this question reliably. "
    "No unverified figures, reporting periods, or claims were generated."
)


class SelfCorrectiveRAG:
    """Bounded, auditable Self-Corrective Agentic RAG orchestrator."""

    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        retriever: Optional[Any] = None,
        llm: Optional[LLMBackend] = None,
    ) -> None:
        self.config = config or RAGConfig.from_env()
        # Load Retriever once and reuse across original and rewritten queries.
        self.retriever = retriever if retriever is not None else Retriever(self.config.index_path)
        self.llm: LLMBackend = llm if llm is not None else build_llm_backend(self.config)

    def _is_evidence_sufficient(self, relevant_passages: list[dict[str, Any]]) -> bool:
        """Check whether accumulated relevant passages meet sufficiency criteria."""
        return len(relevant_passages) >= self.config.min_relevant_passages

    def _compute_confidence(
        self,
        status: str,
        relevant_passages: list[dict[str, Any]],
        retries_used: int,
        verification: VerificationOutcome,
    ) -> tuple[ConfidenceLevel, str]:
        if status != "answered" or not verification.passed or not relevant_passages:
            return (
                "Low",
                f"Low confidence: {verification.summary} (retries used: {retries_used}, "
                f"relevant passages: {len(relevant_passages)}).",
            )

        top_score = max(float(p.get("score", 0.0)) for p in relevant_passages)
        num_rel = len(relevant_passages)

        if (
            top_score >= self.config.strong_cosine_score
            and (retries_used == 0 or num_rel >= 2)
        ):
            return (
                "High",
                f"High confidence: {num_rel} relevant passage(s) retrieved (top cosine score "
                f"{top_score:.3f}, retries used: {retries_used}/{self.config.max_retries}), "
                f"and all {len(verification.claims)} factual claim(s) passed verification.",
            )

        if top_score >= self.config.min_cosine_score:
            return (
                "Medium",
                f"Medium confidence: {num_rel} relevant passage(s) retrieved (top cosine score "
                f"{top_score:.3f}, retries used: {retries_used}/{self.config.max_retries}), "
                f"and all {len(verification.claims)} factual claim(s) passed verification.",
            )

        return (
            "Low",
            f"Low confidence: top cosine score ({top_score:.3f}) is below floor "
            f"{self.config.min_cosine_score:.2f} despite passing claim checks.",
        )

    def _build_citations(self, relevant_passages: list[dict[str, Any]]) -> list[Citation]:
        citations: list[Citation] = []
        seen_keys: set[tuple[str, Optional[int], str]] = set()
        for p in relevant_passages:
            key = (p.get("document_id", ""), p.get("page_number"), p.get("chunk_id", ""))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            text = (p.get("text") or "").strip()
            excerpt = text[:240] + ("..." if len(text) > 240 else "")
            citations.append(
                Citation(
                    document_id=p.get("document_id", ""),
                    filename=p.get("filename", ""),
                    document_title=p.get("document_title", ""),
                    page_number=p.get("page_number"),
                    chunk_id=p.get("chunk_id", ""),
                    source_url=p.get("source_url", ""),
                    score=round(float(p.get("score", 0.0)), 4),
                    excerpt=excerpt,
                )
            )
        return citations

    def run(
        self,
        question: str,
        top_k: Optional[int] = None,
        max_retries: Optional[int] = None,
        retriever: Optional[Any] = None,
        on_transition: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> RAGResponse:
        """Execute the full Self-Corrective Agentic RAG workflow on a question."""
        original_question = question.strip()
        if not original_question:
            raise ValueError("question must be non-empty")

        k = top_k if top_k is not None else self.config.top_k
        if k < 1:
            raise ValueError("top_k must be >= 1")
        retry_limit = (
            validate_max_retries(max_retries)
            if max_retries is not None
            else self.config.max_retries
        )

        start_ts = time.perf_counter()

        def elapsed_ms() -> float:
            return round((time.perf_counter() - start_ts) * 1000.0, 2)

        queries: list[QueryRecord] = []
        chunk_grades: list[ChunkGradeRecord] = []
        transitions: list[StateTransitionRecord] = []
        relevant_by_id: dict[str, dict[str, Any]] = {}
        active_retriever = retriever if retriever is not None else self.retriever
        current_state = "INIT"

        def transition(to_state: str, round_idx: int, detail: str) -> None:
            nonlocal current_state
            record = StateTransitionRecord(
                    from_state=current_state,
                    to_state=to_state,
                    round=round_idx,
                    timestamp_ms=elapsed_ms(),
                    detail=detail,
                )
            transitions.append(record)
            current_state = to_state
            if on_transition is not None:
                on_transition(record.model_dump())

        current_query = original_question
        rewrite_reason: Optional[str] = None
        retries_used = 0

        for round_idx in range(retry_limit + 1):
            is_rewrite = round_idx > 0
            queries.append(
                QueryRecord(
                    round=round_idx,
                    query=current_query,
                    is_rewrite=is_rewrite,
                    rewrite_reason=rewrite_reason,
                )
            )
            transition(
                "RETRIEVE",
                round_idx,
                f"Retrieving top-{k} passages for {'rewritten' if is_rewrite else 'original'} query.",
            )
            hits = active_retriever.search(current_query, k=k)

            transition(
                "GRADE",
                round_idx,
                f"Grading {len(hits)} retrieved passage(s) against original question.",
            )
            round_relevant = 0
            round_irrelevant_reasons: list[str] = []

            for hit in hits:
                # Always grade against the ORIGINAL question so intent never drifts.
                grade, reason = self.llm.grade_passage(original_question, hit)
                chunk_grades.append(
                    ChunkGradeRecord(
                        round=round_idx,
                        chunk_id=hit["chunk_id"],
                        document_id=hit.get("document_id", ""),
                        filename=hit.get("filename", ""),
                        page_number=hit.get("page_number"),
                        score=round(float(hit.get("score", 0.0)), 4),
                        grade=grade,
                        reason=reason,
                    )
                )
                if grade == "Relevant":
                    round_relevant += 1
                    cid = hit["chunk_id"]
                    if cid not in relevant_by_id or float(hit.get("score", 0.0)) > float(
                        relevant_by_id[cid].get("score", 0.0)
                    ):
                        relevant_by_id[cid] = hit
                else:
                    round_irrelevant_reasons.append(reason)

            relevant_passages = sorted(
                relevant_by_id.values(),
                key=lambda item: float(item.get("score", 0.0)),
                reverse=True,
            )

            if self._is_evidence_sufficient(relevant_passages):
                transition(
                    "SUFFICIENT_EVIDENCE",
                    round_idx,
                    f"Stopping early with {len(relevant_passages)} relevant passage(s).",
                )
                break

            if round_idx < retry_limit:
                retries_used += 1
                feedback = (
                    f"Round {round_idx} found {round_relevant} relevant passage(s). "
                    f"Sample rejection reasons: {'; '.join(round_irrelevant_reasons[:2])}"
                )
                previous_q_texts = [q.query for q in queries]
                current_query, rewrite_reason = self.llm.rewrite_query(
                    original_question=original_question,
                    attempt=retries_used,
                    previous_queries=previous_q_texts,
                    feedback=feedback,
                )
                transition(
                    "REWRITE",
                    round_idx,
                    f"Insufficient evidence; rewriting query for retry {retries_used}/{retry_limit}.",
                )
            else:
                transition(
                    "EXHAUSTED_RETRIES",
                    round_idx,
                    f"Retry limit ({retry_limit}) reached without sufficient relevant evidence.",
                )

        relevant_passages = sorted(
            relevant_by_id.values(),
            key=lambda item: float(item.get("score", 0.0)),
            reverse=True,
        )

        # Fallback if no sufficient relevant evidence was found.
        if not self._is_evidence_sufficient(relevant_passages):
            verification = VerificationOutcome(
                passed=False,
                claims=[],
                unsupported_claims=[],
                summary="Skipped generation because no sufficient relevant passages were found.",
            )
            transition("FALLBACK", retries_used, "Returning insufficient-evidence response.")
            confidence, rationale = self._compute_confidence(
                "insufficient_evidence", relevant_passages, retries_used, verification
            )
            transition("COMPLETED", retries_used, "Workflow finished with insufficient_evidence.")
            return RAGResponse(
                question=original_question,
                status="insufficient_evidence",
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                confidence=confidence,
                confidence_rationale=rationale,
                citations=[],
                audit_log=AuditLog(
                    original_query=original_question,
                    queries=queries,
                    chunk_grades=chunk_grades,
                    retries_used=retries_used,
                    max_retries=retry_limit,
                    state_transitions=transitions,
                    verification=verification,
                    latency_ms=elapsed_ms(),
                    model_info={
                        "retriever": "sentence-transformers/all-MiniLM-L6-v2",
                        "llm_provider": self.llm.provider_name,
                        "llm_model": self.llm.model_name,
                    },
                ),
            )

        # Generate grounded answer and verify every claim.
        transition(
            "GENERATE",
            retries_used,
            f"Generating answer for original question from {len(relevant_passages)} relevant passage(s).",
        )
        draft_answer = self.llm.generate_answer(original_question, relevant_passages)

        transition(
            "VERIFY",
            retries_used,
            "Verifying claims, figures, units, reporting periods, and entities against relevant passages.",
        )
        verification = self.llm.verify_claims(original_question, draft_answer, relevant_passages)

        if not verification.passed:
            # If some claims were supported, keep only supported claims and re-verify;
            # otherwise fall back to insufficient evidence so no hallucinated claim leaks out.
            supported_claims = [c.claim for c in verification.claims if c.status == "supported"]
            if supported_claims:
                repaired_answer = " ".join(supported_claims)
                recheck = self.llm.verify_claims(original_question, repaired_answer, relevant_passages)
                if recheck.passed:
                    # Preserve original verification failure trace in summary while returning verified subset
                    final_verification = VerificationOutcome(
                        passed=True,
                        claims=verification.claims,
                        unsupported_claims=verification.unsupported_claims,
                        summary=(
                            f"{verification.summary} Pruned {len(verification.unsupported_claims)} "
                            f"unsupported claim(s); {len(supported_claims)} verified claim(s) retained."
                        ),
                    )
                    status = "answered"
                    final_answer = repaired_answer
                    citations = self._build_citations(relevant_passages)
                    confidence, rationale = self._compute_confidence(
                        status, relevant_passages, retries_used, final_verification
                    )
                    transition(
                        "COMPLETED",
                        retries_used,
                        "Pruned unsupported claim(s) and returned verified answer.",
                    )
                    return RAGResponse(
                        question=original_question,
                        status=status,
                        answer=final_answer,
                        confidence=confidence,
                        confidence_rationale=rationale,
                        citations=citations,
                        audit_log=AuditLog(
                            original_query=original_question,
                            queries=queries,
                            chunk_grades=chunk_grades,
                            retries_used=retries_used,
                            max_retries=retry_limit,
                            state_transitions=transitions,
                            verification=final_verification,
                            latency_ms=elapsed_ms(),
                            model_info={
                                "retriever": "sentence-transformers/all-MiniLM-L6-v2",
                                "llm_provider": self.llm.provider_name,
                                "llm_model": self.llm.model_name,
                            },
                        ),
                    )

            transition(
                "FALLBACK",
                retries_used,
                f"Verification failed: {verification.summary}",
            )
            confidence, rationale = self._compute_confidence(
                "insufficient_evidence", relevant_passages, retries_used, verification
            )
            transition("COMPLETED", retries_used, "Workflow finished with verification fallback.")
            return RAGResponse(
                question=original_question,
                status="insufficient_evidence",
                answer=(
                    f"{INSUFFICIENT_EVIDENCE_MESSAGE} "
                    f"(Draft verification flagged unsupported claim(s): {verification.summary})"
                ),
                confidence=confidence,
                confidence_rationale=rationale,
                citations=self._build_citations(relevant_passages),
                audit_log=AuditLog(
                    original_query=original_question,
                    queries=queries,
                    chunk_grades=chunk_grades,
                    retries_used=retries_used,
                    max_retries=retry_limit,
                    state_transitions=transitions,
                    verification=verification,
                    latency_ms=elapsed_ms(),
                    model_info={
                        "retriever": "sentence-transformers/all-MiniLM-L6-v2",
                        "llm_provider": self.llm.provider_name,
                        "llm_model": self.llm.model_name,
                    },
                ),
            )

        status = "answered"
        citations = self._build_citations(relevant_passages)
        confidence, rationale = self._compute_confidence(
            status, relevant_passages, retries_used, verification
        )
        transition("COMPLETED", retries_used, "Verified answer produced successfully.")

        return RAGResponse(
            question=original_question,
            status=status,
            answer=draft_answer,
            confidence=confidence,
            confidence_rationale=rationale,
            citations=citations,
            audit_log=AuditLog(
                original_query=original_question,
                queries=queries,
                chunk_grades=chunk_grades,
                retries_used=retries_used,
                max_retries=retry_limit,
                state_transitions=transitions,
                verification=verification,
                latency_ms=elapsed_ms(),
                model_info={
                    "retriever": "sentence-transformers/all-MiniLM-L6-v2",
                    "llm_provider": self.llm.provider_name,
                    "llm_model": self.llm.model_name,
                },
            ),
        )
