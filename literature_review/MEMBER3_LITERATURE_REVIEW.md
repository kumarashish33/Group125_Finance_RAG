# Member 3 Literature Review & Task B Proposal

**Project:** Self-Corrective Agentic RAG — Group 125 (Finance & Investment Research)  
**Author:** Member 3  
**Focus:** Self-RAG, Self-Reflection, and Lightweight Local Graders (Task B)

---

## 1. Literature Review: Self-RAG & Self-Reflection

### Paper 1: Self-RAG — Learning to Retrieve, Generate, and Critique through Self-Reflection
- **Citation:** Asai, A., Wu, Z., Wang, Y., Sil, A., & Hajishirzi, H. (2024). *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*. International Conference on Learning Representations (ICLR 2024). [ICLR Proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/25f7be9694d7b32d5cc670927b8091e1-Abstract-Conference.html) | [arXiv:2310.11511](https://arxiv.org/abs/2310.11511)
- **Problem:** Standard RAG pipelines retrieve a fixed number of passages unconditionally, which often injects irrelevant or distracting context and causes generators to hallucinate or omit verifiable citations.
- **Method:** Self-RAG trains a single generator LM (7B/13B Llama-2) end-to-end with interleaved *reflection tokens*—both **retrieval tokens** (`Retrieve`) and **critique tokens** (`ISREL` for passage relevance, `ISSUP` for claim support/entailment, and `ISUSE` for overall utility). Critique labels are distilled offline from GPT-4 into a critic model to annotate training data. At inference time, a segment-level beam search weights candidate continuations using reflection token probabilities.
- **Findings:** Evaluated across six knowledge-intensive tasks (including PopQA, TriviaQA, PubHealth, ARC-Challenge, Biography FactScore, and ASQA), Self-RAG significantly outperformed larger instruction-tuned baselines and standard retrieval-augmented ChatGPT/Llama2-chat on factuality and citation precision (e.g., achieving 54.9% on PopQA, 66.4% on TriviaQA, and ~80% FactScore on biographies).
- **Limitations:** Requires bespoke fine-tuning of the 7B/13B generator vocabulary and GPT-4 distillation data; relies on text-only passage inputs (challenging for complex financial tables/charts); and reflection token calibration does not natively enforce strict numerical/unit/period equality in domain-specific financial reports.
- **Relevance to Group 125 Workflow:** Directly motivates decoupling retrieval from unconditional generation via explicit `ISREL` (our `GRADE` step) and `ISSUP` (our `VERIFY` step) gates. Rather than fine-tuning a 13B model, our workflow externalizes those reflection signals into auditable, modular stages (`Relevant`/`Irrelevant` grading + claim-level verification of figures, units, periods, and entities).

### Paper 2: Reflexion — Language Agents with Verbal Reinforcement Learning
- **Citation:** Shinn, N., Cassano, F., Gopinath, A., Narasimhan, K., & Yao, S. (2023). *Reflexion: Language Agents with Verbal Reinforcement Learning*. Advances in Neural Information Processing Systems 36 (NeurIPS 2023). [NeurIPS Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html) | [arXiv:2303.11366](https://arxiv.org/abs/2303.11366)
- **Problem:** Updating LLM agent weights via reinforcement learning is expensive and slow, while standard trial-and-error prompting repeats the same retrieval or reasoning mistakes across attempts.
- **Method:** Reflexion introduces a three-module verbal reinforcement loop—an **Actor** (generates actions/answers), an **Evaluator** (scores trajectory success or failure), and a **Self-Reflection** module (converts sparse failure signals into concrete textual feedback stored in an episodic memory buffer). Subsequent attempts condition on this verbal memory to avoid repeating earlier errors without modifying model weights.
- **Findings:** Reflexion improved over strong baselines by +22% absolute on ALFWorld sequential decision-making, +20% on HotpotQA multi-hop question answering, and +11% on HumanEval Python coding (reaching 91% pass@1 vs. GPT-4's 80%).
- **Limitations:** Performance depends heavily on the quality of the Evaluator signal—without an external ground-truth signal (e.g., unit tests or passage verification), LLM self-reflection can plateau or hallucinate justifications; iterative retries also increase latency and token cost.
- **Relevance to Group 125 Workflow:** Directly informs our bounded `REWRITE -> RETRIEVE -> GRADE` retry loop (`max_retries` = 1–3, default 2). When initial retrieval fails grading, our workflow feeds specific rejection reasons and previously tried queries into query rewriting (verbal feedback), while our deterministic claim verifier serves as the external Evaluator so self-correction cannot silently accept unsupported figures.

---

## 2. Task B Proposal: Lightweight Local Graders

### Motivation
Using a remote frontier LLM to grade every retrieved chunk (`k=5` across up to 3 rounds = up to 15 grader calls per query) adds significant API cost and network latency (often 1–3 seconds per query). For Group 125's finance corpus, we propose evaluating **lightweight local graders** that run on CPU/local GPU alongside our `all-MiniLM-L6-v2` FAISS retriever.

### Candidate Local Grader Architectures
1. **Tier 1 — Hybrid Heuristic + Lexical/Entity Gate (Current Baseline):** Combines cosine similarity ranking floor with content-term coverage, finance acronym expansion, period/entity alignment, and TOC/boilerplate filtering (`< 2 ms` per query).
2. **Tier 2 — Cross-Encoder Relevance Reranker/Grader:** A compact cross-encoder such as `cross-encoder/ms-marco-MiniLM-L-6-v2` (~22M params) or `BAAI/bge-reranker-base` (~278M params) jointly encoding `(question, passage)` to output a calibrated relevance probability, paired with a deterministic period/entity check.
3. **Tier 3 — Distilled Local SLM Grader (1B–3B):** A quantized local instruction model (e.g., `Qwen2.5-1.5B-Instruct` or `Llama-3.2-1B-Instruct` via Ollama/llama.cpp) prompted for binary `Relevant`/`Irrelevant` + rationale, optionally fine-tuned on 200–500 finance `(question, chunk, label)` pairs.

### Evaluation Plan: Accuracy & Latency
- **Benchmark Dataset:** Construct a labeled evaluation set of ~100 `(question, chunk)` pairs drawn from `indexes/finance-approved.zip` covering: (a) direct factual lookups, (b) numerical/unit/period-sensitive questions (e.g., June 2026 vs. October 2026 CPI), (c) table/chart OCR chunks, and (d) near-miss distractors (same topic, wrong year/entity) plus out-of-corpus questions.
- **Accuracy Metrics:**
  - Binary classification **Precision**, **Recall**, **F1**, and **Accuracy** against human-annotated gold labels.
  - **Agreement ($\text{Cohen's } \kappa$)** with a frontier LLM grader.
  - **False-Positive Rate on Near-Misses** (critical for finance: catching wrong-year or wrong-unit passages) and **Abstention Accuracy** on unsupported questions.
- **Latency & Resource Metrics:**
  - **Per-passage grading latency** (ms/chunk) and **end-to-end query latency** (p50 and p95 in ms) on standard CPU (and optional GPU).
  - **Peak RAM/VRAM footprint** and **retry-trigger rate** (ensuring higher recall doesn't cause unnecessary rewrites).
