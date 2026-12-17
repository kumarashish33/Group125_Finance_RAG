const state = {
  lastResponse: null,
  history: [],
};

const el = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function apiBase() {
  return (el("backend-url-input").value || "/api").replace(/\/+$/, "");
}

async function checkHealth() {
  const pill = el("health-pill");
  try {
    const resp = await fetch(`${apiBase()}/health`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    pill.textContent = `Online · ${data.chunks_loaded} chunks (${data.llm_provider})`;
    pill.className = "pill pill-ok";
  } catch (err) {
    pill.textContent = `Backend offline (${err.message})`;
    pill.className = "pill pill-err";
  }
}

function confidenceClass(level) {
  if (level === "High") return "pill pill-ok";
  if (level === "Medium") return "pill pill-warn";
  return "pill pill-err";
}

function renderCitations(citations) {
  el("citations-count").textContent = String(citations.length);
  const container = el("citations-list");
  if (!citations.length) {
    container.innerHTML = `<p class="empty-state">No supporting citations (insufficient evidence fallback).</p>`;
    return;
  }
  container.innerHTML = citations
    .map((c) => {
      const pageLabel = c.page_number != null ? `Page ${c.page_number}` : "Non-PDF";
      const linkHtml = c.source_url
        ? `<a href="${escapeHtml(c.source_url)}" target="_blank" rel="noopener noreferrer">Official source</a>`
        : "";
      return `
        <div class="citation-card">
          <div class="citation-title">${escapeHtml(c.filename)}</div>
          <div class="citation-meta">${escapeHtml(c.document_id)} · ${escapeHtml(pageLabel)} · Cosine ${Number(c.score).toFixed(3)}</div>
          <p class="citation-excerpt">${escapeHtml(c.excerpt)}</p>
          ${linkHtml}
        </div>
      `;
    })
    .join("");
}

function renderAuditLog(audit) {
  el("tab-transitions").innerHTML = `
    <table>
      <thead><tr><th>Round</th><th>From</th><th>To</th><th>Time (ms)</th><th>Detail</th></tr></thead>
      <tbody>
        ${audit.state_transitions
          .map(
            (t) => `
          <tr>
            <td>${t.round}</td>
            <td><code>${escapeHtml(t.from_state)}</code></td>
            <td><code>${escapeHtml(t.to_state)}</code></td>
            <td>${Number(t.timestamp_ms).toFixed(2)}</td>
            <td>${escapeHtml(t.detail)}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;

  el("tab-queries").innerHTML = `
    <table>
      <thead><tr><th>Round</th><th>Type</th><th>Query</th><th>Rewrite Reason</th></tr></thead>
      <tbody>
        ${audit.queries
          .map(
            (q) => `
          <tr>
            <td>${q.round}</td>
            <td><span class="pill ${q.is_rewrite ? "pill-warn" : "pill-neutral"}">${q.is_rewrite ? "Rewrite" : "Original"}</span></td>
            <td>${escapeHtml(q.query)}</td>
            <td>${escapeHtml(q.rewrite_reason || "—")}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;

  el("tab-grades").innerHTML = `
    <table>
      <thead><tr><th>Round</th><th>Chunk</th><th>Source</th><th>Cosine</th><th>Grade</th><th>Reason</th></tr></thead>
      <tbody>
        ${audit.chunk_grades
          .map(
            (g) => `
          <tr>
            <td>${g.round}</td>
            <td><code>${escapeHtml(g.chunk_id)}</code></td>
            <td>${escapeHtml(g.filename)}${g.page_number != null ? ` (p. ${g.page_number})` : ""}</td>
            <td>${Number(g.score).toFixed(3)}</td>
            <td><span class="pill ${g.grade === "Relevant" ? "pill-ok" : "pill-err"}">${escapeHtml(g.grade)}</span></td>
            <td>${escapeHtml(g.reason)}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;

  const v = audit.verification;
  const claimsHtml = v.claims.length
    ? `<table>
        <thead><tr><th>Status</th><th>Claim</th><th>Checked Figures / Units / Periods / Entities</th><th>Reason</th></tr></thead>
        <tbody>
          ${v.claims
            .map(
              (c) => `
            <tr>
              <td><span class="pill ${c.status === "supported" ? "pill-ok" : "pill-err"}">${escapeHtml(c.status)}</span></td>
              <td>${escapeHtml(c.claim)}</td>
              <td>
                Fig: ${escapeHtml((c.checked_figures || []).join(", ") || "—")}<br/>
                Unit: ${escapeHtml((c.checked_units || []).join(", ") || "—")}<br/>
                Period: ${escapeHtml((c.checked_periods || []).join(", ") || "—")}<br/>
                Entity: ${escapeHtml((c.checked_entities || []).join(", ") || "—")}
              </td>
              <td>${escapeHtml(c.reason)}</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`
    : `<p class="empty-state">${escapeHtml(v.summary)}</p>`;

  el("tab-verification").innerHTML = `
    <p class="rationale"><strong>Verification Summary:</strong> ${escapeHtml(v.summary)}</p>
    ${claimsHtml}
  `;
}

function renderResponse(data) {
  state.lastResponse = data;
  el("export-btn").disabled = false;
  el("result-area").classList.remove("hidden");

  const statusBadge = el("status-badge");
  statusBadge.textContent = data.status === "answered" ? "Verified Answer" : "Insufficient Evidence";
  statusBadge.className = data.status === "answered" ? "pill pill-ok" : "pill pill-warn";

  const confBadge = el("confidence-badge");
  confBadge.textContent = `${data.confidence} Confidence`;
  confBadge.className = confidenceClass(data.confidence);

  el("retry-badge").textContent = `Retries: ${data.audit_log.retries_used}/${data.audit_log.max_retries}`;
  el("latency-badge").textContent = `Latency: ${Number(data.audit_log.latency_ms).toFixed(1)} ms`;
  el("confidence-rationale").textContent = data.confidence_rationale;
  el("answer-text").textContent = data.answer;

  renderCitations(data.citations || []);
  renderAuditLog(data.audit_log);
}

function addHistory(question, response) {
  state.history.unshift({ question, response });
  const list = el("history-list");
  list.innerHTML = state.history
    .slice(0, 12)
    .map(
      (item, idx) => `
      <li class="history-item" data-idx="${idx}">
        <strong>[${escapeHtml(item.response.confidence)}]</strong> ${escapeHtml(item.question)}
      </li>`
    )
    .join("");
  list.querySelectorAll(".history-item").forEach((node) => {
    node.addEventListener("click", () => {
      const entry = state.history[Number(node.dataset.idx)];
      if (entry) {
        el("question-input").value = entry.question;
        renderResponse(entry.response);
      }
    });
  });
}

async function submitQuestion(question) {
  const errBanner = el("error-banner");
  errBanner.classList.add("hidden");
  const btn = el("submit-btn");
  btn.disabled = true;
  btn.textContent = "Running…";

  try {
    const payload = {
      question,
      top_k: Number(el("top-k-input").value) || 5,
      max_retries: Number(el("max-retries-input").value) || 2,
    };
    const resp = await fetch(`${apiBase()}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) {
      const errBody = await resp.text();
      throw new Error(`HTTP ${resp.status}: ${errBody}`);
    }
    const data = await resp.json();
    renderResponse(data);
    addHistory(question, data);
  } catch (err) {
    errBanner.textContent = `Request failed: ${err.message}. Ensure backend_api.py is running on port 8000.`;
    errBanner.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Self-Corrective RAG";
  }
}

el("ask-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = el("question-input").value.trim();
  if (q) submitQuestion(q);
});

document.querySelectorAll(".sample-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    el("question-input").value = btn.dataset.q || "";
    submitQuestion(btn.dataset.q || "");
  });
});

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    el(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

el("export-btn").addEventListener("click", () => {
  if (!state.lastResponse) return;
  const blob = new Blob([JSON.stringify(state.lastResponse, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "rag_audit_response.json";
  a.click();
  URL.revokeObjectURL(url);
});

el("backend-url-input").addEventListener("change", checkHealth);
checkHealth();
