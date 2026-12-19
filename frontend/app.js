const state = {
  lastResponse: null,
  history: [],
  uploadSessionId: null,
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
  const totalGrades = audit.chunk_grades.length;
  const relevantGrades = audit.chunk_grades.filter((g) => g.grade === "Relevant").length;
  const irrelevantGrades = totalGrades - relevantGrades;
  const claimCount = audit.verification.claims.length;
  const supportedClaims = audit.verification.claims.filter((c) => c.status === "supported").length;
  el("audit-summary").innerHTML = `
    <span class="metric-chip"><strong>${audit.retries_used}</strong> rewrite(s)</span>
    <span class="metric-chip"><strong>${relevantGrades}</strong> relevant / <strong>${irrelevantGrades}</strong> filtered</span>
    <span class="metric-chip">Filtered ratio <strong>${totalGrades ? `${((irrelevantGrades / totalGrades) * 100).toFixed(0)}%` : "—"}</strong></span>
    <span class="metric-chip">Grounded claims <strong>${claimCount ? `${supportedClaims}/${claimCount}` : "0"}</strong></span>
  `;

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

  renderProgress(audit.state_transitions);
}

function renderProgress(transitions) {
  const panel = el("progress-panel");
  panel.classList.remove("hidden");
  const list = el("workflow-progress");
  list.innerHTML = transitions.map((transition, index) => {
    const last = index === transitions.length - 1;
    const stateClass = last ? "current" : "done";
    return `<li class="${stateClass}" title="${escapeHtml(transition.detail)}"><span class="workflow-dot"></span>${escapeHtml(transition.to_state)}</li>`;
  }).join("");
  el("progress-current").textContent = transitions.length
    ? `${transitions[transitions.length - 1].to_state} · ${transitions[transitions.length - 1].detail}`
    : "Waiting to start";
}

function showLiveTransition(transition) {
  const panel = el("progress-panel");
  panel.classList.remove("hidden");
  const list = el("workflow-progress");
  list.querySelectorAll("li").forEach((item) => {
    item.classList.remove("current");
    item.classList.add("done");
  });
  const item = document.createElement("li");
  item.className = "current";
  item.title = transition.detail;
  item.innerHTML = `<span class="workflow-dot"></span>${escapeHtml(transition.to_state)}`;
  list.appendChild(item);
  el("progress-current").textContent = `${transition.to_state} · ${transition.detail}`;
}

function renderResponse(data) {
  state.lastResponse = data;
  el("export-btn").disabled = false;
  el("export-csv-btn").disabled = false;
  el("export-pdf-btn").disabled = false;
  el("result-area").classList.remove("hidden");

  const statusBadge = el("status-badge");
  statusBadge.textContent = data.status === "answered" ? "Verified Final Answer" : "Insufficient Evidence";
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
  el("result-area").classList.remove("hidden");
  el("workflow-progress").replaceChildren();
  el("progress-panel").classList.remove("hidden");
  el("progress-current").textContent = "Starting workflow…";

  try {
    const payload = {
      question,
      top_k: Number(el("top-k-input").value) || 5,
      max_retries: Number(el("max-retries-input").value) || 2,
    };
    if (state.uploadSessionId) payload.upload_session_id = state.uploadSessionId;
    const resp = await fetch(`${apiBase()}/ask/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) {
      const errBody = await resp.text();
      throw new Error(`HTTP ${resp.status}: ${errBody}`);
    }
    if (!resp.body) throw new Error("Streaming response is unavailable in this browser.");
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let data = null;
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      for (const line of lines) {
        if (!line.trim()) continue;
        const event = JSON.parse(line);
        if (event.type === "transition") showLiveTransition(event.data);
        else if (event.type === "result") data = event.data;
        else if (event.type === "error") throw new Error(event.detail);
      }
      if (done) break;
    }
    if (!data) throw new Error("The workflow ended without a response.");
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

async function uploadSelectedFiles() {
  const files = Array.from(el("upload-input").files || []);
  if (!files.length) {
    el("upload-status").textContent = "Choose one or more files first.";
    return;
  }
  const button = el("upload-btn");
  button.disabled = true;
  button.textContent = "Indexing…";
  el("upload-status").textContent = `Uploading ${files.length} file(s)…`;
  try {
    const form = new FormData();
    files.forEach((file) => form.append("files", file));
    const url = new URL(`${apiBase()}/uploads`, window.location.href);
    if (state.uploadSessionId) url.searchParams.set("session_id", state.uploadSessionId);
    const response = await fetch(url, { method: "POST", body: form });
    if (!response.ok) throw new Error((await response.text()) || `HTTP ${response.status}`);
    const result = await response.json();
    state.uploadSessionId = result.session_id;
    el("upload-status").textContent = `${result.total_uploaded_chunks} session chunk(s) indexed; ${result.issues.length} ingestion issue(s). Uploaded content supplements the approved corpus for your queries.`;
    el("clear-uploads-btn").classList.remove("hidden");
    el("upload-input").value = "";
  } catch (error) {
    el("upload-status").textContent = `Upload failed: ${error.message}`;
  } finally {
    button.disabled = false;
    button.textContent = "Index selected files";
  }
}

async function clearUploadedSession() {
  if (state.uploadSessionId) {
    await fetch(`${apiBase()}/uploads/${encodeURIComponent(state.uploadSessionId)}`, { method: "DELETE" });
  }
  state.uploadSessionId = null;
  el("clear-uploads-btn").classList.add("hidden");
  el("upload-status").textContent = "Uploaded session cleared. The approved corpus remains unchanged.";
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
  const responses = state.history.map((item) => item.response);
  const gradeCounts = responses.flatMap((item) => item.audit_log.chunk_grades)
    .reduce((counts, grade) => ({ ...counts, [grade.grade]: (counts[grade.grade] || 0) + 1 }), {});
  const claims = responses.flatMap((item) => item.audit_log.verification.claims);
  const totalGrades = Object.values(gradeCounts).reduce((sum, count) => sum + count, 0);
  const report = {
    generated_at: new Date().toISOString(),
    latest_response: state.lastResponse,
    session_responses: responses,
    session_summary: {
      query_count: responses.length,
      rewrite_count: responses.reduce((sum, item) => sum + item.audit_log.retries_used, 0),
      chunk_grade_counts: gradeCounts,
      filtered_chunk_ratio: totalGrades ? (gradeCounts.Irrelevant || 0) / totalGrades : 0,
      grounded_claim_ratio: claims.length ? claims.filter((claim) => claim.status === "supported").length / claims.length : null,
    },
  };
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
  downloadAudit(blob, "json");
});

function downloadAudit(blob, format) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `rag_audit_session_report.${format}`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

for (const format of ["csv", "pdf"]) {
  el(`export-${format}-btn`).addEventListener("click", async () => {
    const status = el("audit-export-status");
    try {
      const responses = state.history.map((item) => item.response);
      const response = await fetch(`/api/audit/${format}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(responses),
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      downloadAudit(await response.blob(), format);
      status.textContent = `${format.toUpperCase()} report downloaded.`;
    } catch (error) {
      status.textContent = `Audit export failed (${error.message}).`;
    }
  });
}

el("upload-btn").addEventListener("click", uploadSelectedFiles);
el("clear-uploads-btn").addEventListener("click", clearUploadedSession);

el("backend-url-input").addEventListener("change", checkHealth);
checkHealth();
