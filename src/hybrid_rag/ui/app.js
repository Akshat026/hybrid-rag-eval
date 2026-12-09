const state = {
  latestReport: null,
  sessionId: `sess-${Date.now()}`,
  history: [],
  apiKey: sessionStorage.getItem("hybrid_rag_api_key") || "",
};

let lastQueryResponse = null;

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function apiFetch(url, options = {}) {
  const headers = new Headers(options.headers || {});
  if (state.apiKey) {
    headers.set("X-API-Key", state.apiKey);
  }
  let res = await fetch(url, { ...options, headers });
  if (res.status === 401) {
    const entered = window.prompt("This API requires an API key (X-API-Key):", state.apiKey || "");
    if (entered) {
      state.apiKey = entered.trim();
      sessionStorage.setItem("hybrid_rag_api_key", state.apiKey);
      headers.set("X-API-Key", state.apiKey);
      res = await fetch(url, { ...options, headers });
    }
  }
  return res;
}

// Tab switching
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

// Sample query chips
document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    document.getElementById("query-input").value = chip.dataset.q;
  });
});

async function loadHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    const cacheInfo = data.cache
      ? `Cache: ${data.cache.entries} entries (${Math.round(data.cache.hit_rate * 100)}% hit)`
      : "Cache: off";
    document.getElementById("status-pills").innerHTML = `
      <span class="pill ok">Chunks: ${data.indexed_chunks}</span>
      <span class="pill accent">Embed: ${esc(data.embedding_backend)}</span>
      <span class="pill accent">Rerank: ${esc(data.reranker_backend)}</span>
      <span class="pill">LLM: ${esc(data.llm_provider)}</span>
      <span class="pill">${esc(cacheInfo)}</span>
    `;
  } catch (err) {
    document.getElementById("status-pills").innerHTML = `<span class="pill fail">API offline</span>`;
  }
}

async function runQuery() {
  const query = document.getElementById("query-input").value.trim();
  if (!query) return;

  const btn = document.getElementById("run-query-btn");
  btn.disabled = true;
  btn.textContent = "Running...";

  try {
    const docFilter = document.getElementById("doc-filter-select")?.value;
    const minScoreRaw = document.getElementById("min-score-input")?.value?.trim();
    const useStream = document.getElementById("stream-checkbox")?.checked ?? true;
    const payload = {
      query,
      strategy: document.getElementById("strategy-select").value,
      top_k: Number(document.getElementById("topk-input").value || 5),
      use_cache: document.getElementById("cache-checkbox").checked,
      expand_query: document.getElementById("expand-checkbox")?.checked ?? true,
      filters: docFilter ? { doc_id: docFilter } : null,
      min_score: minScoreRaw ? Number(minScoreRaw) : null,
      history: state.history,
      session_id: state.sessionId,
    };

    if (!useStream) {
      const res = await apiFetch("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        renderErrorResult(data.detail || `Request failed (${res.status})`);
        return;
      }
      renderQueryResult(data);
      recordTurn(query, data.answer);
      loadHealth();
      return;
    }

    const res = await apiFetch("/api/query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok || !res.body) {
      const errData = await res.json().catch(() => ({}));
      renderErrorResult(errData.detail || `Stream request failed (${res.status})`);
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let streamedAnswer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() || "";

      for (const block of blocks) {
        if (!block.trim()) continue;
        let eventName = "message";
        let dataLine = "";
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) eventName = line.slice(6).trim();
          if (line.startsWith("data:")) dataLine += line.slice(5).trim();
        }
        if (!dataLine) continue;
        const parsed = JSON.parse(dataLine);
        if (eventName === "metadata") {
          renderQueryResult({ ...parsed, answer: "", citations: [], invalid_citations: [], model_used: "streaming..." });
        } else if (eventName === "token") {
          streamedAnswer += parsed.text || "";
          document.getElementById("answer-text").textContent = streamedAnswer;
        } else if (eventName === "done") {
          renderQueryResult(parsed);
          recordTurn(query, parsed.answer);
        } else if (eventName === "error") {
          renderErrorResult(parsed.detail || "Streaming error");
        }
      }
    }
    loadHealth();
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Query";
  }
}

function renderErrorResult(message) {
  document.getElementById("query-results").classList.remove("hidden");
  document.getElementById("answer-badges").innerHTML = `<span class="pill fail">ERROR</span>`;
  document.getElementById("answer-text").textContent = message;
  document.getElementById("citations-row").innerHTML = "";
}

function recordTurn(userQuery, assistantAnswer) {
  state.history.push({ role: "user", content: userQuery });
  state.history.push({ role: "assistant", content: assistantAnswer });
  if (state.history.length > 12) {
    state.history = state.history.slice(-12);
  }
  renderChatThread();
}

function renderChatThread() {
  const card = document.getElementById("chat-thread-card");
  const container = document.getElementById("chat-thread");
  const countEl = document.getElementById("chat-turns-count");
  const turns = Math.floor(state.history.length / 2);
  if (countEl) countEl.textContent = String(turns);
  if (!card || !container) return;

  if (!state.history.length) {
    card.classList.add("hidden");
    container.innerHTML = "";
    return;
  }
  card.classList.remove("hidden");
  document.getElementById("session-id-pill").textContent = state.sessionId;
  container.innerHTML = state.history
    .map((t) => `<div class="chat-msg ${esc(t.role)}"><strong>${t.role === "user" ? "You" : "Assistant"}:</strong> ${esc(t.content)}</div>`)
    .join("");
}

async function resetChat() {
  const oldSession = state.sessionId;
  state.history = [];
  state.sessionId = `sess-${Date.now()}`;
  renderChatThread();
  await apiFetch(`/api/sessions/${encodeURIComponent(oldSession)}`, { method: "DELETE" }).catch(() => {});
}

function renderSafeMarkdown(text) {
  const raw = String(text ?? "");
  const codeBlocks = [];
  const placeholderText = raw.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push(`<pre><code class="lang-${esc(lang)}">${esc(code.trimEnd())}</code></pre>`);
    return `@@CODEBLOCK_${idx}@@`;
  });

  let html = esc(placeholderText)
    .replace(/`([^`\n]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(
      /\[([a-zA-Z0-9_-]+#c\d+)\]/g,
      '<button type="button" class="inline-cite-btn" data-cid="$1">[$1]</button>'
    )
    .replace(/\n/g, "<br />");

  codeBlocks.forEach((blockHtml, idx) => {
    html = html.replace(`@@CODEBLOCK_${idx}@@`, blockHtml);
  });
  return html;
}

function focusChunk(chunkId) {
  const el = document.getElementById(`chunk-${chunkId}`);
  if (!el) return;
  document.querySelectorAll(".chunk-card.highlight-chunk").forEach((c) => c.classList.remove("highlight-chunk"));
  el.classList.add("highlight-chunk");
  el.scrollIntoView({ behavior: "smooth", block: "center" });
}

function renderQueryResult(data) {
  lastQueryResponse = data;
  const fbStatus = document.getElementById("feedback-status");
  if (fbStatus) fbStatus.textContent = "";
  document.getElementById("query-results").classList.remove("hidden");
  const ansEl = document.getElementById("answer-text");
  ansEl.innerHTML = renderSafeMarkdown(data.answer);
  ansEl.querySelectorAll(".inline-cite-btn").forEach((b) => {
    b.addEventListener("click", () => focusChunk(b.dataset.cid));
  });

  const cacheBadge = data.cache_hit
    ? `<span class="pill ok">CACHE HIT (sim ${data.cache_similarity})</span>`
    : `<span class="pill">CACHE MISS</span>`;
  const refusalBadge = data.insufficient_context
    ? `<span class="pill warn">INSUFFICIENT CONTEXT</span>`
    : "";
  const condensedBadge = data.condensed_query
    ? `<span class="pill accent" title="${esc(data.condensed_query)}">Follow-up Condensed</span>`
    : "";
  const expandedBadge = data.expanded_query
    ? `<span class="pill accent" title="${esc(data.expanded_query)}">Expanded Query</span>`
    : "";
  const entailBadge = data.citation_entailment_rate != null
    ? `<span class="pill ${data.citation_entailment_rate >= 0.8 ? "ok" : "warn"}" title="Fraction of cited sentences entailed by their cited chunk">Cite Entailment: ${(data.citation_entailment_rate * 100).toFixed(0)}%</span>`
    : "";

  document.getElementById("answer-badges").innerHTML = `
    <span class="pill accent">${esc(data.strategy)}</span>
    ${cacheBadge}
    ${refusalBadge}
    ${condensedBadge}
    ${expandedBadge}
    ${entailBadge}
    <span class="pill">Model: ${esc(data.model_used)}</span>
  `;

  const validCitations = (data.citations || [])
    .map((c) => `<button type="button" class="citation-tag" data-cid="${esc(c)}">[${esc(c)}]</button>`)
    .join("");
  const invalidCitations = (data.invalid_citations || []).length
    ? `<span class="pill fail" title="Citations not present in retrieved chunks">Ungrounded citations: ${esc(data.invalid_citations.join(", "))}</span>`
    : "";
  const unentailedCitations = (data.unentailed_citations || []).length
    ? `<span class="pill warn" title="Citations not entailed by the cited chunk text">Unentailed citations: ${esc(data.unentailed_citations.join(", "))}</span>`
    : "";
  const citationsEl = document.getElementById("citations-row");
  citationsEl.innerHTML = `${validCitations}${invalidCitations}${unentailedCitations}`;
  citationsEl.querySelectorAll(".citation-tag").forEach((b) => {
    b.addEventListener("click", () => focusChunk(b.dataset.cid));
  });

  const lat = data.latency || {};
  document.getElementById("total-latency-badge").textContent = `Total: ${lat.total_ms?.toFixed(1) ?? 0} ms`;

  const stages = [
    ["Cache Lookup", lat.cache_lookup_ms || 0],
    ["Embed Query", lat.embed_query_ms || 0],
    ["Dense Search", lat.dense_search_ms || 0],
    ["BM25 Sparse", lat.sparse_search_ms || 0],
    ["RRF Fusion", lat.fusion_ms || 0],
    ["Reranking", lat.rerank_ms || 0],
    ["Generation", lat.generation_ms || 0],
  ];
  const maxMs = Math.max(...stages.map((s) => s[1]), 1);
  document.getElementById("latency-bars").innerHTML = stages
    .map(([name, ms]) => {
      const pct = Math.min(100, Math.round((ms / maxMs) * 100));
      return `
        <div class="lat-row">
          <span>${esc(name)}</span>
          <div class="lat-track"><div class="lat-fill" style="width:${pct}%"></div></div>
          <span>${ms.toFixed(1)} ms</span>
        </div>`;
    })
    .join("");

  document.getElementById("cost-tokens-row").innerHTML = `
    <span>Prompt tokens: <strong>${data.prompt_tokens}</strong></span>
    <span>Completion tokens: <strong>${data.completion_tokens}</strong></span>
    <span>Est. Cost: <strong>$${Number(data.estimated_cost_usd || 0).toFixed(6)}</strong></span>
    ${data.trace_id ? `<span>Trace: <strong>${esc(data.trace_id.slice(0, 12))}</strong></span>` : ""}
  `;

  document.getElementById("chunks-list").innerHTML = (data.retrieved_chunks || [])
    .map((rc, idx) => {
      const c = rc.chunk;
      const pills = [
        `<span class="score-pill">Final: <strong>${rc.final_score.toFixed(4)}</strong></span>`,
        rc.rerank_score != null ? `<span class="score-pill">Rerank: <strong>${rc.rerank_score.toFixed(4)}</strong></span>` : "",
        rc.rrf_score != null ? `<span class="score-pill">RRF: <strong>${rc.rrf_score.toFixed(4)}</strong></span>` : "",
        rc.dense_rank != null ? `<span class="score-pill">Dense #${rc.dense_rank} (${rc.dense_score.toFixed(3)})</span>` : "",
        rc.sparse_rank != null ? `<span class="score-pill">BM25 #${rc.sparse_rank} (${rc.sparse_score.toFixed(2)})</span>` : "",
      ].join("");

      return `
        <div id="chunk-${esc(c.chunk_id)}" class="chunk-card">
          <div class="chunk-head">
            <span class="chunk-id">#${idx + 1} [${esc(c.chunk_id)}] &bull; ${esc(c.title)} &rsaquo; ${esc(c.section)}</span>
            <div class="score-pills">${pills}</div>
          </div>
          <p class="chunk-text">${esc(c.text)}</p>
        </div>`;
    })
    .join("");
}

async function clearCache() {
  await apiFetch("/api/cache", { method: "DELETE" });
  loadHealth();
}

async function loadLatestEval() {
  const emptyEl = document.getElementById("eval-empty");
  const contentEl = document.getElementById("eval-content");
  try {
    const res = await apiFetch("/api/eval/latest");
    if (!res.ok) {
      emptyEl.textContent = "No evaluation report saved yet. Click 'Run Full Ablation Benchmark' to generate one.";
      emptyEl.classList.remove("hidden");
      contentEl.classList.add("hidden");
      return;
    }
    const report = await res.json();
    renderAblationReport(report);
  } catch (err) {
    emptyEl.textContent = "Failed to load evaluation report.";
  }
}

async function runEvaluation() {
  const btn = document.getElementById("run-eval-btn");
  const useJudge = document.getElementById("use-judge-checkbox")?.checked ?? false;
  const split = document.getElementById("eval-split-select")?.value || "all";
  btn.disabled = true;
  btn.textContent = "Running Ablation Suite...";
  try {
    const res = await apiFetch(
      `/api/eval/run?include_extended=true&use_llm_judge=${useJudge}&split=${encodeURIComponent(split)}`,
      { method: "POST" }
    );
    const report = await res.json();
    renderAblationReport(report);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Full Ablation Benchmark";
  }
}

async function loadTuningResults() {
  try {
    const res = await apiFetch("/api/eval/tuning");
    if (!res.ok) return;
    const data = await res.json();
    renderTuningResults(data.trials || []);
  } catch (_) {}
}

async function runTuning() {
  const btn = document.getElementById("run-tune-btn");
  btn.disabled = true;
  btn.textContent = "Sweeping...";
  try {
    const res = await apiFetch("/api/eval/tune", { method: "POST" });
    if (res.ok) {
      const data = await res.json();
      renderTuningResults(data.trials || []);
    }
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Param Sweep";
  }
}

function renderTuningResults(trials) {
  const tbody = document.querySelector("#tuning-table tbody");
  if (!tbody) return;
  tbody.innerHTML = trials
    .map(
      (t) => `
      <tr>
        <td>${t.chunk_size}</td>
        <td>${t.chunk_overlap}</td>
        <td>${t.rrf_k}</td>
        <td>${t.dense_weight.toFixed(1)}</td>
        <td>${t.sparse_weight.toFixed(1)}</td>
        <td>${t.recall_at_k.toFixed(3)}</td>
        <td>${t.mrr_at_k.toFixed(3)}</td>
        <td>${t.context_recall.toFixed(3)}</td>
        <td><strong>${t.composite_score.toFixed(4)}</strong></td>
        <td>${t.held_out_recall_at_k != null ? t.held_out_recall_at_k.toFixed(3) : "-"}</td>
        <td>${t.held_out_mrr_at_k != null ? t.held_out_mrr_at_k.toFixed(3) : "-"}</td>
        <td><strong>${t.held_out_composite_score != null ? t.held_out_composite_score.toFixed(4) : "-"}</strong></td>
      </tr>`
    )
    .join("");
}

function renderAblationReport(report) {
  state.latestReport = report;
  document.getElementById("eval-empty").classList.add("hidden");
  document.getElementById("eval-content").classList.remove("hidden");

  const gateEl = document.getElementById("gate-banner");
  if (report.gate_check) {
    gateEl.classList.remove("hidden", "passed", "failed");
    gateEl.classList.add(report.gate_check.passed ? "passed" : "failed");
    const mrrCiNote = report.gate_check.mrr_diff_vs_dense
      ? ` | MRR vs dense: ${report.gate_check.mrr_diff_vs_dense.mean >= 0 ? "+" : ""}${report.gate_check.mrr_diff_vs_dense.mean.toFixed(3)} [${report.gate_check.mrr_diff_vs_dense.ci_low.toFixed(3)}..${report.gate_check.mrr_diff_vs_dense.ci_high.toFixed(3)}]`
      : "";
    if (report.gate_check.passed) {
      gateEl.textContent = `CI Regression Gate PASSED for ${report.gate_check.checked_strategy} (${report.summaries[0]?.num_cases || 0} answerable cases, split=${report.split || "all"}${mrrCiNote}).`;
    } else {
      gateEl.textContent = `CI Regression Gate FAILED: ${report.gate_check.failures.join(" | ")}`;
    }
  }

  const refEl = document.getElementById("refusal-banner");
  if (refEl) {
    if (report.refusal_calibration) {
      const rc = report.refusal_calibration;
      refEl.classList.remove("hidden");
      refEl.textContent = `Refusal Calibration (${rc.unanswerable_count} unanswerable / ${rc.answerable_count} answerable): Recommended min_score = ${rc.best_threshold.toFixed(4)} (F1 ${rc.best_f1.toFixed(3)})`;
    } else {
      refEl.classList.add("hidden");
    }
  }

  const metrics = [
    ["recall_at_k", "Recall@k"],
    ["mrr_at_k", "MRR@k"],
    ["ndcg_at_k", "NDCG@k"],
    ["faithfulness", "Faithfulness"],
  ];

  document.getElementById("ablation-charts").innerHTML = metrics
    .map(([key, label]) => {
      const bestVal = Math.max(...report.summaries.map((s) => s[key]));
      const rows = report.summaries
        .map((s) => {
          const val = s[key];
          const pct = Math.round(val * 100);
          const isBest = val === bestVal ? "best" : "";
          return `
            <div class="bar-row">
              <span>${esc(s.strategy)}</span>
              <div class="bar-track"><div class="bar-fill ${isBest}" style="width:${pct}%"></div></div>
              <span>${val.toFixed(3)}</span>
            </div>`;
        })
        .join("");
      return `<div class="mini-chart"><h4>${esc(label)}</h4>${rows}</div>`;
    })
    .join("");

  document.querySelector("#ablation-table tbody").innerHTML = report.summaries
    .map((s) => {
      const rCi = s.confidence_intervals?.recall_at_k;
      const mCi = s.confidence_intervals?.mrr_at_k;
      const rCell = rCi ? `${s.recall_at_k.toFixed(3)} <span class="label-muted">(${rCi.ci_low.toFixed(2)}-${rCi.ci_high.toFixed(2)})</span>` : s.recall_at_k.toFixed(3);
      const mCell = mCi ? `${s.mrr_at_k.toFixed(3)} <span class="label-muted">(${mCi.ci_low.toFixed(2)}-${mCi.ci_high.toFixed(2)})</span>` : s.mrr_at_k.toFixed(3);
      return `
      <tr>
        <td><code>${esc(s.strategy)}</code></td>
        <td>${rCell}</td>
        <td>${mCell}</td>
        <td>${s.ndcg_at_k.toFixed(3)}</td>
        <td>${s.context_precision.toFixed(3)}</td>
        <td>${s.context_recall.toFixed(3)}</td>
        <td>${s.faithfulness.toFixed(3)}</td>
        <td>${s.answer_relevance.toFixed(3)}</td>
        <td>${s.p50_latency_ms.toFixed(1)}</td>
        <td>${s.p95_latency_ms.toFixed(1)}</td>
      </tr>`;
    })
    .join("");

  const targetSum = report.summaries.find((s) => s.strategy === "hybrid_rrf_rerank") || report.summaries[0];
  const catLabel = document.getElementById("cat-strategy-label");
  if (catLabel && targetSum) catLabel.textContent = targetSum.strategy;
  const catBody = document.querySelector("#category-table tbody");
  if (catBody && targetSum && targetSum.by_category) {
    catBody.innerHTML = Object.values(targetSum.by_category)
      .map(
        (c) => `
        <tr>
          <td><code>${esc(c.category)}</code></td>
          <td>${c.num_cases}</td>
          <td>${c.recall_at_k.toFixed(3)}</td>
          <td>${c.mrr_at_k.toFixed(3)}</td>
          <td>${c.context_recall.toFixed(3)}</td>
          <td>${c.faithfulness.toFixed(3)}</td>
        </tr>`
      )
      .join("");
  }

  const diffBody = document.querySelector("#baseline-diff-table tbody");
  if (diffBody) {
    const fmtDelta = (v, digits = 3) => (v >= 0 ? `+${v.toFixed(digits)}` : v.toFixed(digits));
    diffBody.innerHTML = (report.baseline_diffs || [])
      .map(
        (d) => `
        <tr>
          <td><code>${esc(d.strategy)}</code></td>
          <td>${fmtDelta(d.recall_delta)}</td>
          <td>${fmtDelta(d.mrr_delta)}</td>
          <td>${fmtDelta(d.context_recall_delta)}</td>
          <td>${fmtDelta(d.faithfulness_delta)}</td>
          <td>${fmtDelta(d.p95_latency_delta_ms, 1)}</td>
        </tr>`
      )
      .join("");
  }

  renderCaseDrilldown(document.getElementById("drilldown-strategy-select").value);
}

function renderCaseDrilldown(strategy) {
  if (!state.latestReport) return;
  document.getElementById("drilldown-strategy-label").textContent = strategy;
  const summary = state.latestReport.summaries.find((s) => s.strategy === strategy) || state.latestReport.summaries[0];
  if (!summary) return;

  document.querySelector("#cases-table tbody").innerHTML = summary.cases
    .map(
      (c) => `
      <tr>
        <td><code>${esc(c.case_id)}</code></td>
        <td>${esc(c.category)}</td>
        <td>${esc(c.query)}</td>
        <td>${c.recall_at_k.toFixed(2)}</td>
        <td>${c.mrr_at_k.toFixed(2)}</td>
        <td>${c.context_recall.toFixed(2)}</td>
        <td>${c.faithfulness.toFixed(2)}</td>
        <td><code>${esc(c.retrieved_doc_ids.join(", "))}</code></td>
      </tr>`
    )
    .join("");
}

async function loadCorpus() {
  const res = await apiFetch("/api/corpus");
  if (!res.ok) return;
  const data = await res.json();
  document.getElementById("corpus-stats-pill").textContent = `${data.total_documents} docs / ${data.total_chunks} chunks`;
  const filterSelect = document.getElementById("doc-filter-select");
  if (filterSelect) {
    const prev = filterSelect.value;
    filterSelect.innerHTML =
      `<option value="">All Runbooks</option>` +
      data.documents.map((d) => `<option value="${esc(d.doc_id)}">${esc(d.doc_id)}</option>`).join("");
    if (prev && data.documents.some((d) => d.doc_id === prev)) {
      filterSelect.value = prev;
    }
  }

  document.querySelector("#corpus-table tbody").innerHTML = data.documents
    .map(
      (d) => `
      <tr>
        <td><code>${esc(d.doc_id)}</code></td>
        <td>${esc(d.title)}</td>
        <td>${esc(d.source)}</td>
        <td>${d.chunks}</td>
        <td><button class="btn btn-secondary delete-doc-btn" type="button" data-doc-id="${esc(d.doc_id)}">Delete</button></td>
      </tr>`
    )
    .join("");

  document.querySelectorAll(".delete-doc-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const docId = btn.dataset.docId;
      btn.disabled = true;
      await apiFetch(`/api/corpus/${encodeURIComponent(docId)}`, { method: "DELETE" });
      loadCorpus();
      loadHealth();
    });
  });
}

async function submitFeedback(rating) {
  if (!lastQueryResponse) return;
  let reason = "";
  if (rating === "down") {
    reason = window.prompt("Optional note on why this answer failed (captured as candidate golden case):", "") || "";
  }
  const payload = {
    query: lastQueryResponse.query,
    answer: lastQueryResponse.answer,
    strategy: lastQueryResponse.strategy,
    rating,
    reason,
    citations: lastQueryResponse.citations || [],
    retrieved_doc_ids: (lastQueryResponse.retrieved_chunks || []).map((rc) => rc.chunk.doc_id),
  };
  const res = await apiFetch("/api/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const statusEl = document.getElementById("feedback-status");
  if (!res.ok) {
    if (statusEl) statusEl.textContent = `Feedback failed (${res.status})`;
    return;
  }
  const rec = await res.json();
  if (statusEl) {
    statusEl.textContent =
      rating === "down" && rec.candidate_case
        ? `Saved failure as candidate case ${rec.candidate_case.case_id}`
        : "Thanks! Feedback saved.";
  }
}

document.getElementById("thumb-up-btn")?.addEventListener("click", () => submitFeedback("up"));
document.getElementById("thumb-down-btn")?.addEventListener("click", () => submitFeedback("down"));
document.getElementById("run-query-btn").addEventListener("click", runQuery);
document.getElementById("new-chat-btn")?.addEventListener("click", resetChat);
document.getElementById("clear-cache-btn").addEventListener("click", clearCache);
document.getElementById("run-eval-btn").addEventListener("click", runEvaluation);
document.getElementById("run-tune-btn")?.addEventListener("click", runTuning);
document.getElementById("drilldown-strategy-select").addEventListener("change", (e) => renderCaseDrilldown(e.target.value));

document.getElementById("ingest-file-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = document.getElementById("file-input").files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  const res = await apiFetch("/api/ingest", { method: "POST", body: fd });
  const data = await res.json();
  document.getElementById("ingest-status").textContent = res.ok
    ? `Indexed ${data.chunks_added} new chunks (total: ${data.total_chunks}).`
    : `Error (${res.status}): ${data.detail || "Upload failed"}`;
  if (res.ok) {
    loadCorpus();
    loadHealth();
  }
});

document.getElementById("ingest-text-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const rawText = document.getElementById("raw-text-input").value.trim();
  const title = document.getElementById("raw-title-input").value.trim();
  if (!rawText) return;
  const fd = new FormData();
  fd.append("title", title || "Custom Runbook");
  fd.append("raw_text", rawText);
  const res = await apiFetch("/api/ingest", { method: "POST", body: fd });
  const data = await res.json();
  document.getElementById("ingest-status").textContent = res.ok
    ? `Indexed ${data.chunks_added} new chunks (total: ${data.total_chunks}).`
    : `Error (${res.status}): ${data.detail || "Ingestion failed"}`;
  if (res.ok) {
    document.getElementById("raw-text-input").value = "";
    loadCorpus();
    loadHealth();
  }
});

// Initial bootstrap
loadHealth();
loadLatestEval();
loadTuningResults();
loadCorpus();
