const state = {
  latestReport: null,
};

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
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
    const payload = {
      query,
      strategy: document.getElementById("strategy-select").value,
      top_k: Number(document.getElementById("topk-input").value || 5),
      use_cache: document.getElementById("cache-checkbox").checked,
      expand_query: document.getElementById("expand-checkbox")?.checked ?? true,
      filters: docFilter ? { doc_id: docFilter } : null,
      min_score: minScoreRaw ? Number(minScoreRaw) : null,
    };
    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    renderQueryResult(data);
    loadHealth();
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Query";
  }
}

function renderQueryResult(data) {
  document.getElementById("query-results").classList.remove("hidden");
  document.getElementById("answer-text").textContent = data.answer;

  const cacheBadge = data.cache_hit
    ? `<span class="pill ok">CACHE HIT (sim ${data.cache_similarity})</span>`
    : `<span class="pill">CACHE MISS</span>`;
  const refusalBadge = data.insufficient_context
    ? `<span class="pill warn">INSUFFICIENT CONTEXT</span>`
    : "";
  const expandedBadge = data.expanded_query
    ? `<span class="pill accent" title="${esc(data.expanded_query)}">Expanded Query</span>`
    : "";

  document.getElementById("answer-badges").innerHTML = `
    <span class="pill accent">${esc(data.strategy)}</span>
    ${cacheBadge}
    ${refusalBadge}
    ${expandedBadge}
    <span class="pill">Model: ${esc(data.model_used)}</span>
  `;

  const validCitations = (data.citations || [])
    .map((c) => `<span class="citation-tag">[${esc(c)}]</span>`)
    .join("");
  const invalidCitations = (data.invalid_citations || []).length
    ? `<span class="pill fail" title="Citations not present in retrieved chunks">Ungrounded citations: ${esc(data.invalid_citations.join(", "))}</span>`
    : "";
  document.getElementById("citations-row").innerHTML = `${validCitations}${invalidCitations}`;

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
        <div class="chunk-card">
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
  await fetch("/api/cache", { method: "DELETE" });
  loadHealth();
}

async function loadLatestEval() {
  const emptyEl = document.getElementById("eval-empty");
  const contentEl = document.getElementById("eval-content");
  try {
    const res = await fetch("/api/eval/latest");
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
  btn.disabled = true;
  btn.textContent = "Running 4-Way Benchmark...";
  try {
    const res = await fetch("/api/eval/run", { method: "POST" });
    const report = await res.json();
    renderAblationReport(report);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Full Ablation Benchmark";
  }
}

function renderAblationReport(report) {
  state.latestReport = report;
  document.getElementById("eval-empty").classList.add("hidden");
  document.getElementById("eval-content").classList.remove("hidden");

  const gateEl = document.getElementById("gate-banner");
  if (report.gate_check) {
    gateEl.classList.remove("hidden", "passed", "failed");
    gateEl.classList.add(report.gate_check.passed ? "passed" : "failed");
    if (report.gate_check.passed) {
      gateEl.textContent = `CI Regression Gate PASSED for ${report.gate_check.checked_strategy} (${report.summaries[0]?.num_cases || 0} golden cases, ${report.embedding_backend} + ${report.reranker_backend}).`;
    } else {
      gateEl.textContent = `CI Regression Gate FAILED: ${report.gate_check.failures.join(" | ")}`;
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
    .map(
      (s) => `
      <tr>
        <td><code>${esc(s.strategy)}</code></td>
        <td>${s.recall_at_k.toFixed(3)}</td>
        <td>${s.mrr_at_k.toFixed(3)}</td>
        <td>${s.ndcg_at_k.toFixed(3)}</td>
        <td>${s.context_precision.toFixed(3)}</td>
        <td>${s.context_recall.toFixed(3)}</td>
        <td>${s.faithfulness.toFixed(3)}</td>
        <td>${s.answer_relevance.toFixed(3)}</td>
        <td>${s.p50_latency_ms.toFixed(1)}</td>
        <td>${s.p95_latency_ms.toFixed(1)}</td>
      </tr>`
    )
    .join("");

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
  const res = await fetch("/api/corpus");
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
      await fetch(`/api/corpus/${encodeURIComponent(docId)}`, { method: "DELETE" });
      loadCorpus();
      loadHealth();
    });
  });
}

document.getElementById("run-query-btn").addEventListener("click", runQuery);
document.getElementById("clear-cache-btn").addEventListener("click", clearCache);
document.getElementById("run-eval-btn").addEventListener("click", runEvaluation);
document.getElementById("drilldown-strategy-select").addEventListener("change", (e) => renderCaseDrilldown(e.target.value));

document.getElementById("ingest-file-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = document.getElementById("file-input").files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  const res = await fetch("/api/ingest", { method: "POST", body: fd });
  const data = await res.json();
  document.getElementById("ingest-status").textContent = `Indexed ${data.chunks_added} new chunks (total: ${data.total_chunks}).`;
  loadCorpus();
  loadHealth();
});

document.getElementById("ingest-text-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const rawText = document.getElementById("raw-text-input").value.trim();
  const title = document.getElementById("raw-title-input").value.trim();
  if (!rawText) return;
  const fd = new FormData();
  fd.append("title", title || "Custom Runbook");
  fd.append("raw_text", rawText);
  const res = await fetch("/api/ingest", { method: "POST", body: fd });
  const data = await res.json();
  document.getElementById("ingest-status").textContent = `Indexed ${data.chunks_added} new chunks (total: ${data.total_chunks}).`;
  document.getElementById("raw-text-input").value = "";
  loadCorpus();
  loadHealth();
});

// Initial bootstrap
loadHealth();
loadLatestEval();
loadCorpus();
