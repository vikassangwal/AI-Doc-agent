(() => {
  'use strict';

  const state = {
    currentDoc: null,
    currentChunks: [],
    currentEntities: null,
    currentProbe: null,
    checkpoints: [],
    history: [],
    engines: [],
    samples: [],
    activeTab: 'preview',
    branding: {
      app_name: 'DocForge AI',
      author_name: 'Vikas Sangwal',
      tagline: 'Unified AI Document Intelligence Studio',
    },
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function toast(message) {
    const container = $('#toast-container');
    const el = document.createElement('div');
    el.className = 'toast';
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
      el.style.opacity = '0';
      el.style.transition = 'opacity 0.25s ease';
      setTimeout(() => el.remove(), 260);
    }, 2600);
  }

  function escapeHtml(str) {
    return String(str ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  // Lightweight safe Markdown → HTML renderer
  function renderMarkdown(md) {
    if (!md) return '<p><em>Empty document</em></p>';
    const lines = md.split(/\r?\n/);
    let html = '';
    let inCode = false;
    let inList = false;
    let inTable = false;
    let tableRows = [];

    const flushList = () => {
      if (inList) { html += '</ul>'; inList = false; }
    };
    const flushTable = () => {
      if (!inTable) return;
      inTable = false;
      if (tableRows.length === 0) return;
      const clean = (r) => r.replace(/^\||\|$/g, '').split('|').map((c) => c.trim());
      const headers = clean(tableRows[0]);
      const bodyStart = tableRows.length > 1 && /^[\s|:-]+$/.test(tableRows[1]) ? 2 : 1;
      html += '<table><thead><tr>' + headers.map((h) => `<th>${inlineMd(h)}</th>`).join('') + '</tr></thead><tbody>';
      for (let i = bodyStart; i < tableRows.length; i++) {
        const cols = clean(tableRows[i]);
        html += '<tr>' + cols.map((c) => `<td>${inlineMd(c)}</td>`).join('') + '</tr>';
      }
      html += '</tbody></table>';
      tableRows = [];
    };
    const inlineMd = (text) =>
      escapeHtml(text)
        .replace(/`([^`]+)`/g, '<code>$1</code>')
        .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
        .replace(/\*([^*]+)\*/g, '<em>$1</em>')
        .replace(/\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');

    for (const raw of lines) {
      const line = raw.trimEnd();
      if (line.trim().startsWith('```')) {
        flushList(); flushTable();
        if (!inCode) { html += '<pre><code>'; inCode = true; }
        else { html += '</code></pre>'; inCode = false; }
        continue;
      }
      if (inCode) {
        html += escapeHtml(raw) + '\n';
        continue;
      }
      if (/^\|.*\|$/.test(line.trim())) {
        flushList();
        inTable = true;
        tableRows.push(line.trim());
        continue;
      }
      flushTable();
      if (!line.trim()) {
        flushList();
        continue;
      }
      const heading = line.match(/^(#{1,6})\s+(.*)$/);
      if (heading) {
        flushList();
        const lvl = heading[1].length;
        html += `<h${lvl}>${inlineMd(heading[2])}</h${lvl}>`;
        continue;
      }
      if (/^>\s+/.test(line)) {
        flushList();
        html += `<blockquote>${inlineMd(line.replace(/^>\s+/, ''))}</blockquote>`;
        continue;
      }
      if (/^[-*+]\s+/.test(line.trim()) || /^\d+\.\s+/.test(line.trim())) {
        if (!inList) { html += '<ul>'; inList = true; }
        html += `<li>${inlineMd(line.trim().replace(/^([-*+]|\d+\.)\s+/, ''))}</li>`;
        continue;
      }
      flushList();
      if (/^---+$/.test(line.trim())) {
        html += '<hr />';
        continue;
      }
      html += `<p>${inlineMd(line)}</p>`;
    }
    flushList(); flushTable();
    if (inCode) html += '</code></pre>';
    return html;
  }

  async function api(path, options = {}) {
    const res = await fetch(path, options);
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const data = await res.json();
        detail = data.detail || detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return res;
  }

  function applyBranding(cfg) {
    state.branding = { ...state.branding, ...cfg };
    $('#brand-name').textContent = state.branding.app_name;
    $('#brand-author').textContent = `by ${state.branding.author_name}`;
    $('#page-subtitle').textContent = state.branding.tagline;
    document.title = `${state.branding.app_name} — ${state.branding.tagline}`;
    $('#cfg-app-name').value = state.branding.app_name;
    $('#cfg-author-name').value = state.branding.author_name;
    $('#cfg-tagline').value = state.branding.tagline;
  }

  function switchView(viewId) {
    $$('.nav-item').forEach((b) => b.classList.toggle('active', b.dataset.view === viewId));
    $$('.view').forEach((v) => v.classList.toggle('active', v.id === `view-${viewId}`));
    const titles = {
      studio: 'Document Processing Studio',
      agent: 'Agent Probe Lab',
      search: 'Hybrid RAG Search & Q&A',
      compare: 'Document Compare & Diff',
      engines: 'Pluggable Engines Hub',
      history: 'Processed Document Library',
    };
    $('#page-title').textContent = titles[viewId] || 'Studio';
    $('#sidebar').classList.remove('open');
    if (viewId === 'compare') refreshCompareSelects();
    if (viewId === 'history') renderHistory();
    if (viewId === 'agent') loadCheckpoints();
  }

  function switchTab(tabId) {
    state.activeTab = tabId;
    $$('.tab').forEach((t) => t.classList.toggle('active', t.dataset.tab === tabId));
    $$('.tab-panel').forEach((p) => p.classList.toggle('active', p.id === `panel-${tabId}`));
  }

  function showProgress(text) {
    $('#progress-text').textContent = text;
    $('#progress-banner').classList.remove('hidden');
  }

  function hideProgress() {
    $('#progress-banner').classList.add('hidden');
  }

  function getOptions() {
    return {
      engine: $('#opt-engine').value,
      language: $('#opt-language').value,
      ocr_enabled: $('#opt-ocr').checked,
      extract_tables: $('#opt-tables').checked,
      extract_formulas: $('#opt-formulas').checked,
      preserve_layout: $('#opt-layout').checked,
      chunk_size: parseInt($('#chunk-size').value, 10) || 180,
      chunk_overlap: parseInt($('#chunk-overlap').value, 10) || 30,
      chunk_strategy: $('#chunk-strategy').value || 'semantic',
    };
  }

  function renderActiveDocument(payload) {
    const { document: doc, chunks = [], entities = null, probe = null } = payload;
    state.currentDoc = doc;
    state.currentChunks = chunks;
    state.currentEntities = entities;
    state.currentProbe = probe;

    $('#studio-empty').classList.add('hidden');
    $('#inspector-content').classList.remove('hidden');
    $('#metrics-strip').classList.remove('hidden');

    $('#m-filename').textContent = doc.metadata.filename;
    $('#m-filename').title = doc.metadata.filename;
    $('#m-engine').textContent = doc.metadata.engine_used;
    $('#m-pages').textContent = doc.metadata.page_count;
    $('#m-words').textContent = doc.metadata.word_count.toLocaleString();
    $('#m-tables').textContent = doc.tables.length;
    $('#m-chunks').textContent = chunks.length;
    $('#m-latency').textContent = `${Math.round(doc.metadata.processing_time_ms)} ms`;

    $('#count-tables').textContent = doc.tables.length;
    $('#count-chunks').textContent = chunks.length;

    const warnBox = $('#warnings-box');
    if (doc.warnings && doc.warnings.length > 0) {
      warnBox.innerHTML = doc.warnings.map((w) => `<div>• ${escapeHtml(w)}</div>`).join('');
      warnBox.classList.remove('hidden');
    } else {
      warnBox.classList.add('hidden');
    }

    // Preview & Markdown & JSON
    $('#preview-render').innerHTML = renderMarkdown(doc.markdown);
    $('#markdown-view').textContent = doc.markdown || '';
    $('#json-view').textContent = JSON.stringify(doc, null, 2);

    // Tables
    const tablesEl = $('#tables-view');
    if (!doc.tables.length) {
      tablesEl.innerHTML = '<p style="color:var(--text-muted)">No structured tables detected in this document.</p>';
    } else {
      tablesEl.innerHTML = doc.tables.map((t, idx) => {
        const heads = (t.headers && t.headers.length)
          ? `<thead><tr>${t.headers.map((h) => `<th>${escapeHtml(h)}</th>`).join('')}</tr></thead>`
          : '';
        const rows = (t.rows || []).map((r) => `<tr>${r.map((c) => `<td>${escapeHtml(c)}</td>`).join('')}</tr>`).join('');
        return `<div class="entity-box" style="margin-bottom:14px">
          <h3>Table ${idx + 1}${t.caption ? ` — ${escapeHtml(t.caption)}` : ''} <span class="badge badge-optional">Page ${t.page}</span></h3>
          <div style="overflow-x:auto"><table class="data-table">${heads}<tbody>${rows}</tbody></table></div>
        </div>`;
      }).join('');
    }

    // Chunks
    renderChunks(chunks);

    // Entities & Probe
    renderEntities(entities);
    renderProbe(probe);

    // Blocks
    const blocksEl = $('#blocks-view');
    blocksEl.innerHTML = (doc.blocks || []).map((b) => `
      <div class="block-item">
        <span class="block-type">${escapeHtml(b.type)}</span>
        <div>${escapeHtml(b.text)}</div>
        <span class="block-page">p.${b.page}</span>
      </div>
    `).join('') || '<p style="color:var(--text-muted)">No structural blocks found.</p>';
  }

  function renderChunks(chunks) {
    $('#count-chunks').textContent = chunks.length;
    $('#m-chunks').textContent = chunks.length;
    const el = $('#chunks-view');
    if (!chunks.length) {
      el.innerHTML = '<p style="color:var(--text-muted)">No chunks generated.</p>';
      return;
    }
    el.innerHTML = chunks.map((c) => `
      <div class="chunk-card">
        <div class="chunk-head">
          <span class="chunk-id">#${c.index + 1} · ${escapeHtml(c.strategy)}</span>
          <span>${c.word_count} words · ~${c.token_estimate} tok · p.${c.page}</span>
        </div>
        ${c.heading ? `<div style="font-size:12px;font-weight:600;color:var(--text-secondary)">${escapeHtml(c.heading)}</div>` : ''}
        <div class="chunk-body">${escapeHtml(c.text)}</div>
      </div>
    `).join('');
  }

  function renderEntities(ent) {
    const el = $('#entities-view');
    if (!ent) {
      el.innerHTML = '<p style="color:var(--text-muted)">No extracted entities.</p>';
      return;
    }
    const kvEntries = Object.entries(ent.key_values || {});
    const entityEntries = Object.entries(ent.entities || {}).filter(([, vals]) => vals && vals.length);

    let html = `
      <div class="entity-box">
        <h3>Detected Type &amp; Summary</h3>
        <div style="margin-bottom:8px">
          <span class="badge badge-ready">${escapeHtml(ent.doc_type_detected.toUpperCase())}</span>
          <span class="badge badge-license" style="margin-left:6px">Confidence ${Math.round((ent.confidence || 0) * 100)}%</span>
        </div>
        <p style="margin:0;font-size:13px;color:var(--text-secondary)">${escapeHtml(ent.summary || 'No summary available.')}</p>
      </div>
    `;

    if (kvEntries.length) {
      html += `<div class="entity-box"><h3>Key-Value Fields</h3><div class="kv-list">` +
        kvEntries.slice(0, 24).map(([k, v]) => `<div class="kv-row"><span class="kv-key">${escapeHtml(k)}</span><span class="kv-val">${escapeHtml(v)}</span></div>`).join('') +
        `</div></div>`;
    }

    for (const [group, vals] of entityEntries) {
      const label = group.replace(/_/g, ' ').replace(/\b\w/g, (m) => m.toUpperCase());
      html += `<div class="entity-box"><h3>${escapeHtml(label)} (${vals.length})</h3><div class="chip-list">` +
        vals.slice(0, 25).map((v) => `<span class="chip">${escapeHtml(v)}</span>`).join('') +
        `</div></div>`;
    }

    if (ent.line_items && ent.line_items.length) {
      const cols = Object.keys(ent.line_items[0]);
      html += `<div class="entity-box" style="grid-column:1 / -1"><h3>Extracted Line Items (${ent.line_items.length})</h3>
        <div style="overflow-x:auto"><table class="data-table">
          <thead><tr>${cols.map((c) => `<th>${escapeHtml(c)}</th>`).join('')}</tr></thead>
          <tbody>${ent.line_items.map((item) => `<tr>${cols.map((c) => `<td>${escapeHtml(item[c])}</td>`).join('')}</tr>`).join('')}</tbody>
        </table></div>
      </div>`;
    }

    el.innerHTML = html;
  }

  function renderProbe(probe) {
    const badge = $('#count-probe');
    const el = $('#probe-view');
    if (!probe) {
      badge.textContent = '—';
      el.innerHTML = '<p style="color:var(--text-muted)">No probe report available yet.</p>';
      return;
    }
    const score = probe.overall_score ?? 0;
    const pii = probe.pii || {};
    const q = probe.quality || {};
    const r = probe.risk || {};
    badge.textContent = `${score}`;

    const lang = q.language_breakdown || {};
    const piiFindings = pii.findings || [];
    const riskFlags = r.flags || [];

    let html = `
      <div class="entity-box">
        <h3>Overall Probe Score</h3>
        <div class="probe-score-big">${score}<span style="font-size:15px;color:var(--text-muted);font-weight:500"> / 100</span></div>
        <div class="score-pills" style="margin:8px 0">
          <span class="badge badge-ready">Grade ${escapeHtml(q.grade || '—')}</span>
          <span class="badge ${pii.risk_level === 'high' ? 'diff-del' : 'badge-license'}">PII: ${escapeHtml((pii.risk_level || 'low').toUpperCase())} (${pii.total_findings || 0})</span>
          <span class="badge ${r.risk_level === 'high' ? 'diff-del' : 'badge-optional'}">Risk: ${escapeHtml((r.risk_level || 'low').toUpperCase())}</span>
        </div>
        <p style="margin:0;font-size:12.5px;color:var(--text-secondary)">${escapeHtml(probe.summary || '')}</p>
      </div>
      <div class="entity-box">
        <h3>Quality &amp; Language Breakdown</h3>
        <div class="kv-list">
          <div class="kv-row"><span class="kv-key">Quality Score</span><span class="kv-val">${q.quality_score ?? 0} / 100</span></div>
          <div class="kv-row"><span class="kv-key">Latin / English</span><span class="kv-val">${lang.latin_pct ?? 0}%</span></div>
          <div class="kv-row"><span class="kv-key">Devanagari / Hindi</span><span class="kv-val">${lang.devanagari_pct ?? 0}%</span></div>
          <div class="kv-row"><span class="kv-key">Duplicate Line Ratio</span><span class="kv-val">${Math.round((q.duplicate_line_ratio || 0) * 100)}%</span></div>
          <div class="kv-row"><span class="kv-key">Headings / Tables / Formulas</span><span class="kv-val">${q.heading_count || 0} / ${q.table_count || 0} / ${q.formula_count || 0}</span></div>
        </div>
      </div>
    `;

    if (r.math_check) {
      const m = r.math_check;
      html += `<div class="entity-box">
        <h3>Invoice Math Verification</h3>
        <div class="kv-list">
          <div class="kv-row"><span class="kv-key">Status</span><span class="kv-val" style="color:${m.math_verified ? 'var(--success)' : 'var(--danger)'}">${m.math_verified ? 'VERIFIED ✓' : 'MISMATCH ⚠'}</span></div>
          <div class="kv-row"><span class="kv-key">Subtotal</span><span class="kv-val">${escapeHtml(m.subtotal)}</span></div>
          <div class="kv-row"><span class="kv-key">Tax Total</span><span class="kv-val">${escapeHtml(m.tax)}</span></div>
          <div class="kv-row"><span class="kv-key">Grand Total</span><span class="kv-val">${escapeHtml(m.grand_total)}</span></div>
          <div class="kv-row"><span class="kv-key">Discrepancy</span><span class="kv-val">${escapeHtml(m.discrepancy)}</span></div>
        </div>
      </div>`;
    }

    if (r.clause_check) {
      const c = r.clause_check;
      html += `<div class="entity-box">
        <h3>Contract Clause Audit (${c.coverage_pct ?? 0}%)</h3>
        <div style="font-size:12px;color:var(--text-muted);margin-bottom:6px">Present:</div>
        <div class="chip-list" style="margin-bottom:10px">${(c.present_clauses || []).map((x) => `<span class="badge badge-ready">${escapeHtml(x)}</span>`).join('') || '—'}</div>
        <div style="font-size:12px;color:var(--text-muted);margin-bottom:6px">Missing:</div>
        <div class="chip-list">${(c.missing_clauses || []).map((x) => `<span class="badge diff-del">${escapeHtml(x)}</span>`).join('') || '<span class="badge badge-ready">None</span>'}</div>
      </div>`;
    }

    html += `<div class="entity-box" style="grid-column:1 / -1">
      <h3>Risk &amp; Anomaly Flags (${riskFlags.length})</h3>
      ${riskFlags.length ? riskFlags.map((f) => `<div class="flag-row flag-${escapeHtml(f.severity || 'low')}"><strong>${escapeHtml((f.severity || 'low').toUpperCase())}</strong> · ${escapeHtml(f.code || '')}: ${escapeHtml(f.message || '')}</div>`).join('') : '<p style="margin:0;color:var(--success);font-size:13px">No risk flags detected.</p>'}
    </div>`;

    html += `<div class="entity-box" style="grid-column:1 / -1">
      <h3>PII &amp; Secret Redaction Probe (${piiFindings.length} findings)</h3>
      ${piiFindings.length ? `<div class="chip-list" style="margin-bottom:12px">${piiFindings.slice(0, 20).map((f) => `<span class="chip">[${escapeHtml(f.type)}] ${escapeHtml(f.masked_value)}</span>`).join('')}</div>` : '<p style="margin:0 0 8px;color:var(--success);font-size:13px">No sensitive PII detected.</p>'}
      ${pii.redacted_preview ? `<pre class="code-view" style="max-height:220px">${escapeHtml(pii.redacted_preview)}</pre>` : ''}
    </div>`;

    el.innerHTML = html;
  }

  function renderAgentRun(run) {
    const out = $('#agent-output');
    out.classList.remove('hidden');
    const route = run.supervisor_route || {};
    const ctx = run.context_stats || {};
    const trace = run.trace || [];
    const citations = run.citations || [];
    const utilPct = Math.min(100, Math.round(ctx.utilization_pct || 0));

    out.innerHTML = `
      <div class="card">
        <div class="row-between" style="margin-bottom:12px">
          <div>
            <h2 style="margin:0;font-family:var(--font-display);font-size:17px">Grounded Agent Answer</h2>
            <p style="margin:2px 0 0;font-size:12px;color:var(--text-muted)">Run ID: <code>${escapeHtml(run.run_id || '—')}</code> · ${Math.round(run.duration_ms || 0)} ms · Checkpointed in SQLite ✓</p>
          </div>
          <div class="score-pills">
            <span class="badge badge-ready">${escapeHtml(route.agent_role || 'rag_qa_analyst')}</span>
            <span class="badge badge-license">Temp ${escapeHtml(run.config?.temperature ?? 0.2)}</span>
          </div>
        </div>
        <article class="doc-preview">${renderMarkdown(run.answer || '')}</article>
        ${citations.length ? `<div style="margin-top:14px;padding-top:12px;border-top:1px solid var(--border)">
          <div style="font-size:12px;font-weight:600;color:var(--text-muted);margin-bottom:6px">Sources Cited (${citations.length}):</div>
          <div class="chip-list">${citations.map((c) => `<span class="chip">[${c.index}] ${escapeHtml(c.filename)} p.${c.page}</span>`).join('')}</div>
        </div>` : ''}
      </div>

      <div class="card">
        <div class="row-between" style="margin-bottom:10px">
          <h3 style="margin:0;font-size:14.5px">Execution Trace (Supervisor → Planner → Tool Calls)</h3>
          <span style="font-size:12px;color:var(--text-muted)">Context Window: ${ctx.used_tokens || 0} / ${ctx.max_tokens || run.config?.max_context_tokens || 1200} tokens (${utilPct}%)</span>
        </div>
        <div class="ctx-bar" style="margin-bottom:14px"><div class="ctx-bar-fill" style="width:${utilPct}%"></div></div>
        <div class="trace-list">
          ${trace.map((t, i) => `
            <div class="trace-step">
              <div class="trace-num">${i + 1}</div>
              <div>
                <strong>${escapeHtml(t.tool)}</strong> <span class="badge ${t.status === 'ok' ? 'badge-ready' : 'diff-del'}">${escapeHtml(t.status || 'ok')}</span>
                <div style="color:var(--text-secondary);margin-top:3px">${escapeHtml(t.summary || '')}</div>
              </div>
              <span style="font-family:var(--font-mono);font-size:11.5px;color:var(--text-muted)">${Math.round(t.duration_ms || 0)} ms</span>
            </div>
          `).join('')}
        </div>
      </div>
    `;
  }

  async function loadCheckpoints() {
    try {
      const res = await api('/api/agent/checkpoints');
      const data = await res.json();
      state.checkpoints = data.runs || [];
      $('#checkpoints-count').textContent = state.checkpoints.length;
      const el = $('#checkpoints-list');
      if (!state.checkpoints.length) {
        el.innerHTML = '<p style="color:var(--text-muted)">No checkpointed runs yet. Execute an Agent Probe above!</p>';
        return;
      }
      el.innerHTML = state.checkpoints.map((r) => `
        <div class="history-row">
          <div class="history-info">
            <strong>${escapeHtml(r.query)}</strong>
            <span>Route: ${escapeHtml(r.supervisor_route?.agent_role || '—')} · ${Math.round(r.duration_ms || 0)} ms · ID: ${escapeHtml(r.run_id)}</span>
          </div>
          <button class="btn btn-secondary btn-sm" data-open-run="${escapeHtml(r.run_id)}">Replay</button>
        </div>
      `).join('');
      $$('[data-open-run]').forEach((btn) => {
        btn.addEventListener('click', async () => {
          const rRes = await api(`/api/agent/checkpoints/${encodeURIComponent(btn.dataset.openRun)}`);
          renderAgentRun(await rRes.json());
          toast('Checkpointed run replayed');
        });
      });
    } catch (_) {}
  }

  async function processFiles(files) {
    if (!files || !files.length) return;
    const opts = getOptions();
    showProgress(`Processing ${files.length} document${files.length > 1 ? 's' : ''} with ${opts.engine} router...`);
    try {
      for (const file of files) {
        const fd = new FormData();
        fd.append('file', file);
        fd.append('options_json', JSON.stringify(opts));
        const res = await api('/api/process', { method: 'POST', body: fd });
        const payload = await res.json();
        renderActiveDocument(payload);
        await loadHistory();
      }
      toast(`Processed ${files.length} document${files.length > 1 ? 's' : ''} successfully`);
    } catch (err) {
      toast(`Error: ${err.message}`);
    } finally {
      hideProgress();
    }
  }

  async function processSample(filename, switchToStudio = true) {
    const opts = getOptions();
    showProgress(`Loading & processing ${filename}...`);
    try {
      const res = await api(`/api/samples/${encodeURIComponent(filename)}/process`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(opts),
      });
      const payload = await res.json();
      if (switchToStudio) switchView('studio');
      renderActiveDocument(payload);
      await loadHistory();
      toast(`Loaded ${filename}`);
      return payload;
    } catch (err) {
      toast(`Error: ${err.message}`);
      return null;
    } finally {
      hideProgress();
    }
  }

  async function loadEngines() {
    const res = await api('/api/engines');
    const data = await res.json();
    state.engines = data.engines || [];
    $('#engines-count').textContent = state.engines.length;

    const select = $('#opt-engine');
    select.innerHTML = '<option value="auto">Auto-Route (Best)</option>' +
      state.engines.map((e) => `<option value="${escapeHtml(e.id)}">${escapeHtml(e.name)} ${e.available ? '✓' : '(install)'}</option>`).join('');

    $('#engines-grid').innerHTML = state.engines.map((e) => `
      <div class="engine-card">
        <div class="engine-top">
          <div>
            <h3 class="engine-name">${escapeHtml(e.name)}</h3>
            <a class="engine-repo" href="${escapeHtml(e.repo_url)}" target="_blank" rel="noopener">${escapeHtml(e.repo || e.id)}</a>
          </div>
          <span class="badge ${e.available ? 'badge-ready' : 'badge-optional'}">${e.available ? 'Active' : 'Optional'}</span>
        </div>
        <p style="margin:0;font-size:13px;color:var(--text-secondary)">${escapeHtml(e.description)}</p>
        <div class="chip-list">
          <span class="badge badge-license">${escapeHtml(e.license)}</span>
          ${e.requires_gpu ? '<span class="badge badge-optional">GPU Recommended</span>' : '<span class="badge badge-ready">CPU Friendly</span>'}
        </div>
        <div style="font-size:11.5px;color:var(--text-muted)">${escapeHtml(e.license_note)}</div>
        ${e.install_command ? `<div class="install-cmd"><code>${escapeHtml(e.install_command)}</code><button class="btn btn-secondary btn-sm" data-copy="${escapeHtml(e.install_command)}">Copy</button></div>` : ''}
      </div>
    `).join('');

    $$('[data-copy]').forEach((btn) => {
      btn.addEventListener('click', () => {
        navigator.clipboard.writeText(btn.dataset.copy);
        toast('Command copied to clipboard');
      });
    });
  }

  async function loadSamples() {
    const res = await api('/api/samples');
    const data = await res.json();
    state.samples = data.samples || [];
    $('#samples-list').innerHTML = state.samples.map((s) =>
      `<button class="sample-chip" data-sample="${escapeHtml(s.filename)}">${escapeHtml(s.label)}</button>`
    ).join('');
    $$('.sample-chip').forEach((btn) => {
      btn.addEventListener('click', () => processSample(btn.dataset.sample));
    });
  }

  async function loadHistory() {
    const res = await api('/api/history');
    const data = await res.json();
    state.history = data.documents || [];
    $('#history-count').textContent = state.history.length;
    refreshCompareSelects();
  }

  function renderHistory() {
    const el = $('#history-list');
    if (!state.history.length) {
      el.innerHTML = '<p style="color:var(--text-muted)">No documents processed yet. Upload a file or click a sample in Studio.</p>';
      return;
    }
    el.innerHTML = state.history.map((d) => `
      <div class="history-row">
        <div class="history-info">
          <strong>${escapeHtml(d.filename)}</strong>
          <span>Engine: ${escapeHtml(d.engine_used)} · ${d.page_count}p · ${d.word_count} words · ${d.chunk_count} chunks · ${d.table_count} tables</span>
        </div>
        <button class="btn btn-secondary btn-sm" data-open-doc="${escapeHtml(d.doc_id)}">Inspect</button>
      </div>
    `).join('');
    $$('[data-open-doc]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const res = await api(`/api/history/${btn.dataset.openDoc}`);
        const payload = await res.json();
        switchView('studio');
        renderActiveDocument(payload);
      });
    });
  }

  function refreshCompareSelects() {
    const opts = state.history.map((d) => `<option value="${escapeHtml(d.doc_id)}">${escapeHtml(d.filename)} (${escapeHtml(d.doc_id)})</option>`).join('');
    $('#compare-a').innerHTML = opts || '<option value="">Process 2+ documents first</option>';
    $('#compare-b').innerHTML = opts || '<option value="">Process 2+ documents first</option>';
    if (state.history.length >= 2) {
      $('#compare-a').selectedIndex = 0;
      $('#compare-b').selectedIndex = 1;
    }
  }

  async function runCompare(docAId, docBId) {
    if (!docAId || !docBId) {
      toast('Select two documents to compare');
      return;
    }
    const res = await api('/api/compare', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ doc_id_a: docAId, doc_id_b: docBId }),
    });
    const diff = await res.json();
    const simPct = Math.round((diff.similarity_ratio || 0) * 100);

    const added = diff.lines ? diff.lines.added : (diff.added_lines || 0);
    const removed = diff.lines ? diff.lines.removed : (diff.removed_lines || 0);
    const wordDelta = diff.words ? diff.words.delta : (diff.word_count_delta || 0);

    let html = `
      <div class="diff-summary">
        <span class="diff-stat">Similarity: ${simPct}%</span>
        <span class="diff-stat" style="color:var(--success)">+ ${added} added</span>
        <span class="diff-stat" style="color:var(--danger)">− ${removed} removed</span>
        <span class="diff-stat">Word Δ: ${wordDelta >= 0 ? '+' : ''}${wordDelta}</span>
      </div>
      <div class="diff-table">
    `;
    for (const h of (diff.hunks || []).slice(0, 120)) {
      const kind = h.tag || h.type || 'equal';
      const aText = Array.isArray(h.a_lines) ? h.a_lines.join('\n') : (h.a_text || '');
      const bText = Array.isArray(h.b_lines) ? h.b_lines.join('\n') : (h.b_text || '');
      const clsA = kind === 'delete' || kind === 'replace' ? 'diff-del' : 'diff-eq';
      const clsB = kind === 'insert' || kind === 'replace' ? 'diff-add' : 'diff-eq';
      html += `<div class="diff-line">
        <div class="diff-cell ${clsA}">${escapeHtml(aText)}</div>
        <div class="diff-cell ${clsB}">${escapeHtml(bText)}</div>
      </div>`;
    }
    html += '</div>';
    $('#compare-result').innerHTML = html;
  }

  // Event bindings
  function initEvents() {
    $$('.nav-item').forEach((btn) => btn.addEventListener('click', () => switchView(btn.dataset.view)));
    $$('.tab').forEach((btn) => btn.addEventListener('click', () => switchTab(btn.dataset.tab)));
    $('#mobile-menu-btn').addEventListener('click', () => $('#sidebar').classList.toggle('open'));

    // Theme toggle
    const savedTheme = localStorage.getItem('docforge-theme');
    if (savedTheme) document.documentElement.setAttribute('data-theme', savedTheme);
    $('#btn-theme-toggle').addEventListener('click', () => {
      const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', next);
      localStorage.setItem('docforge-theme', next);
    });

    // Dropzone
    const dz = $('#dropzone');
    const fi = $('#file-input');
    dz.addEventListener('click', () => fi.click());
    dz.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') fi.click(); });
    fi.addEventListener('change', (e) => { processFiles(Array.from(e.target.files)); fi.value = ''; });
    dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('dragover'); });
    dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
    dz.addEventListener('drop', (e) => {
      e.preventDefault();
      dz.classList.remove('dragover');
      processFiles(Array.from(e.dataTransfer.files));
    });

    // Chunk sliders
    $('#chunk-size').addEventListener('input', (e) => { $('#chunk-size-val').textContent = e.target.value; });
    $('#chunk-overlap').addEventListener('input', (e) => { $('#chunk-overlap-val').textContent = e.target.value; });
    $('#btn-rechunk').addEventListener('click', async () => {
      if (!state.currentDoc) return;
      const res = await api('/api/chunk', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          doc_id: state.currentDoc.doc_id,
          chunk_size: parseInt($('#chunk-size').value, 10),
          chunk_overlap: parseInt($('#chunk-overlap').value, 10),
          strategy: $('#chunk-strategy').value,
        }),
      });
      const data = await res.json();
      state.currentChunks = data.chunks || [];
      renderChunks(state.currentChunks);
      toast(`Re-chunked into ${state.currentChunks.length} chunks`);
    });

    // Copy & Export
    $('#btn-copy-active').addEventListener('click', () => {
      if (!state.currentDoc) return;
      const text = state.activeTab === 'json'
        ? JSON.stringify(state.currentDoc, null, 2)
        : state.currentDoc.markdown;
      navigator.clipboard.writeText(text);
      toast('Copied to clipboard');
    });

    $('#btn-export-toggle').addEventListener('click', (e) => {
      e.stopPropagation();
      $('#export-menu').classList.toggle('hidden');
    });
    document.addEventListener('click', () => $('#export-menu').classList.add('hidden'));
    $$('[data-export]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        if (!state.currentDoc) return;
        const fmt = btn.dataset.export;
        window.location.href = `/api/export/${state.currentDoc.doc_id}/${fmt}`;
        toast(`Downloading ${fmt.toUpperCase()} export...`);
      });
    });

    // Hybrid RAG Search (BM25 + Vector RRF + Rerank)
    $('#search-form').addEventListener('submit', async (e) => {
      e.preventDefault();
      const q = $('#search-input').value.trim();
      if (!q) return;
      const res = await api('/api/rag/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q, top_k: 8, use_rerank: true, max_context_tokens: 1200 }),
      });
      const data = await res.json();
      const ctx = data.context || {};
      $('#search-meta').textContent = `Hybrid RRF + Rerank returned ${data.hits.length} hit(s) across ${data.stats.documents ?? 0} doc(s) · Context packed: ${ctx.used_tokens || 0}/${ctx.max_tokens || 1200} tokens (${Math.round(ctx.utilization_pct || 0)}%).`;
      $('#search-results').innerHTML = data.hits.length
        ? data.hits.map((h) => `
          <div class="search-hit">
            <div class="hit-top">
              <strong>${escapeHtml(h.filename)}${h.heading ? ` · ${escapeHtml(h.heading)}` : ''} <span style="color:var(--text-muted);font-weight:400">(p.${h.page})</span></strong>
              <div class="score-pills">
                ${h.bm25_rank ? `<span class="badge badge-optional">BM25 #${h.bm25_rank}</span>` : ''}
                ${h.vector_rank ? `<span class="badge badge-license">Vec #${h.vector_rank}</span>` : ''}
                <span class="score-badge">Rerank ${(h.rerank_score ?? h.rrf_score ?? 0).toFixed(3)}</span>
              </div>
            </div>
            <div style="font-size:13px;color:var(--text-secondary)">${escapeHtml(h.snippet || h.text || '')}</div>
          </div>
        `).join('')
        : '<p style="color:var(--text-muted)">No matches found. Process a document or load samples first.</p>';
    });

    // Agent Probe Lab controls
    $('#agent-temperature').addEventListener('input', (e) => { $('#agent-temp-val').textContent = e.target.value; });
    $('#agent-max-tokens').addEventListener('input', (e) => { $('#agent-ctx-val').textContent = e.target.value; });
    $$('.agent-quick').forEach((btn) => {
      btn.addEventListener('click', () => {
        $('#agent-query').value = btn.dataset.q;
        $('#agent-form').requestSubmit();
      });
    });
    $('#agent-form').addEventListener('submit', async (e) => {
      e.preventDefault();
      const query = $('#agent-query').value.trim();
      if (!query) return;
      const btn = $('#btn-agent-run');
      btn.disabled = true;
      btn.textContent = 'Running...';
      try {
        const res = await api('/api/agent/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            query,
            doc_id: state.currentDoc ? state.currentDoc.doc_id : null,
            config: {
              system_prompt: $('#agent-system-prompt').value,
              temperature: parseFloat($('#agent-temperature').value),
              max_context_tokens: parseInt($('#agent-max-tokens').value, 10),
              use_rerank: $('#agent-rerank').checked,
              use_supervisor: $('#agent-supervisor').checked,
              use_planner: $('#agent-planner').checked,
            },
          }),
        });
        const run = await res.json();
        renderAgentRun(run);
        await loadCheckpoints();
        toast(`Agent Probe completed (${Math.round(run.duration_ms || 0)} ms)`);
      } catch (err) {
        toast(`Agent error: ${err.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = 'Run Agent Probe';
      }
    });
    $('#btn-clear-checkpoints').addEventListener('click', async () => {
      await api('/api/agent/checkpoints', { method: 'DELETE' });
      await loadCheckpoints();
      toast('Checkpoints cleared');
    });

    // Compare
    $('#btn-run-compare').addEventListener('click', () => runCompare($('#compare-a').value, $('#compare-b').value));
    $('#btn-load-contract-diff').addEventListener('click', async () => {
      const a = await processSample('sample_contract_v1.md', false);
      const b = await processSample('sample_contract_v2.md', false);
      if (a && b) {
        refreshCompareSelects();
        $('#compare-a').value = a.document.doc_id;
        $('#compare-b').value = b.document.doc_id;
        await runCompare(a.document.doc_id, b.document.doc_id);
        toast('Contract v1 vs v2 diff loaded');
      }
    });

    // Clear history
    $('#btn-clear-history').addEventListener('click', async () => {
      await api('/api/history', { method: 'DELETE' });
      state.history = [];
      $('#history-count').textContent = '0';
      renderHistory();
      refreshCompareSelects();
      toast('Library cleared');
    });

    // Branding Modal
    $('#btn-open-branding').addEventListener('click', () => $('#branding-modal').classList.remove('hidden'));
    $('#btn-close-branding').addEventListener('click', () => $('#branding-modal').classList.add('hidden'));
    $('#btn-cancel-branding').addEventListener('click', () => $('#branding-modal').classList.add('hidden'));
    $('#branding-form').addEventListener('submit', async (e) => {
      e.preventDefault();
      const payload = {
        app_name: $('#cfg-app-name').value.trim(),
        author_name: $('#cfg-author-name').value.trim(),
        tagline: $('#cfg-tagline').value.trim(),
      };
      const res = await api('/api/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const updated = await res.json();
      applyBranding(updated);
      localStorage.setItem('docforge-branding', JSON.stringify(updated));
      $('#branding-modal').classList.add('hidden');
      toast('Branding updated across the studio!');
    });
  }

  async function boot() {
    initEvents();
    try {
      const cfgRes = await api('/api/config');
      const cfg = await cfgRes.json();
      const saved = localStorage.getItem('docforge-branding');
      applyBranding(saved ? { ...cfg, ...JSON.parse(saved) } : cfg);
      await Promise.all([loadEngines(), loadSamples(), loadHistory(), loadCheckpoints()]);
    } catch (err) {
      toast(`Startup error: ${err.message}`);
    }
  }

  boot();
})();
