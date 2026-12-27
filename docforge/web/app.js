(() => {
  'use strict';

  const state = {
    currentDoc: null,
    currentChunks: [],
    currentEntities: null,
    history: [],
    engines: [],
    samples: [],
    activeTab: 'preview',
    branding: {
      app_name: 'DocForge AI',
      author_name: 'Your Name',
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
      search: 'Offline Search & Q&A',
      compare: 'Document Compare & Diff',
      engines: 'Pluggable Engines Hub',
      history: 'Processed Document Library',
    };
    $('#page-title').textContent = titles[viewId] || 'Studio';
    $('#sidebar').classList.remove('open');
    if (viewId === 'compare') refreshCompareSelects();
    if (viewId === 'history') renderHistory();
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
    const { document: doc, chunks = [], entities = null } = payload;
    state.currentDoc = doc;
    state.currentChunks = chunks;
    state.currentEntities = entities;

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

    // Entities
    renderEntities(entities);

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
    select.innerHTML = '<option value="auto">Auto-Route (Best Available)</option>' +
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

    // Search
    $('#search-form').addEventListener('submit', async (e) => {
      e.preventDefault();
      const q = $('#search-input').value.trim();
      if (!q) return;
      const res = await api(`/api/search?q=${encodeURIComponent(q)}&top_k=10`);
      const data = await res.json();
      $('#search-meta').textContent = `Found ${data.hits.length} result(s) across ${data.stats.documents} indexed document(s) (${data.stats.chunks} chunks).`;
      $('#search-results').innerHTML = data.hits.length
        ? data.hits.map((h) => `
          <div class="search-hit">
            <div class="hit-top">
              <strong>${escapeHtml(h.filename)}${h.heading ? ` · ${escapeHtml(h.heading)}` : ''} <span style="color:var(--text-muted);font-weight:400">(p.${h.page})</span></strong>
              <span class="score-badge">Score ${h.score.toFixed(2)}</span>
            </div>
            <div style="font-size:13px;color:var(--text-secondary)">${escapeHtml(h.snippet)}</div>
          </div>
        `).join('')
        : '<p style="color:var(--text-muted)">No matches found. Try processing more sample documents first.</p>';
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
      await Promise.all([loadEngines(), loadSamples(), loadHistory()]);
    } catch (err) {
      toast(`Startup error: ${err.message}`);
    }
  }

  boot();
})();
