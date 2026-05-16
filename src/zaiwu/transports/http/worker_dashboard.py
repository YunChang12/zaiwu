"""HTML renderer for the Zaiwu worker operations dashboard."""
from __future__ import annotations


def render_worker_dashboard(
    *,
    bootstrap_json: str,
    config_json: str,
    refresh_seconds: float,
    worker_run_root: str,
) -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Zaiwu Worker Observatory</title>
  <style>
    :root {{
      --bg: #f4efe6;
      --panel: rgba(255, 252, 247, 0.9);
      --panel-strong: #fffaf3;
      --ink: #1f1d1a;
      --muted: #655f56;
      --line: rgba(76, 56, 34, 0.14);
      --running: #1f8a70;
      --backoff: #c26d1a;
      --starting: #3567a5;
      --stopped: #8d7761;
      --orphaned: #a63d40;
      --failed: #7e2f52;
      --chip: #f1e5d3;
      --shadow: 0 24px 60px rgba(65, 44, 20, 0.12);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      min-height: 100vh;
      font-family: "Avenir Next", "Segoe UI", "Helvetica Neue", sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, rgba(214, 127, 55, 0.18), transparent 28rem),
        radial-gradient(circle at top right, rgba(31, 138, 112, 0.18), transparent 24rem),
        linear-gradient(180deg, #f4efe6 0%, #f8f4ee 100%);
    }}
    .shell {{
      max-width: 1480px;
      margin: 0 auto;
      padding: 28px 18px 48px;
    }}
    .hero {{
      display: grid;
      gap: 18px;
      padding: 28px;
      border: 1px solid var(--line);
      border-radius: 28px;
      background: linear-gradient(135deg, rgba(255, 250, 243, 0.95), rgba(243, 232, 214, 0.94));
      box-shadow: var(--shadow);
    }}
    .hero-top {{
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
      justify-content: space-between;
    }}
    .eyebrow {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 8px 12px;
      border-radius: 999px;
      background: rgba(31, 138, 112, 0.12);
      color: #165c4d;
      font-size: 13px;
      letter-spacing: 0.04em;
      text-transform: uppercase;
    }}
    h1 {{
      margin: 0;
      font-family: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Palatino, serif;
      font-size: clamp(34px, 4vw, 56px);
      line-height: 0.96;
      letter-spacing: -0.03em;
    }}
    .hero-copy {{
      max-width: 920px;
      color: var(--muted);
      font-size: 16px;
      line-height: 1.7;
    }}
    .toolbar, .pill-row, .chip-row, .action-row, .tab-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
    }}
    .toolbar {{
      justify-content: space-between;
    }}
    .pill, .chip {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 10px 14px;
      border-radius: 999px;
      background: var(--chip);
      color: var(--ink);
      font-size: 14px;
    }}
    .chip {{
      padding: 6px 10px;
      font-size: 12px;
    }}
    .summary-grid {{
      display: grid;
      gap: 14px;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    }}
    .summary-card {{
      padding: 16px;
      border-radius: 22px;
      background: var(--panel);
      border: 1px solid var(--line);
      backdrop-filter: blur(12px);
    }}
    .summary-card .label {{
      color: var(--muted);
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }}
    .summary-card .value {{
      margin-top: 8px;
      font-size: 30px;
      font-weight: 700;
      letter-spacing: -0.04em;
    }}
    .error {{
      display: none;
      padding: 14px 16px;
      border-radius: 18px;
      background: rgba(166, 61, 64, 0.1);
      color: #7d2f33;
      border: 1px solid rgba(166, 61, 64, 0.18);
    }}
    .workspace {{
      display: grid;
      grid-template-columns: 330px minmax(0, 1fr);
      gap: 18px;
      margin-top: 22px;
      min-height: 68vh;
    }}
    .nav-column, .detail-column {{
      min-height: 0;
      border: 1px solid var(--line);
      border-radius: 28px;
      background: rgba(255, 252, 247, 0.92);
      box-shadow: 0 16px 34px rgba(65, 44, 20, 0.08);
      overflow: hidden;
    }}
    .nav-column {{
      display: grid;
      grid-template-rows: auto auto minmax(0, 1fr);
    }}
    .nav-top {{
      padding: 20px 20px 14px;
      border-bottom: 1px solid var(--line);
      background: linear-gradient(180deg, rgba(247, 238, 226, 0.92), rgba(255, 252, 247, 0.86));
    }}
    .section-title {{
      font-family: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Palatino, serif;
      font-size: 26px;
      letter-spacing: -0.03em;
    }}
    .section-note {{
      margin-top: 6px;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.6;
    }}
    .nav-search-wrap {{
      padding: 16px 20px;
      border-bottom: 1px solid var(--line);
      background: rgba(251, 246, 239, 0.82);
    }}
    .nav-search {{
      width: 100%;
      border: 1px solid rgba(76, 56, 34, 0.16);
      border-radius: 16px;
      padding: 12px 14px;
      background: #fffdfa;
      color: var(--ink);
      font-size: 14px;
    }}
    .service-list {{
      overflow: auto;
      padding: 12px;
      display: grid;
      gap: 10px;
    }}
    .service-tab {{
      width: 100%;
      text-align: left;
      border: 1px solid rgba(76, 56, 34, 0.12);
      border-radius: 20px;
      padding: 14px;
      background: #fffaf3;
      cursor: pointer;
      transition: transform 0.14s ease, border-color 0.14s ease, box-shadow 0.14s ease;
    }}
    .service-tab:hover {{
      transform: translateY(-1px);
      border-color: rgba(53, 103, 165, 0.28);
    }}
    .service-tab.active {{
      background: linear-gradient(135deg, rgba(245, 229, 211, 0.94), rgba(255, 251, 244, 0.94));
      border-color: rgba(53, 103, 165, 0.28);
      box-shadow: 0 10px 20px rgba(65, 44, 20, 0.08);
    }}
    .service-tab-top {{
      display: flex;
      gap: 10px;
      align-items: flex-start;
      justify-content: space-between;
    }}
    .service-tab-name {{
      font-size: 16px;
      font-weight: 700;
      letter-spacing: -0.02em;
    }}
    .service-tab-meta {{
      margin-top: 5px;
      color: var(--muted);
      font-size: 12px;
    }}
    .service-tab-summary {{
      margin-top: 10px;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.55;
    }}
    .status {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-width: 92px;
      padding: 8px 12px;
      border-radius: 999px;
      color: white;
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }}
    .status.running {{ background: var(--running); }}
    .status.backoff {{ background: var(--backoff); }}
    .status.starting {{ background: var(--starting); }}
    .status.stopped {{ background: var(--stopped); }}
    .status.unstarted {{ background: #6d7b8a; }}
    .status.orphaned {{ background: var(--orphaned); }}
    .status.failed {{ background: var(--failed); }}
    .status.other {{ background: #555; }}
    .detail-column {{
      padding: 20px;
      overflow: auto;
    }}
    .detail-empty, .empty {{
      display: grid;
      place-items: center;
      padding: 24px;
      border-radius: 20px;
      border: 1px dashed rgba(76, 56, 34, 0.28);
      background: rgba(255, 251, 245, 0.86);
      color: var(--muted);
      text-align: center;
      font-size: 15px;
    }}
    .detail-shell {{
      display: grid;
      gap: 18px;
    }}
    .detail-hero {{
      display: grid;
      gap: 14px;
      padding: 22px;
      border-radius: 26px;
      border: 1px solid var(--line);
      background: linear-gradient(135deg, rgba(255, 251, 244, 0.96), rgba(242, 231, 214, 0.92));
    }}
    .detail-kicker {{
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }}
    .detail-title-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
      justify-content: space-between;
    }}
    .detail-title {{
      margin: 0;
      font-size: clamp(28px, 3vw, 42px);
      font-family: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Palatino, serif;
      letter-spacing: -0.04em;
    }}
    .detail-summary {{
      margin: 0;
      color: var(--muted);
      font-size: 15px;
      line-height: 1.7;
    }}
    .detail-quick-grid, .panel-grid {{
      display: grid;
      gap: 12px;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    }}
    .panel-grid {{
      gap: 16px;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    }}
    .info-card {{
      padding: 16px;
      border-radius: 20px;
      border: 1px solid var(--line);
      background: var(--panel);
    }}
    .info-card h3 {{
      margin: 0 0 12px;
      font-size: 14px;
      letter-spacing: 0.02em;
    }}
    .key-value, .stack-list {{
      display: grid;
      gap: 8px;
    }}
    .key-value-item, .stack-item {{
      padding: 10px 12px;
      border-radius: 14px;
      background: #f8f1e6;
    }}
    .key-value-label {{
      color: var(--muted);
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }}
    .key-value-value {{
      margin-top: 5px;
      word-break: break-word;
      font-size: 14px;
      font-weight: 600;
    }}
    .stack-title {{
      font-size: 14px;
      font-weight: 700;
      letter-spacing: -0.01em;
    }}
    .stack-meta {{
      margin-top: 5px;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.55;
    }}
    .tab-btn {{
      border: 0;
      border-radius: 999px;
      padding: 10px 14px;
      background: #eadbc6;
      color: #4b3724;
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 0.03em;
      cursor: pointer;
    }}
    .tab-btn.active {{
      background: #234c80;
      color: white;
    }}
    .tab-panel {{
      padding: 18px;
      border-radius: 22px;
      border: 1px solid var(--line);
      background: rgba(255, 251, 245, 0.84);
    }}
    .inline-note {{
      color: var(--muted);
      font-size: 14px;
      line-height: 1.65;
    }}
    .ordered-steps {{
      margin: 0;
      padding-left: 18px;
      color: var(--muted);
      line-height: 1.75;
    }}
    .toolbar-spread {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 12px;
    }}
    .action-btn {{
      border: 0;
      border-radius: 999px;
      padding: 10px 14px;
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 0.04em;
      cursor: pointer;
      transition: transform 0.15s ease, opacity 0.15s ease;
    }}
    .action-btn:hover {{ transform: translateY(-1px); }}
    .action-btn:disabled {{ opacity: 0.55; cursor: wait; transform: none; }}
    .action-btn.logs {{ background: #eadbc6; color: #4b3724; }}
    .action-btn.stop {{ background: rgba(166, 61, 64, 0.14); color: #7d2f33; }}
    .action-btn.restart {{ background: rgba(31, 138, 112, 0.15); color: #165c4d; }}
    .action-btn.start {{ background: rgba(53, 103, 165, 0.14); color: #234c80; }}
    .action-btn.config {{ background: rgba(89, 76, 153, 0.12); color: #483c7d; }}
    .action-note {{ min-height: 18px; color: var(--muted); font-size: 13px; }}
    .action-note.error-text {{ color: #7d2f33; }}
    .code-block, pre {{
      margin: 0;
      padding: 14px;
      border-radius: 16px;
      background: #f4ecdf;
      color: #40392f;
      font-size: 12px;
      line-height: 1.6;
      overflow: auto;
      white-space: pre-wrap;
      word-break: break-word;
    }}
    .config-editor {{
      width: 100%;
      min-height: 260px;
      resize: vertical;
      border: 1px solid rgba(76, 56, 34, 0.16);
      border-radius: 16px;
      padding: 14px;
      background: #fffdf9;
      color: var(--ink);
      font: 13px/1.55 "SFMono-Regular", "Menlo", "Consolas", monospace;
    }}
    .split-panel {{
      display: grid;
      gap: 16px;
      grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    }}
    .log-header {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 12px;
      color: var(--muted);
      font-size: 13px;
    }}
    @media (max-width: 1100px) {{
      .workspace {{ grid-template-columns: 1fr; }}
      .nav-column {{ min-height: 320px; }}
    }}
    @media (max-width: 760px) {{
      .shell {{ padding: 18px 12px 32px; }}
      .hero {{ padding: 20px; border-radius: 24px; }}
      .detail-column {{ padding: 14px; }}
      .split-panel {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <main class="shell">
    <section class="hero">
      <div class="hero-top">
        <span class="eyebrow">Zaiwu Observatory</span>
        <div class="pill-row">
          <span class="pill">Auto refresh <strong id="refresh-seconds">{refresh_seconds:.0f}s</strong></span>
          <span class="pill">Run root <strong id="run-root">{worker_run_root}</strong></span>
        </div>
      </div>
      <div>
        <h1>Worker Observatory</h1>
        <p class="hero-copy">
          左侧选择服务，右侧查看它的职责、模型、API / handler 用法、运行状态、控制按钮、日志与配置。
          这样就不用再在一堆平铺卡片里来回找信息，也更适合把服务当成长期运维对象来看。
        </p>
      </div>
      <div class="toolbar">
        <div class="pill-row" id="top-pills"></div>
        <div class="pill">Last update <strong id="last-updated">waiting</strong></div>
      </div>
      <div class="summary-grid" id="summary-grid"></div>
      <div class="error" id="error-banner"></div>
    </section>

    <section class="workspace">
      <aside class="nav-column">
        <div class="nav-top">
          <div class="section-title">Services</div>
          <div class="section-note" id="section-note">Loading current supervisor state…</div>
        </div>
        <div class="nav-search-wrap">
          <input class="nav-search" id="service-filter" type="search" placeholder="Search by name, tag, handler, summary">
        </div>
        <div class="service-list" id="service-list"></div>
      </aside>
      <section class="detail-column">
        <div id="detail-root" class="detail-empty">选择左侧一个服务来查看详情。</div>
      </section>
    </section>
  </main>

  <script id="zaiwu-worker-bootstrap" type="application/json">{bootstrap_json}</script>
  <script id="zaiwu-worker-config" type="application/json">{config_json}</script>
  <script>
    const bootstrap = JSON.parse(document.getElementById("zaiwu-worker-bootstrap").textContent);
    const appConfig = JSON.parse(document.getElementById("zaiwu-worker-config").textContent);
    const summaryGrid = document.getElementById("summary-grid");
    const topPills = document.getElementById("top-pills");
    const lastUpdated = document.getElementById("last-updated");
    const sectionNote = document.getElementById("section-note");
    const errorBanner = document.getElementById("error-banner");
    const serviceList = document.getElementById("service-list");
    const detailRoot = document.getElementById("detail-root");
    const serviceFilter = document.getElementById("service-filter");

    const pendingActions = new Set();
    const actionMessages = new Map();
    const logCache = new Map();
    const logPreference = new Map();
    const configCache = new Map();
    const configLoading = new Set();

    let lastPayload = bootstrap;
    let selectedKey = null;
    let activeTab = "overview";

    function escapeHtml(value) {{
      return String(value ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }}

    function fmtRelative(isoText) {{
      if (!isoText) return "n/a";
      const date = new Date(isoText);
      if (Number.isNaN(date.getTime())) return isoText;
      const diffSeconds = Math.round((Date.now() - date.getTime()) / 1000);
      const abs = Math.abs(diffSeconds);
      if (abs < 5) return "just now";
      if (abs < 60) return `${{diffSeconds}}s`;
      if (abs < 3600) return `${{Math.round(diffSeconds / 60)}}m`;
      if (abs < 86400) return `${{Math.round(diffSeconds / 3600)}}h`;
      return `${{Math.round(diffSeconds / 86400)}}d`;
    }}

    function summaryCard(label, value) {{
      return `
        <article class="summary-card">
          <div class="label">${{escapeHtml(label)}}</div>
          <div class="value">${{escapeHtml(value)}}</div>
        </article>
      `;
    }}

    function statusClass(status) {{
      const allowed = new Set(["running", "backoff", "starting", "stopped", "unstarted", "orphaned", "failed"]);
      return allowed.has(status) ? status : "other";
    }}

    function workerKey(runGroup, label) {{
      return `${{runGroup || "."}}::${{label || ""}}`;
    }}

    function workerTarget(item) {{
      return {{
        run_group: item.run_group || ".",
        label: item.label || "",
        service_id: item.service_id || "",
      }};
    }}

    function gpuLabel(item) {{
      const base = item.name ? `${{item.index}}:${{item.name}}` : `GPU ${{item.index}}`;
      return base.length > 30 ? `${{base.slice(0, 30)}}…` : base;
    }}

    function apiBase() {{
      return window.location.origin || "http://127.0.0.1:6006";
    }}

    function chipSet(values, emptyText = "n/a") {{
      if (!Array.isArray(values) || !values.length) {{
        return `<span class="inline-note">${{escapeHtml(emptyText)}}</span>`;
      }}
      return `<div class="chip-row">${{values.map((value) => `<span class="chip">${{escapeHtml(value)}}</span>`).join("")}}</div>`;
    }}

    function jsonCode(value) {{
      return `<pre class="code-block">${{escapeHtml(JSON.stringify(value, null, 2))}}</pre>`;
    }}

    function textCode(value) {{
      return `<pre class="code-block">${{escapeHtml(value)}}</pre>`;
    }}

    function curlForJson(path, payload, method = "POST") {{
      return [
        `curl -X ${{method}} ${{apiBase()}}${{path}} \\\\`,
        `  -H 'Content-Type: application/json' \\\\`,
        `  -d '${{JSON.stringify(payload)}}'`,
      ].join("\\n");
    }}

    async function postJson(url, payload) {{
      const response = await fetch(url, {{
        method: "POST",
        headers: {{
          "Accept": "application/json",
          "Content-Type": "application/json",
        }},
        body: JSON.stringify(payload),
      }});
      const data = await response.json();
      if (!response.ok) {{
        throw new Error(data.error || `HTTP ${{response.status}}`);
      }}
      return data;
    }}

    function findItem(items, key) {{
      return items.find((item) => workerKey(item.run_group, item.label) === key) || null;
    }}

    function pickInitialSelection(items) {{
      const preferred =
        items.find((item) => item.status === "running" && item.ready) ||
        items.find((item) => item.status === "running") ||
        items.find((item) => item.status === "starting") ||
        items[0] ||
        null;
      return preferred ? workerKey(preferred.run_group, preferred.label) : null;
    }}

    function filteredItems(items) {{
      const query = (serviceFilter.value || "").trim().toLowerCase();
      if (!query) return items;
      return items.filter((item) => {{
        const details = item.details || {{}};
        const terms = [
          item.label,
          item.service_id,
          item.summary,
          details.summary,
          ...(details.tags || []),
          ...(details.job_handlers || []).map((entry) => entry.handler),
          ...(details.mcp_tools || []).map((entry) => entry.tool_name),
        ]
          .filter(Boolean)
          .join(" ")
          .toLowerCase();
        return terms.includes(query);
      }});
    }}

    function serviceMetaLine(item) {{
      const details = item.details || {{}};
      const handlers = (details.job_handlers || []).length;
      const models = (details.models || []).length;
      return `handlers ${{handlers}} · models ${{models}} · restarts ${{item.restart_count ?? 0}}`;
    }}

    function preserveConfigDraft() {{
      if (activeTab !== "config" || !selectedKey) return;
      const editor = document.getElementById("detail-config-editor");
      if (!editor) return;
      const cached = configCache.get(selectedKey) || {{}};
      configCache.set(selectedKey, {{ ...cached, draftText: editor.value }});
    }}

    async function loadLog(item, kind) {{
      const target = workerTarget(item);
      const params = new URLSearchParams({{
        run_group: target.run_group,
        label: target.label,
        kind,
        max_bytes: "65536",
      }});
      const response = await fetch(`${{appConfig.logsEndpoint}}?${{params.toString()}}`, {{
        headers: {{ "Accept": "application/json" }},
        cache: "no-store",
      }});
      const data = await response.json();
      if (!response.ok) {{
        throw new Error(data.error || `HTTP ${{response.status}}`);
      }}
      const key = workerKey(target.run_group, target.label);
      logPreference.set(key, kind);
      logCache.set(`${{key}}::${{kind}}`, data);
      render(lastPayload);
    }}

    async function ensureConfigLoaded(item, force = false) {{
      if (!item || !item.service_id) return;
      const key = workerKey(item.run_group, item.label);
      if (!force && (configCache.has(key) || configLoading.has(key))) return;
      configLoading.add(key);
      render(lastPayload);
      try {{
        const response = await fetch(`${{appConfig.configEndpoint}}/${{encodeURIComponent(item.label)}}`, {{
          headers: {{ "Accept": "application/json" }},
          cache: "no-store",
        }});
        const data = await response.json();
        if (!response.ok) {{
          throw new Error(data.error || `HTTP ${{response.status}}`);
        }}
        configCache.set(key, {{
          ...data,
          draftText: JSON.stringify(data.values || {{}}, null, 2),
          error: null,
        }});
      }} catch (error) {{
        configCache.set(key, {{ error: error.message }});
      }} finally {{
        configLoading.delete(key);
        render(lastPayload);
      }}
    }}

    async function saveConfig(item, restartAfterSave = false) {{
      if (!item) return;
      const key = workerKey(item.run_group, item.label);
      const editor = document.getElementById("detail-config-editor");
      if (!editor) return;
      let values;
      try {{
        values = JSON.parse(editor.value || "{{}}");
      }} catch (error) {{
        configCache.set(key, {{ ...(configCache.get(key) || {{}}), draftText: editor.value, error: `Invalid JSON: ${{error.message}}` }});
        render(lastPayload);
        return;
      }}
      if (!values || Array.isArray(values) || typeof values !== "object") {{
        configCache.set(key, {{ ...(configCache.get(key) || {{}}), draftText: editor.value, error: "Section JSON must be an object." }});
        render(lastPayload);
        return;
      }}
      configLoading.add(key);
      render(lastPayload);
      try {{
        const result = await postJson(
          `${{appConfig.configEndpoint}}/${{encodeURIComponent(item.label)}}`,
          {{
            values,
            restart: restartAfterSave,
            run_group: item.run_group,
            service_id: item.service_id,
          }},
        );
        configCache.set(key, {{
          ...result,
          draftText: JSON.stringify(result.values || {{}}, null, 2),
          error:
            restartAfterSave && result.restart && result.restart.ok === false
              ? `Config saved, but restart failed: ${{result.restart.error || "unknown error"}}`
              : null,
        }});
        actionMessages.set(key, {{
          error: false,
          text: restartAfterSave ? "Config saved and restart requested." : "Config saved.",
        }});
        await refresh();
      }} catch (error) {{
        configCache.set(key, {{ ...(configCache.get(key) || {{}}), draftText: editor.value, error: error.message }});
        render(lastPayload);
      }} finally {{
        configLoading.delete(key);
        render(lastPayload);
      }}
    }}

    async function actOnWorker(action, item) {{
      const target = workerTarget(item);
      const key = workerKey(target.run_group, target.label);
      pendingActions.add(key);
      render(lastPayload);
      try {{
        const endpoint =
          action === "start"
            ? appConfig.startEndpoint
            : (action === "stop" ? appConfig.stopEndpoint : appConfig.restartEndpoint);
        const result = await postJson(endpoint, target);
        actionMessages.set(key, {{
          error: false,
          text: `${{action}} requested: ${{result.status || result.action || "ok"}}`,
        }});
        await refresh();
      }} catch (error) {{
        actionMessages.set(key, {{
          error: true,
          text: `Action failed: ${{error.message}}`,
        }});
        render(lastPayload);
      }} finally {{
        pendingActions.delete(key);
        render(lastPayload);
      }}
    }}

    function renderNavigator(allItems, visibleItems) {{
      if (!allItems.length) {{
        serviceList.innerHTML = `<div class="empty">还没有发现受 supervisor 管理的服务。</div>`;
        return;
      }}
      if (!visibleItems.length) {{
        serviceList.innerHTML = `<div class="empty">没有匹配当前搜索词的服务。</div>`;
        return;
      }}
      serviceList.innerHTML = visibleItems.map((item) => {{
        const key = workerKey(item.run_group, item.label);
        const details = item.details || {{}};
        return `
          <button class="service-tab ${{key === selectedKey ? "active" : ""}}" type="button" data-select-key="${{escapeHtml(key)}}">
            <div class="service-tab-top">
              <div>
                <div class="service-tab-name">${{escapeHtml(item.label || "unknown")}}</div>
                <div class="service-tab-meta">${{escapeHtml(item.service_id || "unregistered")}}</div>
              </div>
              <span class="status ${{statusClass(String(item.status || "other"))}}">${{escapeHtml(item.status || "other")}}</span>
            </div>
            <div class="service-tab-summary">${{escapeHtml(details.summary || item.summary || "No description available.")}}</div>
            <div class="service-tab-meta">${{escapeHtml(serviceMetaLine(item))}}</div>
          </button>
        `;
      }}).join("");
    }}

    function renderOverviewTab(item) {{
      const details = item.details || {{}};
      const runtime = details.runtime || {{}};
      const configSchema = Array.isArray(details.config_schema) ? details.config_schema : [];
      const models = Array.isArray(details.models) ? details.models : [];
      const healthChecks = Array.isArray(details.health_checks) ? details.health_checks : [];
      const dependencies = Array.isArray(details.dependency_ids) ? details.dependency_ids : [];
      return `
        <section class="tab-panel">
          <div class="panel-grid">
            <article class="info-card">
              <h3>Identity</h3>
              <div class="key-value">
                <div class="key-value-item"><div class="key-value-label">Service ID</div><div class="key-value-value">${{escapeHtml(item.service_id || "n/a")}}</div></div>
                <div class="key-value-item"><div class="key-value-label">Owner</div><div class="key-value-value">${{escapeHtml(details.owner || "n/a")}}</div></div>
                <div class="key-value-item"><div class="key-value-label">Version</div><div class="key-value-value">${{escapeHtml(details.version || "n/a")}}</div></div>
                <div class="key-value-item"><div class="key-value-label">Exposes</div><div class="key-value-value">${{escapeHtml((details.exposes || []).join(", ") || "n/a")}}</div></div>
              </div>
            </article>
            <article class="info-card">
              <h3>Runtime</h3>
              <div class="key-value">
                <div class="key-value-item"><div class="key-value-label">Module</div><div class="key-value-value">${{escapeHtml(item.module || runtime.module || "n/a")}}</div></div>
                <div class="key-value-item"><div class="key-value-label">Required Config</div><div class="key-value-value">${{escapeHtml(runtime.required_config_key || "none")}}</div></div>
                <div class="key-value-item"><div class="key-value-label">Default Port</div><div class="key-value-value">${{escapeHtml(runtime.default_internal_port ?? "n/a")}}</div></div>
                <div class="key-value-item"><div class="key-value-label">Dependencies</div><div class="key-value-value">${{escapeHtml(dependencies.join(", ") || "none")}}</div></div>
              </div>
            </article>
            <article class="info-card">
              <h3>Resources</h3>
              <div class="key-value">
                <div class="key-value-item"><div class="key-value-label">CPU</div><div class="key-value-value">${{escapeHtml(details.resource_profile?.cpu || "n/a")}}</div></div>
                <div class="key-value-item"><div class="key-value-label">Memory</div><div class="key-value-value">${{escapeHtml(details.resource_profile?.memory || "n/a")}}</div></div>
                <div class="key-value-item"><div class="key-value-label">GPU</div><div class="key-value-value">${{escapeHtml(details.resource_profile?.gpu || "n/a")}}</div></div>
                <div class="key-value-item"><div class="key-value-label">Targets</div><div class="key-value-value">${{escapeHtml((details.resource_profile?.execution_targets || []).join(", ") || "n/a")}}</div></div>
              </div>
            </article>
          </div>

          <div class="panel-grid" style="margin-top: 16px;">
            <article class="info-card">
              <h3>Tags</h3>
              ${{chipSet(details.tags || [], "No tags")}}
            </article>
            <article class="info-card">
              <h3>Models</h3>
              ${{
                models.length
                  ? `<div class="stack-list">${{models.map((model) => `
                      <div class="stack-item">
                        <div class="stack-title">${{escapeHtml(model.model_id)}}</div>
                        <div class="stack-meta">provider=${{escapeHtml(model.provider)}} · runtime=${{escapeHtml(model.runtime)}}</div>
                        <div class="stack-meta">${{escapeHtml(model.location)}}</div>
                        <div class="stack-meta">${{escapeHtml((model.capabilities || []).join(", ") || "no capabilities")}}</div>
                      </div>
                    `).join("")}}</div>`
                  : `<div class="empty">This service does not declare model assets in the registry.</div>`
              }}
            </article>
          </div>

          <div class="panel-grid" style="margin-top: 16px;">
            <article class="info-card">
              <h3>Config Schema</h3>
              ${{
                configSchema.length
                  ? `<div class="stack-list">${{configSchema.map((field) => `
                      <div class="stack-item">
                        <div class="stack-title">${{escapeHtml(field.name)}}</div>
                        <div class="stack-meta">${{escapeHtml(field.description || "")}}</div>
                        <div class="stack-meta">required=${{field.required ? "true" : "false"}} · default=${{escapeHtml(field.default ?? "n/a")}}</div>
                      </div>
                    `).join("")}}</div>`
                  : `<div class="empty">No config schema declared.</div>`
              }}
            </article>
            <article class="info-card">
              <h3>Health Checks</h3>
              ${{
                healthChecks.length
                  ? `<div class="stack-list">${{healthChecks.map((check) => `
                      <div class="stack-item">
                        <div class="stack-title">${{escapeHtml(check.name)}}</div>
                        <div class="stack-meta">kind=${{escapeHtml(check.kind)}} · interval=${{escapeHtml(check.interval_seconds)}}s</div>
                        <div class="stack-meta">${{escapeHtml(check.target || "no target")}}</div>
                      </div>
                    `).join("")}}</div>`
                  : `<div class="empty">No health checks declared.</div>`
              }}
            </article>
          </div>
        </section>
      `;
    }}

    function renderApiTab(item) {{
      const details = item.details || {{}};
      const handlers = Array.isArray(details.job_handlers) ? details.job_handlers : [];
      const tools = Array.isArray(details.mcp_tools) ? details.mcp_tools : [];
      const api = lastPayload.api || {{}};
      return `
        <section class="tab-panel">
          <div class="inline-note" style="margin-bottom: 14px;">
            外部统一只走网关端口。标准链路是先经由 <code>${{escapeHtml(api.upload_endpoint || "/upload")}}</code>
            上传输入文件，再向 <code>${{escapeHtml(api.jobs_endpoint || "/api/v1/jobs")}}</code> 提交 job，
            最后轮询 <code>${{escapeHtml(api.job_status_template || "/api/v1/jobs/{{job_id}}")}}</code> 或按 file/artifact id 下载结果。
          </div>
          <ol class="ordered-steps">
            <li>启动服务 worker：如果默认策略是 manual，先调用 start 动作或在运维页点 Start。</li>
            <li>上传输入：把视频、图片或点云文件先 POST 到网关上传接口，拿到 <code>file_id</code>。</li>
            <li>提交任务：向 jobs API 发送 handler 和 payload，payload 里引用上一步返回的 <code>file_id</code>。</li>
            <li>查询结果：轮询 job 状态；如果结果是 artifact/file，再按下载接口取回产物。</li>
          </ol>

          <div class="panel-grid" style="margin-top: 16px;">
            <article class="info-card">
              <h3>Start Worker</h3>
              ${{textCode(curlForJson(api.worker_actions?.start || "/api/v1/workers/actions/start", {{ service_id: item.service_id, run_group: item.run_group || "." }}))}}
            </article>
            <article class="info-card">
              <h3>Upload Input</h3>
              ${{textCode(`curl -X POST ${{apiBase()}}${{api.upload_endpoint || "/upload"}}?filename=<input.ext> --data-binary @/path/to/input`) }}
            </article>
          </div>

          <div class="panel-grid" style="margin-top: 16px;">
            <article class="info-card">
              <h3>Poll Job</h3>
              ${{textCode(`curl ${{apiBase()}}${{api.job_status_template || "/api/v1/jobs/{{job_id}}"}}`.replace("{{job_id}}", "<job_id>"))}}
            </article>
            <article class="info-card">
              <h3>Download Output</h3>
              ${{textCode(`curl -OJ ${{apiBase()}}${{api.download_template || "/download/{{file_id}}"}}`.replace("{{file_id}}", "<file_id>"))}}
            </article>
          </div>

          <div class="panel-grid" style="margin-top: 16px;">
            <article class="info-card">
              <h3>Job Handlers</h3>
              ${{
                handlers.length
                  ? `<div class="stack-list">${{handlers.map((entry) => `
                      <div class="stack-item">
                        <div class="stack-title">${{escapeHtml(entry.handler)}}</div>
                        <div class="stack-meta">result=${{escapeHtml(entry.result_kind)}} · async=${{entry.async_supported ? "true" : "false"}}</div>
                        <div class="stack-meta">${{escapeHtml(entry.notes || "Submit to /api/v1/jobs with a JSON payload object.")}}</div>
                        ${{textCode(curlForJson(api.jobs_endpoint || "/api/v1/jobs", {{ handler: entry.handler, payload: {{}} }}))}}
                      </div>
                    `).join("")}}</div>`
                  : `<div class="empty">No job handlers declared for this service.</div>`
              }}
            </article>
            <article class="info-card">
              <h3>MCP / Unified Tools</h3>
              ${{
                tools.length
                  ? `<div class="stack-list">${{tools.map((tool) => `
                      <div class="stack-item">
                        <div class="stack-title">${{escapeHtml(tool.tool_name)}}</div>
                        <div class="stack-meta">source=${{escapeHtml(tool.source_name)}}</div>
                      </div>
                    `).join("")}}</div>`
                  : `<div class="empty">This service has no declared MCP tool rename map.</div>`
              }}
            </article>
          </div>
        </section>
      `;
    }}

    function renderControlTab(item) {{
      const key = workerKey(item.run_group, item.label);
      const pending = pendingActions.has(key);
      const message = actionMessages.get(key);
      const status = String(item.status || "other");
      const canStart = status === "unstarted" || status === "stopped";
      return `
        <section class="tab-panel">
          <div class="toolbar-spread">
            <div class="action-row">
              <button class="action-btn start" type="button" data-action="start" ${{pending || !canStart ? "disabled" : ""}}>Start</button>
              <button class="action-btn restart" type="button" data-action="restart" ${{pending ? "disabled" : ""}}>Restart</button>
              <button class="action-btn stop" type="button" data-action="stop" ${{pending ? "disabled" : ""}}>Stop</button>
            </div>
            <div class="action-note ${{message && message.error ? "error-text" : ""}}">
              ${{pending ? "Applying operation…" : escapeHtml(message?.text || "Use these actions to control the selected worker.")}}
            </div>
          </div>
          <div class="panel-grid">
            <article class="info-card">
              <h3>Runtime Status</h3>
              <div class="key-value">
                <div class="key-value-item"><div class="key-value-label">Status</div><div class="key-value-value">${{escapeHtml(item.status || "n/a")}}</div></div>
                <div class="key-value-item"><div class="key-value-label">Ready</div><div class="key-value-value">${{item.ready ? "yes" : "no"}}</div></div>
                <div class="key-value-item"><div class="key-value-label">Supervisor / Worker</div><div class="key-value-value">${{item.supervisor_alive ? "alive" : "down"}} / ${{item.worker_alive ? "alive" : "down"}}</div></div>
                <div class="key-value-item"><div class="key-value-label">Restarts</div><div class="key-value-value">${{escapeHtml(item.restart_count ?? 0)}}</div></div>
              </div>
            </article>
            <article class="info-card">
              <h3>Process & Paths</h3>
              <div class="key-value">
                <div class="key-value-item"><div class="key-value-label">Supervisor PID</div><div class="key-value-value">${{escapeHtml(item.supervisor_pid ?? "-")}}</div></div>
                <div class="key-value-item"><div class="key-value-label">Worker PID</div><div class="key-value-value">${{escapeHtml(item.worker_pid ?? "-")}}</div></div>
                <div class="key-value-item"><div class="key-value-label">Run Dir</div><div class="key-value-value">${{escapeHtml(item.run_dir || "-")}}</div></div>
                <div class="key-value-item"><div class="key-value-label">Ready Port</div><div class="key-value-value">${{escapeHtml(item.ready_port ?? "-")}}</div></div>
              </div>
            </article>
            <article class="info-card">
              <h3>Policy</h3>
              <div class="key-value">
                <div class="key-value-item"><div class="key-value-label">Autostart</div><div class="key-value-value">${{item.autostart_enabled ? "enabled" : "manual"}}</div></div>
                <div class="key-value-item"><div class="key-value-label">Config Present</div><div class="key-value-value">${{item.config_present ? "yes" : "no"}}</div></div>
                <div class="key-value-item"><div class="key-value-label">Auto Discovered</div><div class="key-value-value">${{item.auto_discovered ? "yes" : "no"}}</div></div>
                <div class="key-value-item"><div class="key-value-label">Run Group</div><div class="key-value-value">${{escapeHtml(item.run_group || ".")}}</div></div>
              </div>
            </article>
          </div>
        </section>
      `;
    }}

    function renderLogsTab(item) {{
      const key = workerKey(item.run_group, item.label);
      const preferred = logPreference.get(key) || "worker";
      const logState = logCache.get(`${{key}}::${{preferred}}`);
      return `
        <section class="tab-panel">
          <div class="toolbar-spread">
            <div class="action-row">
              <button class="action-btn logs" type="button" data-action="load-worker-log">Load Worker Log</button>
              <button class="action-btn logs" type="button" data-action="load-supervisor-log">Load Supervisor Log</button>
            </div>
            <div class="inline-note">Logs are loaded on demand from <code>/api/v1/workers/logs</code>.</div>
          </div>
          ${{
            logState
              ? `
                <div class="log-header">
                  <span>Showing <strong>${{escapeHtml(preferred)}}</strong> log</span>
                  <span>${{escapeHtml(logState.log_path || "")}}</span>
                </div>
                <pre>${{escapeHtml(logState.content || "")}}</pre>
              `
              : `<div class="empty">还没有加载日志。点击上面的按钮读取 worker 或 supervisor 日志。</div>`
          }}
        </section>
      `;
    }}

    function renderConfigTab(item) {{
      const key = workerKey(item.run_group, item.label);
      const cached = configCache.get(key);
      const loading = configLoading.has(key);
      if (!cached && !loading) {{
        ensureConfigLoaded(item);
      }}
      const draftText = cached?.draftText || "";
      const effectiveText = cached?.effective_values ? JSON.stringify(cached.effective_values, null, 2) : "{{}}";
      return `
        <section class="tab-panel">
          <div class="toolbar-spread">
            <div class="action-row">
              <button class="action-btn config" type="button" data-action="reload-config" ${{loading ? "disabled" : ""}}>Reload Config</button>
              <button class="action-btn config" type="button" data-action="save-config" ${{loading ? "disabled" : ""}}>Save</button>
              <button class="action-btn restart" type="button" data-action="save-config-restart" ${{loading ? "disabled" : ""}}>Save & Restart</button>
            </div>
            <div class="action-note ${{cached?.error ? "error-text" : ""}}">
              ${{loading ? "Loading config…" : escapeHtml(cached?.error || cached?.section || "Edit the raw [services.<service>] section as JSON.")}}
            </div>
          </div>
          <div class="split-panel">
            <article class="info-card">
              <h3>Section JSON</h3>
              <textarea id="detail-config-editor" class="config-editor" spellcheck="false">${{escapeHtml(draftText)}}</textarea>
            </article>
            <article class="info-card">
              <h3>Effective Config</h3>
              <pre>${{escapeHtml(effectiveText)}}</pre>
            </article>
          </div>
        </section>
      `;
    }}

    function renderStateTab(item) {{
      return `
        <section class="tab-panel">
          <div class="inline-note" style="margin-bottom: 12px;">
            这里展示的是当前 worker 条目在运维页里的完整 JSON 视图，方便直接排查状态字段。
          </div>
          ${{jsonCode(item)}}
        </section>
      `;
    }}

    function renderActiveTab(item) {{
      if (activeTab === "api") return renderApiTab(item);
      if (activeTab === "control") return renderControlTab(item);
      if (activeTab === "logs") return renderLogsTab(item);
      if (activeTab === "config") return renderConfigTab(item);
      if (activeTab === "state") return renderStateTab(item);
      return renderOverviewTab(item);
    }}

    function renderDetail(item) {{
      if (!item) {{
        detailRoot.className = "detail-empty";
        detailRoot.innerHTML = "没有可展示的服务。尝试清空筛选条件，或者先启动一个服务。";
        return;
      }}
      const details = item.details || {{}};
      const handlers = Array.isArray(details.job_handlers) ? details.job_handlers : [];
      const models = Array.isArray(details.models) ? details.models : [];
      const quickCards = [
        ["Ready", item.ready ? "yes" : "no"],
        ["Handlers", handlers.length],
        ["Models", models.length],
        ["Restarts", item.restart_count ?? 0],
        ["Heartbeat", `${{item.heartbeat_at || "n/a"}} · ${{fmtRelative(item.heartbeat_at)}}`],
        ["Updated", `${{item.updated_at || "n/a"}} · ${{fmtRelative(item.updated_at)}}`],
      ];
      detailRoot.className = "";
      detailRoot.innerHTML = `
        <div class="detail-shell">
          <section class="detail-hero">
            <div class="detail-kicker">${{escapeHtml(item.service_id || "unregistered service")}}</div>
            <div class="detail-title-row">
              <h2 class="detail-title">${{escapeHtml(item.label || "unknown")}}</h2>
              <span class="status ${{statusClass(String(item.status || "other"))}}">${{escapeHtml(item.status || "other")}}</span>
            </div>
            <p class="detail-summary">${{escapeHtml(details.summary || item.summary || "No service summary is available.")}}</p>
            <div class="chip-row">
              <span class="chip">owner ${{escapeHtml(details.owner || "n/a")}}</span>
              <span class="chip">run group ${{escapeHtml(item.run_group || ".")}}</span>
              <span class="chip">module ${{escapeHtml(item.module || details.runtime?.module || "n/a")}}</span>
            </div>
          </section>

          <section class="detail-quick-grid">
            ${{quickCards.map(([label, value]) => `
              <article class="info-card">
                <div class="key-value-label">${{escapeHtml(label)}}</div>
                <div class="key-value-value">${{escapeHtml(value)}}</div>
              </article>
            `).join("")}}
          </section>

          <nav class="tab-strip">
            ${{[
              ["overview", "Overview"],
              ["api", "API & Usage"],
              ["control", "Control"],
              ["logs", "Logs"],
              ["config", "Config"],
              ["state", "State"],
            ].map(([value, label]) => `
              <button class="tab-btn ${{activeTab === value ? "active" : ""}}" type="button" data-tab="${{value}}">
                ${{escapeHtml(label)}}
              </button>
            `).join("")}}
          </nav>

          ${{renderActiveTab(item)}}
        </div>
      `;
    }}

    function render(payload) {{
      preserveConfigDraft();
      lastPayload = payload;
      const summary = payload.summary || {{}};
      const items = Array.isArray(payload.items) ? payload.items : [];
      const visibleItems = filteredItems(items);
      const gpu = payload.gpu || {{}};
      const gpuItems = Array.isArray(gpu.items) ? gpu.items : [];

      if (!selectedKey || !findItem(items, selectedKey)) {{
        selectedKey = pickInitialSelection(items);
      }}
      if (selectedKey && !findItem(visibleItems, selectedKey)) {{
        selectedKey = pickInitialSelection(visibleItems);
      }}

      document.getElementById("run-root").textContent = payload.run_root || "";
      document.getElementById("refresh-seconds").textContent = `${{payload.refresh_seconds || appConfig.refreshSeconds}}s`;
      lastUpdated.textContent = new Date().toLocaleTimeString("zh-CN", {{ hour12: false }});
      sectionNote.textContent = items.length
        ? `Showing ${{items.length}} service worker(s). Select one to inspect its purpose, API and runtime state.`
        : `No supervised workers discovered under ${{payload.run_root}}`;

      const gpuPills = gpuItems.map((item) => `
        <span class="pill">
          ${{escapeHtml(gpuLabel(item))}}
          <strong>GPU Compute ${{escapeHtml(item.gpu_utilization ?? "-")}}% · GPU Mem Used ${{escapeHtml(item.memory_used_percent ?? "-")}}%</strong>
        </span>
      `).join("");
      const gpuFallback = gpu.available
        ? ""
        : `<span class="pill">GPU <strong>${{escapeHtml(gpu.error || "unavailable")}}</strong></span>`;

      topPills.innerHTML = `
        <span class="pill">Ready <strong>${{summary.ready || 0}}</strong></span>
        <span class="pill">Running <strong>${{summary.running || 0}}</strong></span>
        <span class="pill">Worker alive <strong>${{summary.worker_alive || 0}}</strong></span>
        <span class="pill">Supervisor alive <strong>${{summary.supervisor_alive || 0}}</strong></span>
        ${{gpuPills || gpuFallback}}
      `;

      summaryGrid.innerHTML = [
        summaryCard("Total", summary.total || 0),
        summaryCard("Running", summary.running || 0),
        summaryCard("Starting", summary.starting || 0),
        summaryCard("Backoff", summary.backoff || 0),
        summaryCard("Stopped", summary.stopped || 0),
        summaryCard("Unstarted", summary.unstarted || 0),
        summaryCard("Orphaned", summary.orphaned || 0),
        summaryCard(
          "GPU Compute",
          gpuItems.length
            ? gpuItems.map((item) => `#${{item.index}} ${{item.gpu_utilization ?? 0}}%`).join(" · ")
            : (gpu.error || "n/a"),
        ),
        summaryCard(
          "GPU Mem Used",
          gpuItems.length
            ? gpuItems.map((item) => `#${{item.index}} ${{item.memory_used_percent ?? 0}}% (${{item.memory_used_gb ?? 0}}/${{item.memory_total_gb ?? 0}} GB)`).join(" · ")
            : (gpu.error || "n/a"),
        ),
      ].join("");

      renderNavigator(items, visibleItems);
      renderDetail(selectedKey ? findItem(visibleItems, selectedKey) : null);
    }}

    async function refresh() {{
      try {{
        const response = await fetch(appConfig.endpoint, {{
          headers: {{ "Accept": "application/json" }},
          cache: "no-store",
        }});
        if (!response.ok) {{
          throw new Error(`HTTP ${{response.status}}`);
        }}
        const payload = await response.json();
        errorBanner.style.display = "none";
        errorBanner.textContent = "";
        render(payload);
      }} catch (error) {{
        errorBanner.style.display = "block";
        errorBanner.textContent = `Failed to refresh worker state: ${{error.message}}`;
      }}
    }}

    render(bootstrap);

    serviceFilter.addEventListener("input", () => {{
      render(lastPayload);
    }});

    serviceList.addEventListener("click", (event) => {{
      const button = event.target.closest("[data-select-key]");
      if (!button) return;
      selectedKey = button.dataset.selectKey || null;
      render(lastPayload);
    }});

    detailRoot.addEventListener("click", async (event) => {{
      const tabButton = event.target.closest("[data-tab]");
      if (tabButton) {{
        activeTab = tabButton.dataset.tab || "overview";
        const item = selectedKey ? findItem(lastPayload.items || [], selectedKey) : null;
        if (activeTab === "config" && item) {{
          await ensureConfigLoaded(item);
        }}
        render(lastPayload);
        return;
      }}

      const actionButton = event.target.closest("[data-action]");
      if (!actionButton) return;
      const item = selectedKey ? findItem(lastPayload.items || [], selectedKey) : null;
      if (!item) return;
      const action = actionButton.dataset.action;
      try {{
        if (action === "start" || action === "stop" || action === "restart") {{
          await actOnWorker(action, item);
          return;
        }}
        if (action === "load-worker-log") {{
          await loadLog(item, "worker");
          return;
        }}
        if (action === "load-supervisor-log") {{
          await loadLog(item, "supervisor");
          return;
        }}
        if (action === "reload-config") {{
          await ensureConfigLoaded(item, true);
          return;
        }}
        if (action === "save-config") {{
          await saveConfig(item, false);
          return;
        }}
        if (action === "save-config-restart") {{
          await saveConfig(item, true);
          return;
        }}
      }} catch (error) {{
        errorBanner.style.display = "block";
        errorBanner.textContent = `Worker panel action failed: ${{error.message}}`;
      }}
    }});

    window.setInterval(refresh, Math.max(1000, (appConfig.refreshSeconds || 5) * 1000));
  </script>
</body>
</html>
"""
