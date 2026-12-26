"""Self-contained offline Pearl Dark/Light single-page UI for Perla Local Control Center."""

from __future__ import annotations

import html

_DASHBOARD_HTML_TEMPLATE = """<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta name="perla-csrf" content="__CSRF_TOKEN__" />
<title>Perla Control Center</title>
<style>
  :root {
    --bg: #0b0e14;
    --bg-elev: #121722;
    --bg-card: #161d2b;
    --bg-input: #0e131d;
    --border: rgba(255, 255, 255, 0.09);
    --text: #edf1f7;
    --muted: #94a3b8;
    --accent: #7dd3fc;
    --accent-2: #c084fc;
    --ok: #34d399;
    --warn: #fbbf24;
    --danger: #f87171;
    --shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    --radius: 14px;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }
  [data-theme="light"] {
    --bg: #f4f6fa;
    --bg-elev: #ffffff;
    --bg-card: #ffffff;
    --bg-input: #f8fafc;
    --border: rgba(15, 23, 42, 0.10);
    --text: #0f172a;
    --muted: #475569;
    --accent: #0284c7;
    --accent-2: #7c3aed;
    --ok: #059669;
    --warn: #d97706;
    --danger: #dc2626;
    --shadow: 0 10px 26px rgba(15, 23, 42, 0.08);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: var(--sans);
    background: radial-gradient(circle at top right, rgba(125,211,252,0.08), transparent 42%),
                radial-gradient(circle at bottom left, rgba(192,132,252,0.08), transparent 42%),
                var(--bg);
    color: var(--text);
    min-height: 100vh;
    line-height: 1.5;
  }
  header {
    position: sticky;
    top: 0;
    z-index: 20;
    background: color-mix(in srgb, var(--bg-elev) 88%, transparent);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
    padding: 14px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .orb {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: radial-gradient(circle at 30% 30%, #ffffff, #a5f3fc 42%, #818cf8 78%, #312e81);
    box-shadow: 0 0 18px rgba(125, 211, 252, 0.5);
    flex-shrink: 0;
  }
  .brand h1 {
    margin: 0;
    font-size: 1.08rem;
    font-weight: 700;
    letter-spacing: -0.01em;
  }
  .brand small {
    display: block;
    font-size: 0.76rem;
    color: var(--muted);
  }
  .header-right {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 0.78rem;
    border: 1px solid var(--border);
    background: var(--bg-card);
    color: var(--muted);
  }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--ok);
    box-shadow: 0 0 8px var(--ok);
  }
  .dot.off { background: var(--warn); box-shadow: none; }
  button, .btn {
    font-family: inherit;
    font-size: 0.85rem;
    font-weight: 600;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--bg-card);
    color: var(--text);
    padding: 8px 14px;
    cursor: pointer;
    transition: transform 0.1s ease, border-color 0.15s ease, background 0.15s ease;
  }
  button:hover { border-color: var(--accent); }
  button:active { transform: translateY(1px); }
  button.primary {
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    color: #08101c;
    border: none;
  }
  button.danger {
    color: var(--danger);
    border-color: color-mix(in srgb, var(--danger) 40%, var(--border));
  }
  nav {
    display: flex;
    gap: 8px;
    padding: 12px 24px;
    border-bottom: 1px solid var(--border);
    overflow-x: auto;
    background: var(--bg-elev);
  }
  nav button.tab {
    background: transparent;
    border-color: transparent;
    color: var(--muted);
    white-space: nowrap;
  }
  nav button.tab.active {
    background: var(--bg-card);
    border-color: var(--border);
    color: var(--text);
    box-shadow: var(--shadow);
  }
  main {
    max-width: 1180px;
    margin: 0 auto;
    padding: 22px 24px 56px;
  }
  section.panel { display: none; }
  section.panel.active { display: block; }
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 16px;
    margin-bottom: 18px;
  }
  .grid-2 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
    gap: 18px;
  }
  .card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px;
    box-shadow: var(--shadow);
  }
  .card h2, .card h3 {
    margin: 0 0 10px;
    font-size: 1rem;
  }
  .metric-val {
    font-size: 1.6rem;
    font-weight: 700;
    letter-spacing: -0.02em;
  }
  .metric-sub { font-size: 0.78rem; color: var(--muted); margin-top: 4px; }
  .badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 600;
    border: 1px solid var(--border);
  }
  .badge.ok { color: var(--ok); border-color: color-mix(in srgb, var(--ok) 45%, transparent); }
  .badge.warn { color: var(--warn); border-color: color-mix(in srgb, var(--warn) 45%, transparent); }
  .badge.off { color: var(--muted); }
  .list { display: flex; flex-direction: column; gap: 10px; }
  .row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 10px 12px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--bg-input);
  }
  .row-left { min-width: 0; flex: 1; }
  .row-title { font-weight: 600; font-size: 0.9rem; word-break: break-word; }
  .row-sub { font-size: 0.78rem; color: var(--muted); word-break: break-word; }
  input[type="text"], input[type="password"], input[type="number"], textarea, select {
    width: 100%;
    padding: 10px 12px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--bg-input);
    color: var(--text);
    font-family: inherit;
    font-size: 0.9rem;
  }
  .sparkline-wrap {
    margin-top: 10px;
    padding: 10px 12px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--bg-input);
  }
  .sparkline-svg {
    width: 100%;
    height: 64px;
    display: block;
  }
  textarea {
    font-family: var(--mono);
    font-size: 0.82rem;
    min-height: 210px;
    resize: vertical;
  }
  pre {
    margin: 0;
    padding: 14px;
    border-radius: 10px;
    background: var(--bg-input);
    border: 1px solid var(--border);
    font-family: var(--mono);
    font-size: 0.8rem;
    overflow-x: auto;
    white-space: pre-wrap;
    word-break: break-word;
    max-height: 460px;
  }
  .inline-form { display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; }
  .inline-form input { flex: 1; min-width: 180px; }
  .toast {
    position: fixed;
    right: 20px;
    bottom: 20px;
    padding: 10px 16px;
    border-radius: 10px;
    background: var(--bg-card);
    border: 1px solid var(--accent);
    box-shadow: var(--shadow);
    font-size: 0.86rem;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.2s ease;
    z-index: 50;
  }
  .toast.show { opacity: 1; }
  .toast.error { border-color: var(--danger); color: var(--danger); }
  .done-text { text-decoration: line-through; color: var(--muted); }
  .tg-chat-list {
    display: flex;
    flex-direction: column;
    gap: 10px;
    max-height: 360px;
    overflow-y: auto;
    padding: 4px 2px;
  }
  .tg-bubble {
    max-width: 84%;
    padding: 10px 13px;
    border-radius: 13px;
    border: 1px solid var(--border);
    background: var(--bg-input);
    word-break: break-word;
    white-space: pre-wrap;
  }
  .tg-bubble.tg-in {
    align-self: flex-start;
    border-bottom-left-radius: 4px;
  }
  .tg-bubble.tg-out {
    align-self: flex-end;
    border-bottom-right-radius: 4px;
    border-color: color-mix(in srgb, var(--accent) 35%, var(--border));
    background: color-mix(in srgb, var(--accent) 8%, var(--bg-input));
  }
  .tg-meta {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
    font-size: 0.72rem;
    color: var(--muted);
    margin-bottom: 4px;
  }
  .tg-text {
    font-size: 0.88rem;
    line-height: 1.45;
  }
  .badge.route-agy { color: var(--accent-2); border-color: color-mix(in srgb, var(--accent-2) 50%, transparent); }
  .badge.route-brain { color: var(--accent); border-color: color-mix(in srgb, var(--accent) 50%, transparent); }
  .badge.route-local { color: var(--ok); border-color: color-mix(in srgb, var(--ok) 45%, transparent); }
  .badge.voice { color: var(--warn); border-color: color-mix(in srgb, var(--warn) 45%, transparent); }
  .badge.danger { color: var(--danger); border-color: color-mix(in srgb, var(--danger) 45%, transparent); }
  .mentor-radar-wrap {
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 8px;
    border-radius: 12px;
    border: 1px solid var(--border);
    background: var(--bg-input);
    min-height: 310px;
  }
  .mentor-radar-svg {
    width: 100%;
    max-width: 440px;
    height: auto;
    display: block;
  }
  .mentor-card-item {
    display: flex;
    flex-direction: column;
    gap: 10px;
    padding: 13px 14px;
    border-radius: 12px;
    border: 1px solid var(--border);
    background: var(--bg-input);
  }
  .mentor-reveal-box {
    padding: 10px 12px;
    border-radius: 10px;
    border: 1px dashed color-mix(in srgb, var(--accent) 45%, var(--border));
    background: color-mix(in srgb, var(--accent) 6%, var(--bg-card));
    font-size: 0.84rem;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .mentor-btn-bar {
    display: flex;
    gap: 7px;
    flex-wrap: wrap;
    align-items: center;
  }
  .mentor-btn-bar button {
    padding: 6px 10px;
    font-size: 0.78rem;
  }
  .mentor-btn-again { color: var(--danger); border-color: color-mix(in srgb, var(--danger) 45%, var(--border)); }
  .mentor-btn-hard { color: var(--warn); border-color: color-mix(in srgb, var(--warn) 45%, var(--border)); }
  .mentor-btn-good { color: var(--ok); border-color: color-mix(in srgb, var(--ok) 45%, var(--border)); }
  .mentor-btn-easy { color: var(--accent); border-color: color-mix(in srgb, var(--accent) 45%, var(--border)); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="orb" aria-hidden="true"></div>
    <div>
      <h1>Perla Control Center</h1>
      <small>Localhost-only (127.0.0.1:__PORT__) · 100% Offline · CSRF Protected</small>
    </div>
  </div>
  <div class="header-right">
    <span class="pill" id="sse-pill"><span class="dot off" id="sse-dot"></span><span id="sse-label">Connecting…</span></span>
    <button id="theme-toggle" type="button">Light / Dark</button>
  </div>
</header>

<nav aria-label="Control Center Sections">
  <button class="tab active" data-tab="overview">Overview &amp; Health</button>
  <button class="tab" data-tab="mentor">Mentor &amp; Weakness Radar</button>
  <button class="tab" data-tab="memory">Personal Memory</button>
  <button class="tab" data-tab="tasks">Reminders &amp; Todos</button>
  <button class="tab" data-tab="mcp">MCP &amp; Write-Locks</button>
  <button class="tab" data-tab="meetings">Meeting Transcripts</button>
  <button class="tab" data-tab="secrets">Secrets Setup</button>
  <button class="tab" data-tab="voice">Voiceprint &amp; Routines</button>
</nav>

<main>
  <!-- 1. Overview & Health -->
  <section id="panel-overview" class="panel active">
    <div class="grid" id="overview-metrics"></div>
    <div class="card" id="live-workers-card" style="margin-bottom:18px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:10px;flex-wrap:wrap;">
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <h2 style="margin:0;">Live Workers</h2>
            <span class="badge off" id="workers-active-badge">0 active</span>
          </div>
          <div class="row-sub" id="workers-summary">Loading background orchestrator workers…</div>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button type="button" onclick="loadWorkers()">Refresh</button>
          <button type="button" class="danger" id="workers-cancel-all-btn" onclick="cancelAllWorkers()" disabled>Cancel All</button>
        </div>
      </div>
      <div class="list" id="workers-list">
        <div class="row-sub">No background worker tasks yet.</div>
      </div>
    </div>
    <div class="card" id="jarvis-telemetry-card" style="margin-bottom:18px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;gap:10px;flex-wrap:wrap;">
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <h2 style="margin:0;">Intelligence Per Watt &amp; Skills</h2>
            <span class="badge ok" id="jarvis-local-badge">0% local</span>
          </div>
          <div class="row-sub" id="jarvis-telemetry-summary">Loading cloud savings, open skills &amp; local connectors…</div>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button type="button" onclick="loadJarvisTelemetry(); loadSkills(); loadConnectors();">Refresh</button>
          <button type="button" class="primary" id="connectors-sync-btn" onclick="syncConnectors()">Sync Connectors</button>
        </div>
      </div>
      <div class="grid" id="jarvis-kpi-grid" style="margin-bottom:14px;">
        <div class="card" style="padding:12px 14px;box-shadow:none;background:var(--bg-input);">
          <div class="row-sub">Estimated $ Saved</div>
          <div class="metric-val" id="jarvis-kpi-usd">$0.00</div>
          <div class="metric-sub" id="jarvis-kpi-usd-sub">Local LLM offload vs cloud baseline</div>
        </div>
        <div class="card" style="padding:12px 14px;box-shadow:none;background:var(--bg-input);">
          <div class="row-sub">Local Offload %</div>
          <div class="metric-val" id="jarvis-kpi-local-pct">0.0%</div>
          <div class="metric-sub" id="jarvis-kpi-local-sub">0 local · 0 cloud</div>
        </div>
        <div class="card" style="padding:12px 14px;box-shadow:none;background:var(--bg-input);">
          <div class="row-sub">Total Turns</div>
          <div class="metric-val" id="jarvis-kpi-turns">0</div>
          <div class="metric-sub" id="jarvis-kpi-hedged">Hedged Wins: 0</div>
        </div>
        <div class="card" style="padding:12px 14px;box-shadow:none;background:var(--bg-input);">
          <div class="row-sub">p50 / p95 Latency</div>
          <div class="metric-val" id="jarvis-kpi-latency">— / —</div>
          <div class="metric-sub">Rolling router turn latency</div>
        </div>
      </div>
      <div class="grid-2">
        <div>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;gap:8px;">
            <h3 style="margin:0;">Open SKILL.md Skills</h3>
            <span class="row-sub" id="skills-summary">0 loaded</span>
          </div>
          <div class="list" id="skills-list">
            <div class="row-sub">No SKILL.md skills installed yet.</div>
          </div>
        </div>
        <div>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;gap:8px;">
            <h3 style="margin:0;">Local Connectors (Apple Notes &amp; Obsidian)</h3>
            <span class="row-sub" id="connectors-summary">Checking…</span>
          </div>
          <div class="list" id="connectors-list">
            <div class="row-sub">Loading connector status…</div>
          </div>
        </div>
      </div>
    </div>
    <div class="card" id="telemetry-card" style="margin-bottom:18px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:10px;flex-wrap:wrap;">
        <div>
          <h2 style="margin:0;">Live Telemetry &amp; Latency Sparkline</h2>
          <div class="row-sub" id="telemetry-summary">Loading runtime telemetry…</div>
        </div>
        <button type="button" onclick="loadTelemetry()">Refresh</button>
      </div>
      <div class="list" id="telemetry-engines"></div>
      <div class="sparkline-wrap">
        <div class="row-sub" id="telemetry-sparkline-label" style="margin-bottom:6px;">Recent turn total latency (ms)</div>
        <div id="telemetry-sparkline-host"></div>
      </div>
    </div>
    <div class="grid-2" style="margin-bottom:18px;">
      <div class="card" id="plugins-card">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:10px;flex-wrap:wrap;">
          <div>
            <h2 style="margin:0;">Custom Plugins</h2>
            <div class="row-sub" id="plugins-summary">Loading ~/.perla/plugins…</div>
          </div>
          <button type="button" onclick="loadPlugins()">Refresh</button>
        </div>
        <div class="list" id="plugins-list">
          <div class="row-sub">No custom plugins loaded yet.</div>
        </div>
      </div>
      <div class="card" id="clipboard-card">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:10px;flex-wrap:wrap;">
          <div>
            <h2 style="margin:0;">Clipboard Memory (24h Privacy-Filtered)</h2>
            <div class="row-sub" id="clipboard-summary">Loading redacted clipboard history…</div>
          </div>
          <div style="display:flex;gap:8px;">
            <button type="button" onclick="loadClipboard()">Refresh</button>
            <button type="button" class="danger" onclick="clearClipboardHistory()">Clear</button>
          </div>
        </div>
        <div class="list" id="clipboard-list">
          <div class="row-sub">No clipboard entries stored yet.</div>
        </div>
      </div>
    </div>
    <div class="card" style="margin-bottom:18px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:10px;flex-wrap:wrap;">
        <div>
          <h2 style="margin:0;">Second Brain (Local Folder RAG)</h2>
          <div class="row-sub" id="rag-summary">Loading Second Brain index status…</div>
        </div>
        <div style="display:flex;gap:8px;">
          <button type="button" onclick="reindexRag()">Re-index</button>
          <button type="button" onclick="loadRag()">Refresh</button>
        </div>
      </div>
      <div class="inline-form">
        <input type="text" id="rag-search-input" placeholder="Offline search across your notes, PDFs, slides &amp; sheets (English or Hinglish)..." />
        <button type="button" class="primary" onclick="searchRag()">Search</button>
      </div>
      <div class="list" id="rag-results"></div>
    </div>
    <div class="card" id="telegram-chat-card" style="margin-bottom:18px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:10px;flex-wrap:wrap;">
        <div>
          <h2 style="margin:0;">Telegram Chat</h2>
          <div class="row-sub" id="tg-chat-status">Loading Telegram bridge status…</div>
        </div>
        <div style="display:flex;gap:8px;">
          <button type="button" onclick="loadTelegramChat()">Refresh</button>
          <button type="button" class="danger" onclick="clearTelegramChat()">Clear</button>
        </div>
      </div>
      <div class="tg-chat-list" id="tg-chat-list">
        <div class="row-sub">No Telegram chat messages yet.</div>
      </div>
    </div>
    <div class="card" id="sessions-watcher-card" style="margin-bottom:18px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:10px;flex-wrap:wrap;">
        <div>
          <h2 style="margin:0;">Sessions Watcher (agy &amp; claude)</h2>
          <div class="row-sub" id="sessions-summary">Loading recent agy &amp; claude sessions…</div>
        </div>
        <div style="display:flex;gap:8px;">
          <button type="button" onclick="loadSessions()">Refresh</button>
          <button type="button" class="danger" id="sessions-unwatch-btn" onclick="unwatchSession()" style="display:none;">Unwatch</button>
        </div>
      </div>
      <pre id="sessions-last-summary" style="display:none;margin-bottom:10px;max-height:180px;"></pre>
      <div class="list" id="sessions-list">
        <div class="row-sub">No recent agy or claude sessions found yet.</div>
      </div>
    </div>
    <div class="card" id="personal-automations-card" style="margin-bottom:18px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:10px;flex-wrap:wrap;">
        <div>
          <h2 style="margin:0;">Personal Automations</h2>
          <div class="row-sub" id="automations-summary">Loading scheduled automations…</div>
        </div>
        <div style="display:flex;gap:8px;">
          <button type="button" onclick="loadAutomations()">Refresh</button>
        </div>
      </div>
      <div class="list" id="automations-list">
        <div class="row-sub">No scheduled automations yet.</div>
      </div>
    </div>
    <div class="card" id="neural-models-card" style="margin-bottom:18px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:10px;flex-wrap:wrap;">
        <div>
          <h2 style="margin:0;">Neural Voice Models</h2>
          <div class="row-sub" id="models-summary">Loading neural voice pack status…</div>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button type="button" class="primary" id="models-setup-all-btn" onclick="setupModels()">Activate Neural Pack (~56 MB)</button>
          <button type="button" onclick="loadModels()">Refresh</button>
        </div>
      </div>
      <div class="list" id="models-list">
        <div class="row-sub">Loading model status…</div>
      </div>
    </div>
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
        <h2 style="margin:0;">Perla Doctor Readiness Checks</h2>
        <button type="button" onclick="loadOverview()">Refresh</button>
      </div>
      <div class="list" id="doctor-checks"></div>
    </div>
  </section>

  <!-- 1b. Senior SWE Mentor & Weakness Radar (5 YoE) -->
  <section id="panel-mentor" class="panel">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;gap:10px;flex-wrap:wrap;">
      <div>
        <h2 style="margin:0;">Mentor &amp; Weakness Radar (5 YoE)</h2>
        <div class="row-sub" id="mentor-status-sub">Loading FSRS-6 &amp; 8-Pillar Weakness Graph…</div>
      </div>
      <button type="button" onclick="loadMentorRadar()">Refresh Radar</button>
    </div>

    <div class="grid" id="mentor-kpis"></div>

    <div class="grid-2" style="margin-bottom:18px;">
      <div class="card">
        <h3>8-Pillar Elo Mastery Radar (Inline SVG)</h3>
        <div class="mentor-radar-wrap" id="mentor-radar-svg-host">
          <div class="row-sub">Loading 8-pillar radar chart…</div>
        </div>
      </div>
      <div class="card">
        <h3>Pillar Breakdown &amp; Blind Spots</h3>
        <div class="list" id="mentor-pillar-list" style="margin-bottom:14px;"></div>
        <h3 style="margin-top:8px;">Overconfidence Blind Spots (Bias &gt; 0.25)</h3>
        <div class="list" id="mentor-blind-spots"></div>
      </div>
    </div>

    <div class="card" style="margin-bottom:18px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:10px;flex-wrap:wrap;">
        <h2 style="margin:0;">Due FSRS-6 Active-Recall Queue</h2>
        <span class="row-sub" id="mentor-due-sub"></span>
      </div>
      <div class="list" id="mentor-due-cards"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Unresolved Weak Points</h2>
        <div class="inline-form">
          <input type="text" id="mentor-wp-concept" placeholder="Concept ID (e.g. db.mvcc_isolation)" />
          <input type="text" id="mentor-wp-pattern" placeholder="Misconception or prod anti-pattern..." />
          <select id="mentor-wp-severity" style="width:auto;min-width:110px;">
            <option value="2">Medium (2)</option>
            <option value="3">High (3)</option>
            <option value="1">Low (1)</option>
          </select>
          <button type="button" id="mentor-wp-submit-btn" class="primary" onclick="logMentorWeakPoint(this)">Log Weak Point</button>
        </div>
        <div class="list" id="mentor-weak-points"></div>
      </div>
      <div class="card">
        <h2>Pending Work-Friction Suggestions</h2>
        <div class="row-sub" style="margin-bottom:10px;">Auto-detected repeated terminal/build issues ready to turn into FSRS-6 cards.</div>
        <div class="list" id="mentor-friction-list"></div>
      </div>
    </div>
  </section>

  <!-- 2. Personal Memory -->
  <section id="panel-memory" class="panel">
    <div class="card" style="margin-bottom:18px;">
      <h2>Search &amp; Add Memories</h2>
      <div class="inline-form">
        <input type="text" id="mem-search-input" placeholder="Search memories (e.g., AWS, tea, project)..." />
        <button type="button" onclick="searchMemory()">Search</button>
      </div>
      <div class="inline-form">
        <input type="text" id="mem-add-input" placeholder="Add a personal fact (secrets/API keys are automatically refused)..." />
        <button type="button" class="primary" onclick="addMemoryFact()">Remember</button>
      </div>
      <div class="list" id="mem-search-results"></div>
    </div>
    <div class="grid-2">
      <div class="card">
        <h3>~/.perla/memory/USER.md</h3>
        <textarea id="user-md-editor" spellcheck="false"></textarea>
        <div style="margin-top:10px;display:flex;justify-content:flex-end;">
          <button type="button" class="primary" onclick="saveMemoryDoc('user')">Save USER.md</button>
        </div>
      </div>
      <div class="card">
        <h3>~/.perla/memory/MEMORY.md</h3>
        <textarea id="memory-md-editor" spellcheck="false"></textarea>
        <div style="margin-top:10px;display:flex;justify-content:flex-end;">
          <button type="button" class="primary" onclick="saveMemoryDoc('memory')">Save MEMORY.md</button>
        </div>
      </div>
    </div>
  </section>

  <!-- 3. Reminders & Todos -->
  <section id="panel-tasks" class="panel">
    <div class="grid-2">
      <div class="card">
        <h2>Todos (~/.perla/tasks_state.json)</h2>
        <div class="inline-form">
          <input type="text" id="todo-input" placeholder="Add a new todo item..." />
          <button type="button" class="primary" onclick="addTodo()">Add Todo</button>
        </div>
        <div class="list" id="todos-list"></div>
      </div>
      <div class="card">
        <h2>Upcoming Reminders &amp; Alarms</h2>
        <div class="list" id="timers-list"></div>
      </div>
    </div>
  </section>

  <!-- 4. MCP Servers & Write-Locks -->
  <section id="panel-mcp" class="panel">
    <div class="card" style="margin-bottom:18px;">
      <h2>1-Click Starter Presets (Write-Lock Active by Default)</h2>
      <p class="row-sub" style="margin-top:0;">Adds opt-in templates to <code>~/.perla/mcp_servers.json</code> without overwriting existing servers.</p>
      <div style="display:flex;gap:10px;flex-wrap:wrap;">
        <button type="button" class="primary" onclick="applyMcpPreset('google')">Apply Google Preset</button>
        <button type="button" class="primary" onclick="applyMcpPreset('mac')">Apply macOS Preset</button>
        <button type="button" onclick="loadMcp()">Refresh</button>
      </div>
    </div>
    <div class="card">
      <h2>Configured MCP Servers</h2>
      <div class="list" id="mcp-list"></div>
    </div>
  </section>

  <!-- 5. Meeting Transcripts -->
  <section id="panel-meetings" class="panel">
    <div class="grid-2">
      <div class="card">
        <h2>Saved Transcripts (~/.perla/meetings)</h2>
        <div class="list" id="meetings-list"></div>
      </div>
      <div class="card">
        <h2 id="meeting-viewer-title">Transcript Viewer</h2>
        <pre id="meeting-viewer-body">Select a meeting transcript on the left to read it safely.</pre>
      </div>
    </div>
  </section>

  <!-- 6. Secrets Setup (Write-Only) -->
  <section id="panel-secrets" class="panel">
    <div class="card">
      <h2>Write-Only Secrets Setup (~/.perla/secrets.env · 0600)</h2>
      <p class="row-sub" style="margin-top:0;">
        For your security, secret values are <strong>write-only</strong> and are never sent back over HTTP. Only Configured / Not set status is shown.
      </p>
      <div class="list" id="secrets-list"></div>
    </div>
  </section>

  <!-- 7. Voiceprint & Routines -->
  <section id="panel-voice" class="panel">
    <div class="card" id="voice-studio-card" style="margin-bottom:18px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:10px;flex-wrap:wrap;">
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <h2 style="margin:0;">Multi-Persona Voice Studio</h2>
            <span class="badge ok" id="active-persona-badge">Active: perla</span>
          </div>
          <div class="row-sub" id="personas-summary">Loading voice personas…</div>
        </div>
        <button type="button" onclick="loadPersonas()">Refresh</button>
      </div>
      <div class="list" id="personas-list" style="margin-bottom:16px;">
        <div class="row-sub">Loading voice personas…</div>
      </div>
      <div style="border-top:1px solid var(--border);padding-top:14px;">
        <h3 style="margin:0 0 8px;">Add Custom Persona</h3>
        <div class="inline-form">
          <input type="text" id="persona-name" placeholder="Name slug (e.g. jarvis_pro)" />
          <input type="text" id="persona-display-name" placeholder="Display name (e.g. Jarvis Pro)" />
          <input type="text" id="persona-description" placeholder="Short description..." />
        </div>
        <div class="inline-form">
          <input type="text" id="persona-prompt-prefix" placeholder="Tone instruction / prompt prefix (secrets automatically refused)..." />
        </div>
        <div class="inline-form">
          <input type="text" id="persona-edge-voice" placeholder="Edge voice (optional, e.g. en-IN-NeerjaExpressiveNeural)" />
          <input type="text" id="persona-rate" placeholder="Rate (e.g. +2%)" style="max-width:140px;" />
          <input type="text" id="persona-pitch" placeholder="Pitch (e.g. +0Hz)" style="max-width:140px;" />
          <input type="number" id="persona-exaggeration" min="0" max="1.5" step="0.05" placeholder="Exag (0.5)" style="max-width:130px;" />
          <button type="button" class="primary" id="persona-save-btn" onclick="saveCustomPersona()">Save Persona</button>
        </div>
      </div>
    </div>
    <div class="card" id="voice-preview-card" style="margin-bottom:18px;">
      <h2>Voice Studio Preview (Speech Cleaner &amp; Mode Prosody)</h2>
      <div class="row-sub" style="margin-bottom:10px;">Test how Perla cleans text and applies mode rate/pitch (max 140 chars, secrets automatically redacted).</div>
      <div class="inline-form">
        <input type="text" id="voice-preview-input" maxlength="140" placeholder="Type a short line to preview (e.g. Hey! Build green hai aur 2 tasks pending hain)..." />
        <select id="voice-preview-mode" style="width:auto;min-width:130px;">
          <option value="normal">Normal</option>
          <option value="brief">Brief</option>
          <option value="study">Study</option>
          <option value="focus">Focus</option>
        </select>
        <button type="button" class="primary" onclick="runVoicePreview()">Preview</button>
      </div>
      <div class="list" id="voice-preview-output"></div>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>Owner Voiceprint Lock</h2>
        <div id="voiceprint-box" class="list"></div>
        <div style="margin-top:12px;display:flex;gap:10px;flex-wrap:wrap;">
          <button type="button" class="danger" onclick="clearVoiceprint()">Clear Voiceprint</button>
          <button type="button" onclick="loadVoiceAndRoutines()">Refresh</button>
        </div>
      </div>
      <div class="card">
        <h2>Routines (~/.perla/routines.yaml)</h2>
        <div class="list" id="routines-list" style="margin-bottom:12px;"></div>
        <h3>Custom routines.yaml</h3>
        <pre id="routines-raw">No custom ~/.perla/routines.yaml file yet.</pre>
      </div>
    </div>
  </section>
</main>

<div class="toast" id="toast" role="status" aria-live="polite"></div>

<script>
const CSRF = document.querySelector('meta[name="perla-csrf"]').getAttribute('content');

function toast(msg, isErr = false) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.className = 'toast show' + (isErr ? ' error' : '');
  clearTimeout(window.__toastTimer);
  window.__toastTimer = setTimeout(() => { el.className = 'toast'; }, 3200);
}

function esc(str) {
  return String(str ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

async function api(path, opts = {}) {
  const headers = Object.assign({'Accept': 'application/json'}, opts.headers || {});
  if (opts.method && opts.method !== 'GET') {
    headers['X-Perla-CSRF'] = CSRF;
    if (opts.body && !headers['Content-Type']) headers['Content-Type'] = 'application/json';
  }
  const resp = await fetch(path, Object.assign({}, opts, { headers }));
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(data.error || ('HTTP ' + resp.status));
  return data;
}

// Theme toggle
const savedTheme = localStorage.getItem('perla-theme');
if (savedTheme === 'light' || savedTheme === 'dark') {
  document.documentElement.setAttribute('data-theme', savedTheme);
}
document.getElementById('theme-toggle').addEventListener('click', () => {
  const cur = document.documentElement.getAttribute('data-theme') || 'dark';
  const next = cur === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', next);
  localStorage.setItem('perla-theme', next);
});

// Tabs
document.querySelectorAll('nav button.tab').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('nav button.tab').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('section.panel').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    const tab = btn.dataset.tab;
    document.getElementById('panel-' + tab).classList.add('active');
    if (tab === 'overview') loadOverview();
    if (tab === 'mentor') loadMentorRadar();
    if (tab === 'memory') loadMemory();
    if (tab === 'tasks') loadTasks();
    if (tab === 'mcp') loadMcp();
    if (tab === 'meetings') loadMeetings();
    if (tab === 'secrets') loadSecrets();
    if (tab === 'voice') loadVoiceAndRoutines();
  });
});

async function loadOverview() {
  try {
    const data = await api('/api/overview');
    const lat = data.latency || {};
    const metrics = [
      { label: 'Active Backend', val: data.active_backend || 'agy', sub: 'STT: ' + (data.stt_engine || 'hybrid') + ' · TTS: ' + (data.tts_engine || 'edge') },
      { label: 'STT Median', val: lat.stt_ms ? (lat.stt_ms.median + ' ms') : '—', sub: (lat.count || 0) + ' recent turn(s)' },
      { label: 'LLM Median', val: lat.llm_ms ? (lat.llm_ms.median + ' ms') : '—', sub: lat.llm_ms ? ('avg ' + lat.llm_ms.avg + ' ms') : 'No turns yet' },
      { label: 'TTS First Audio', val: lat.tts_first_ms ? (lat.tts_first_ms.median + ' ms') : '—', sub: lat.total_ms ? ('total p50 ' + lat.total_ms.median + ' ms') : 'No turns yet' },
    ];
    document.getElementById('overview-metrics').innerHTML = metrics.map(m =>
      `<div class="card"><div class="row-sub">${esc(m.label)}</div><div class="metric-val">${esc(m.val)}</div><div class="metric-sub">${esc(m.sub)}</div></div>`
    ).join('');
    document.getElementById('doctor-checks').innerHTML = (data.checks || []).map(c =>
      `<div class="row"><div class="row-left"><div class="row-title">${esc(c.name)}</div><div class="row-sub">${esc(c.detail)}</div></div><span class="badge ${c.ok ? 'ok' : 'warn'}">${c.ok ? 'OK' : 'WARN'}</span></div>`
    ).join('');
    loadWorkers();
    loadJarvisTelemetry();
    loadSkills();
    loadConnectors();
    loadTelemetry();
    loadPlugins();
    loadClipboard();
    loadRag();
    loadTelegramChat();
    loadSessions();
    loadAutomations();
    loadModels();
  } catch (e) { toast(e.message, true); }
}

const SVG_NS = 'ht' + 'tp://www.w3.org/2000/svg';

function renderLatencySparkline(values) {
  const host = document.getElementById('telemetry-sparkline-host');
  const lbl = document.getElementById('telemetry-sparkline-label');
  if (!host) return;
  host.textContent = '';
  const nums = (Array.isArray(values) ? values : []).map(Number).filter(v => Number.isFinite(v) && v >= 0);
  if (!nums.length) {
    lbl.textContent = 'Recent turn total latency (ms) · No turns recorded yet';
    const empty = document.createElement('div');
    empty.className = 'row-sub';
    empty.textContent = 'Speak a voice turn to populate the offline latency sparkline.';
    host.appendChild(empty);
    return;
  }
  const minVal = Math.min(...nums);
  const maxVal = Math.max(...nums);
  lbl.textContent = `Recent ${nums.length} turn(s) · min ${minVal.toFixed(0)} ms · max ${maxVal.toFixed(0)} ms · latest ${nums[nums.length - 1].toFixed(0)} ms`;

  const w = 420;
  const h = 64;
  const pad = 6;
  const span = Math.max(1, maxVal - minVal);
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
  svg.setAttribute('class', 'sparkline-svg');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', 'Latency sparkline');

  const pts = nums.map((val, idx) => {
    const x = nums.length === 1 ? (w / 2) : (pad + (idx * (w - pad * 2)) / (nums.length - 1));
    const y = h - pad - ((val - minVal) / span) * (h - pad * 2);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  if (nums.length > 1) {
    const poly = document.createElementNS(SVG_NS, 'polyline');
    poly.setAttribute('fill', 'none');
    poly.setAttribute('stroke', 'currentColor');
    poly.setAttribute('stroke-width', '2.2');
    poly.setAttribute('stroke-linecap', 'round');
    poly.setAttribute('stroke-linejoin', 'round');
    poly.setAttribute('points', pts.join(' '));
    poly.style.color = 'var(--accent)';
    svg.appendChild(poly);
  }
  const lastPt = pts[pts.length - 1].split(',');
  const dot = document.createElementNS(SVG_NS, 'circle');
  dot.setAttribute('cx', lastPt[0]);
  dot.setAttribute('cy', lastPt[1]);
  dot.setAttribute('r', '3.5');
  dot.setAttribute('fill', 'var(--ok)');
  svg.appendChild(dot);

  host.appendChild(svg);
}

async function loadTelemetry() {
  try {
    const data = await api('/api/telemetry');
    const eng = data.engines || {};
    const lat = data.latency || {};
    const sumEl = document.getElementById('telemetry-summary');
    sumEl.textContent = `RSS ${data.rss_mb || 0} MB · Uptime ${data.uptime_seconds || 0}s · ${lat.count || 0} recent turn(s)`;

    const engEl = document.getElementById('telemetry-engines');
    engEl.textContent = '';
    const row = document.createElement('div');
    row.className = 'row';
    const left = document.createElement('div');
    left.className = 'row-left';
    const title = document.createElement('div');
    title.className = 'row-title';
    title.textContent = `Backend: ${eng.backend || 'agy'} · TTS: ${eng.tts || 'edge'} · STT: ${eng.stt || 'hybrid'}`;
    const sub = document.createElement('div');
    sub.className = 'row-sub';
    sub.textContent = `KWS: ${eng.kws || 'auto'} · Smart-Turn: ${eng.smart_turn ? 'enabled' : 'off'}`;
    left.appendChild(title);
    left.appendChild(sub);
    row.appendChild(left);
    engEl.appendChild(row);

    renderLatencySparkline(lat.recent_total_ms || []);
  } catch (e) { toast(e.message, true); }
}

async function loadPlugins() {
  try {
    const data = await api('/api/plugins');
    const items = Array.isArray(data.plugins) ? data.plugins : [];
    const sumEl = document.getElementById('plugins-summary');
    sumEl.textContent = `${data.count || 0} plugin(s) loaded · ${data.plugins_dir || '~/.perla/plugins'}`;

    const listEl = document.getElementById('plugins-list');
    listEl.textContent = '';
    if (!items.length) {
      const empty = document.createElement('div');
      empty.className = 'row-sub';
      empty.textContent = 'No custom plugins loaded. Add .py files to ~/.perla/plugins/.';
      listEl.appendChild(empty);
      return;
    }
    for (const p of items) {
      const row = document.createElement('div');
      row.className = 'row';
      const left = document.createElement('div');
      left.className = 'row-left';
      const title = document.createElement('div');
      title.className = 'row-title';
      title.textContent = String(p.name || p.filename || 'Plugin');
      const sub = document.createElement('div');
      sub.className = 'row-sub';
      sub.textContent = `${p.description || 'Custom plugin'} · ${p.filename || ''}`;
      left.appendChild(title);
      left.appendChild(sub);

      const badge = document.createElement('span');
      badge.className = 'badge ' + (p.remote_safe ? 'ok' : 'off');
      badge.textContent = p.remote_safe ? 'Remote-Safe' : 'Local-Only';

      row.appendChild(left);
      row.appendChild(badge);
      listEl.appendChild(row);
    }
  } catch (e) { toast(e.message, true); }
}

async function loadClipboard() {
  try {
    const data = await api('/api/clipboard?limit=15');
    const entries = Array.isArray(data.entries) ? data.entries : [];
    const sumEl = document.getElementById('clipboard-summary');
    sumEl.textContent = `${data.count || 0} redacted entry(s) in 24h rolling history`;

    const listEl = document.getElementById('clipboard-list');
    listEl.textContent = '';
    if (!entries.length) {
      const empty = document.createElement('div');
      empty.className = 'row-sub';
      empty.textContent = 'Clipboard history is empty.';
      listEl.appendChild(empty);
      return;
    }
    for (const e of entries) {
      const row = document.createElement('div');
      row.className = 'row';
      const left = document.createElement('div');
      left.className = 'row-left';
      const title = document.createElement('div');
      title.className = 'row-title';
      title.textContent = String(e.preview || '');
      const sub = document.createElement('div');
      sub.className = 'row-sub';
      const appPart = e.app_name ? (' · ' + String(e.app_name)) : '';
      sub.textContent = `#${e.id} · ${e.kind || 'text'}${appPart}`;
      left.appendChild(title);
      left.appendChild(sub);

      const badge = document.createElement('span');
      badge.className = 'badge ok';
      badge.textContent = String(e.kind || 'text');

      row.appendChild(left);
      row.appendChild(badge);
      listEl.appendChild(row);
    }
  } catch (e) { toast(e.message, true); }
}

async function clearClipboardHistory() {
  try {
    const data = await api('/api/clipboard/clear', { method: 'POST', body: '{}' });
    toast(`Cleared ${data.removed || 0} clipboard entry(s)`);
    loadClipboard();
  } catch (e) { toast(e.message, true); }
}

async function runVoicePreview() {
  const inp = document.getElementById('voice-preview-input');
  const modeSel = document.getElementById('voice-preview-mode');
  const outEl = document.getElementById('voice-preview-output');
  const text = (inp.value || '').trim();
  if (!text) { toast('Enter preview text first', true); return; }
  try {
    const data = await api('/api/voice/preview', {
      method: 'POST',
      body: JSON.stringify({ text, mode: modeSel.value || 'normal' }),
    });
    outEl.textContent = '';
    const row = document.createElement('div');
    row.className = 'row';
    const left = document.createElement('div');
    left.className = 'row-left';
    const title = document.createElement('div');
    title.className = 'row-title';
    title.textContent = String(data.spoken_text || '');
    const sub = document.createElement('div');
    sub.className = 'row-sub';
    sub.textContent = `Mode: ${data.mode} · Rate: ${data.rate} · Pitch: ${data.pitch} · Engine: ${data.engine} (${data.voice})`;
    left.appendChild(title);
    left.appendChild(sub);

    const badge = document.createElement('span');
    badge.className = 'badge ok';
    badge.textContent = data.played ? 'Played' : 'Preview Ready';

    row.appendChild(left);
    row.appendChild(badge);
    outEl.appendChild(row);
    toast('Voice preview ready');
  } catch (e) { toast(e.message, true); }
}

function formatChatTs(ts) {
  if (!ts) return '';
  try {
    const d = new Date(ts);
    if (!Number.isNaN(d.getTime())) {
      return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    }
  } catch (_) {}
  return String(ts);
}

async function loadTelegramChat() {
  try {
    const data = await api('/api/telegram/chat?limit=100');
    const st = data.status || {};
    const statusEl = document.getElementById('tg-chat-status');
    const routeMode = st.route_to_agy ? 'Smart: agy -> Brain' : 'Brain only';
    const stateLabel = st.enabled ? 'Enabled' : 'Disabled in config.yaml';
    const credLabel = st.configured ? 'Credentials set' : 'Credentials not set';
    statusEl.textContent = `${stateLabel} · ${credLabel} · ${routeMode} · ${data.count || 0} message(s)`;

    const listEl = document.getElementById('tg-chat-list');
    listEl.textContent = '';
    const msgs = Array.isArray(data.messages) ? data.messages : [];
    if (!msgs.length) {
      const empty = document.createElement('div');
      empty.className = 'row-sub';
      empty.textContent = 'No Telegram chat messages yet.';
      listEl.appendChild(empty);
      return;
    }

    for (const m of msgs) {
      const isIn = m.direction === 'in';
      const bubble = document.createElement('div');
      bubble.className = 'tg-bubble ' + (isIn ? 'tg-in' : 'tg-out');

      const meta = document.createElement('div');
      meta.className = 'tg-meta';

      const who = document.createElement('strong');
      who.textContent = isIn ? 'You' : 'Perla';
      meta.appendChild(who);

      const tsSpan = document.createElement('span');
      tsSpan.textContent = formatChatTs(m.ts);
      meta.appendChild(tsSpan);

      if (m.is_voice) {
        const vBadge = document.createElement('span');
        vBadge.className = 'badge voice';
        vBadge.textContent = 'Voice';
        meta.appendChild(vBadge);
      }

      const routeVal = String(m.route || 'local').toLowerCase();
      const rBadge = document.createElement('span');
      rBadge.className = 'badge ' + (
        routeVal === 'agy' ? 'route-agy' : (routeVal === 'brain' ? 'route-brain' : 'route-local')
      );
      rBadge.textContent = routeVal;
      meta.appendChild(rBadge);

      const body = document.createElement('div');
      body.className = 'tg-text';
      body.textContent = String(m.text || '');

      bubble.appendChild(meta);
      bubble.appendChild(body);
      listEl.appendChild(bubble);
    }
    listEl.scrollTop = listEl.scrollHeight;
  } catch (e) { toast(e.message, true); }
}

async function clearTelegramChat() {
  try {
    await api('/api/telegram/chat', { method: 'DELETE' });
    toast('Telegram chat history cleared');
    loadTelegramChat();
  } catch (e) { toast(e.message, true); }
}

async function loadSessions() {
  try {
    const data = await api('/api/sessions?limit=10');
    const sessions = Array.isArray(data.sessions) ? data.sessions : [];
    const watched = data.watched || null;
    const watchedSessions = Array.isArray(data.watched_sessions) ? data.watched_sessions : (watched ? [watched] : []);
    const watchedCount = Number(data.watched_count || watchedSessions.length || 0);
    const maxWatched = Number(data.max_watched || 5);
    const sumEl = document.getElementById('sessions-summary');
    const unwatchBtn = document.getElementById('sessions-unwatch-btn');
    const lastSumEl = document.getElementById('sessions-last-summary');

    const pinnedCount = sessions.filter(s => Boolean(s.pinned)).length;
    const pinnedNote = pinnedCount > 0 ? ` · ${pinnedCount} pinned` : '';

    if (watchedCount > 1) {
      sumEl.textContent = `Watching ${watchedCount}/${maxWatched} sessions · ${sessions.length} recent session(s)${pinnedNote}`;
      unwatchBtn.textContent = 'Unwatch All';
      unwatchBtn.style.display = '';
    } else if (watched) {
      sumEl.textContent = `Watching [${watched.kind}] #${watched.index} ${watched.title || watched.session_id} · ${sessions.length} recent session(s)${pinnedNote}`;
      unwatchBtn.textContent = 'Unwatch';
      unwatchBtn.style.display = '';
    } else {
      sumEl.textContent = `${sessions.length} recent agy/claude session(s)${pinnedNote} · Not watching any session`;
      unwatchBtn.style.display = 'none';
    }

    const lastSummary = String(data.last_summary || '').trim();
    if (lastSummary) {
      lastSumEl.textContent = lastSummary;
      lastSumEl.style.display = '';
    } else {
      lastSumEl.textContent = '';
      lastSumEl.style.display = 'none';
    }

    const listEl = document.getElementById('sessions-list');
    listEl.textContent = '';
    if (!sessions.length) {
      const empty = document.createElement('div');
      empty.className = 'row-sub';
      empty.textContent = 'No recent agy or claude sessions found yet.';
      listEl.appendChild(empty);
      return;
    }

    for (const s of sessions) {
      const row = document.createElement('div');
      row.className = 'row';

      const left = document.createElement('div');
      left.className = 'row-left';

      const title = document.createElement('div');
      title.className = 'row-title';
      title.textContent = (s.pinned ? '★ ' : '') + `#${s.index} ${s.title || s.session_id}`;
      left.appendChild(title);

      const sub = document.createElement('div');
      sub.className = 'row-sub';
      const activeTxt = s.active_recently ? ' · active' : '';
      sub.textContent = `${s.kind} · ${String(s.session_id || '').slice(0, 12)} · ${s.age || ''}${activeTxt}`;
      left.appendChild(sub);

      const actions = document.createElement('div');
      actions.style.display = 'flex';
      actions.style.alignItems = 'center';
      actions.style.gap = '6px';

      if (s.pinned) {
        const pBadge = document.createElement('span');
        pBadge.className = 'badge warn';
        pBadge.textContent = '★ Pinned';
        actions.appendChild(pBadge);
      }

      const kindBadge = document.createElement('span');
      kindBadge.className = 'badge ' + (s.kind === 'agy' ? 'route-agy' : 'route-brain');
      kindBadge.textContent = String(s.kind || 'session');
      actions.appendChild(kindBadge);

      const pinBtn = document.createElement('button');
      pinBtn.type = 'button';
      pinBtn.dataset.ref = String(s.session_id || s.index);
      pinBtn.dataset.pinned = s.pinned ? 'true' : 'false';
      pinBtn.textContent = s.pinned ? 'Unpin' : 'Pin';
      pinBtn.addEventListener('click', (ev) => {
        const btn = ev.currentTarget;
        togglePinSession(btn.dataset.ref, btn.dataset.pinned === 'true');
      });
      actions.appendChild(pinBtn);

      if (s.watched) {
        const wBadge = document.createElement('span');
        wBadge.className = 'badge ok';
        wBadge.textContent = 'Watching';
        actions.appendChild(wBadge);

        const unwOneBtn = document.createElement('button');
        unwOneBtn.type = 'button';
        unwOneBtn.dataset.ref = String(s.session_id || s.index);
        unwOneBtn.textContent = 'Stop';
        unwOneBtn.addEventListener('click', (ev) => unwatchSession(ev.currentTarget.dataset.ref));
        actions.appendChild(unwOneBtn);
      } else {
        const watchBtn = document.createElement('button');
        watchBtn.type = 'button';
        watchBtn.dataset.ref = String(s.session_id || s.index);
        watchBtn.textContent = 'Watch';
        watchBtn.addEventListener('click', (ev) => watchSession(ev.currentTarget.dataset.ref, false));
        actions.appendChild(watchBtn);

        if (watchedCount > 0 && watchedCount < maxWatched) {
          const addBtn = document.createElement('button');
          addBtn.type = 'button';
          addBtn.dataset.ref = String(s.session_id || s.index);
          addBtn.textContent = '+Watch';
          addBtn.addEventListener('click', (ev) => watchSession(ev.currentTarget.dataset.ref, true));
          actions.appendChild(addBtn);
        }
      }

      row.appendChild(left);
      row.appendChild(actions);
      listEl.appendChild(row);
    }
  } catch (e) { toast(e.message, true); }
}

async function watchSession(ref, add = false) {
  if (!ref) return;
  try {
    const data = await api('/api/sessions/watch', { method: 'POST', body: JSON.stringify({ ref, add: Boolean(add) }) });
    toast(add ? 'Added watched session' : 'Watching session');
    if (data && Array.isArray(data.sessions)) {
      loadSessions();
    }
  } catch (e) { toast(e.message, true); }
}

async function unwatchSession(ref = null) {
  try {
    const payload = ref ? { ref } : {};
    await api('/api/sessions/unwatch', { method: 'POST', body: JSON.stringify(payload) });
    toast(ref ? 'Stopped watching session' : 'Stopped watching all sessions');
    loadSessions();
  } catch (e) { toast(e.message, true); }
}

async function togglePinSession(ref, isPinned) {
  if (!ref) return;
  try {
    const endpoint = isPinned ? '/api/sessions/unpin' : '/api/sessions/pin';
    await api(endpoint, { method: 'POST', body: JSON.stringify({ ref }) });
    toast(isPinned ? 'Session unpinned' : 'Session pinned');
    loadSessions();
  } catch (e) { toast(e.message, true); }
}

async function loadAutomations() {
  try {
    const data = await api('/api/automations');
    const rules = Array.isArray(data.automations) ? data.automations : [];
    const sumEl = document.getElementById('automations-summary');
    const activeCount = rules.filter(r => r.enabled).length;
    sumEl.textContent = `${rules.length} automation(s) · ${activeCount} active · Say "har roz subah 9 baje weather aur todos telegram par bhej dena"`;

    const listEl = document.getElementById('automations-list');
    listEl.textContent = '';
    if (!rules.length) {
      const empty = document.createElement('div');
      empty.className = 'row-sub';
      empty.textContent = 'No scheduled automations yet.';
      listEl.appendChild(empty);
      return;
    }
    for (const r of rules) {
      const row = document.createElement('div');
      row.className = 'row';

      const left = document.createElement('div');
      left.className = 'row-left';

      const title = document.createElement('div');
      title.className = 'row-title';
      title.textContent = `#${r.id} ${r.name || 'Automation'}`;
      left.appendChild(title);

      const sub = document.createElement('div');
      sub.className = 'row-sub';
      const lastRun = r.last_run_date ? ` · last run ${r.last_run_date}` : '';
      sub.textContent = `${r.schedule_label || r.schedule_kind} · ${r.channel} · ${r.action_kind}${lastRun}`;
      left.appendChild(sub);

      const actions = document.createElement('div');
      actions.style.display = 'flex';
      actions.style.alignItems = 'center';
      actions.style.gap = '6px';

      const badge = document.createElement('span');
      badge.className = 'badge ' + (r.enabled ? 'ok' : 'off');
      badge.textContent = r.enabled ? 'Active' : 'Paused';
      actions.appendChild(badge);

      const toggleBtn = document.createElement('button');
      toggleBtn.type = 'button';
      toggleBtn.textContent = r.enabled ? 'Pause' : 'Resume';
      toggleBtn.addEventListener('click', () => toggleAutomation(Number(r.id)));
      actions.appendChild(toggleBtn);

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'danger';
      delBtn.textContent = 'Delete';
      delBtn.addEventListener('click', () => deleteAutomation(Number(r.id)));
      actions.appendChild(delBtn);

      row.appendChild(left);
      row.appendChild(actions);
      listEl.appendChild(row);
    }
  } catch (e) { toast(e.message, true); }
}

async function toggleAutomation(id) {
  try {
    await api('/api/automations/' + id + '/toggle', { method: 'POST', body: '{}' });
    toast('Automation #' + id + ' updated');
    loadAutomations();
  } catch (e) { toast(e.message, true); }
}

async function deleteAutomation(id) {
  try {
    await api('/api/automations/' + id, { method: 'DELETE' });
    toast('Automation #' + id + ' deleted');
    loadAutomations();
  } catch (e) { toast(e.message, true); }
}

let __modelsPollTimer = null;

async function loadModels() {
  try {
    const data = await api('/api/models');
    const models = Array.isArray(data.models) ? data.models : [];
    const downloading = Boolean(data.downloading);
    const installedCount = models.filter(m => m.installed).length;
    const sumEl = document.getElementById('models-summary');
    const setupAllBtn = document.getElementById('models-setup-all-btn');
    const prog = data.progress || {};

    if (downloading) {
      const pct = Number.isFinite(Number(prog.percent)) ? (' · ' + Number(prog.percent) + '%') : '';
      sumEl.textContent = (prog.message || 'Downloading & verifying SHA-256…') + pct;
      setupAllBtn.disabled = true;
      setupAllBtn.textContent = 'Downloading…';
    } else {
      const errNote = data.last_error ? (' · Last error: ' + String(data.last_error)) : '';
      sumEl.textContent = `${installedCount}/${models.length} installed · ${data.models_dir || '~/.perla/models'}${errNote}`;
      setupAllBtn.disabled = false;
      setupAllBtn.textContent = installedCount === models.length ? 'All Models Installed' : 'Activate Neural Pack (~56 MB)';
    }

    const listEl = document.getElementById('models-list');
    listEl.textContent = '';
    if (!models.length) {
      const empty = document.createElement('div');
      empty.className = 'row-sub';
      empty.textContent = 'No neural models configured.';
      listEl.appendChild(empty);
      return;
    }

    for (const m of models) {
      const row = document.createElement('div');
      row.className = 'row';

      const left = document.createElement('div');
      left.className = 'row-left';

      const title = document.createElement('div');
      title.className = 'row-title';
      title.textContent = String(m.name || m.key || 'Model');
      left.appendChild(title);

      const sub = document.createElement('div');
      sub.className = 'row-sub';
      sub.textContent = `${m.description || ''} · ${m.size_mb || 0} MB · ${m.license || ''}`;
      left.appendChild(sub);

      const actions = document.createElement('div');
      actions.style.display = 'flex';
      actions.style.alignItems = 'center';
      actions.style.gap = '6px';

      const badge = document.createElement('span');
      badge.className = 'badge ' + (m.installed ? 'ok' : 'off');
      badge.textContent = m.installed ? 'Installed' : 'Not Installed';
      actions.appendChild(badge);

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.dataset.key = String(m.cli_key || m.key || '');
      btn.disabled = downloading;
      btn.textContent = m.installed ? 'Re-verify' : 'Download';
      btn.addEventListener('click', (ev) => {
        const key = ev.currentTarget.dataset.key;
        if (key) setupModels([key], Boolean(m.installed));
      });
      actions.appendChild(btn);

      row.appendChild(left);
      row.appendChild(actions);
      listEl.appendChild(row);
    }

    clearTimeout(__modelsPollTimer);
    if (downloading) {
      __modelsPollTimer = setTimeout(() => loadModels(), 1200);
    }
  } catch (e) { toast(e.message, true); }
}

async function setupModels(keys = null, force = false) {
  try {
    const body = { force: Boolean(force) };
    if (Array.isArray(keys) && keys.length) body.models = keys;
    await api('/api/models/setup', { method: 'POST', body: JSON.stringify(body) });
    toast('Started SHA-256 verified neural model download');
    loadModels();
  } catch (e) { toast(e.message, true); }
}

async function loadRag() {
  try {
    const data = await api('/api/rag');
    const folders = (data.configured_folders && data.configured_folders.length)
      ? data.configured_folders
      : (data.indexed_folders || []);
    const el = document.getElementById('rag-summary');
    if (!folders.length && !(data.file_count > 0)) {
      el.textContent = '0 folders configured · Run perla-doctor --index-folder ~/Documents/Notes to index local files';
    } else {
      el.textContent = `${folders.length} folder(s) · ${data.file_count || 0} file(s) · ${data.chunk_count || 0} chunk(s) · ${data.db_size_mb || 0} MB`;
    }
  } catch (e) { toast(e.message, true); }
}

async function searchRag() {
  const q = document.getElementById('rag-search-input').value.trim();
  if (!q) return;
  try {
    const data = await api('/api/rag/search', { method: 'POST', body: JSON.stringify({ query: q, top_k: 5 }) });
    const hits = data.hits || [];
    const el = document.getElementById('rag-results');
    if (!hits.length) {
      el.innerHTML = '<div class="row-sub">No matching Second Brain snippets found.</div>';
      return;
    }
    el.innerHTML = hits.map(h => {
      const title = h.heading ? `${h.filename} · ${h.heading}` : h.filename;
      return `<div class="row"><div class="row-left"><div class="row-title">${esc(title)}</div><div class="row-sub">${esc(h.snippet)}</div></div><span class="badge ok">${esc(h.score)}</span></div>`;
    }).join('');
  } catch (e) { toast(e.message, true); }
}

async function reindexRag() {
  try {
    const data = await api('/api/rag/reindex', { method: 'POST', body: '{}' });
    toast(data.message || 'Second Brain re-indexed');
    loadRag();
  } catch (e) { toast(e.message, true); }
}

async function loadMemory() {
  try {
    const data = await api('/api/memory');
    document.getElementById('user-md-editor').value = data.user_md || '';
    document.getElementById('memory-md-editor').value = data.memory_md || '';
    renderMemoryFacts(data.facts || []);
  } catch (e) { toast(e.message, true); }
}

function renderMemoryFacts(facts) {
  const el = document.getElementById('mem-search-results');
  if (!facts.length) { el.innerHTML = '<div class="row-sub">No matching facts yet.</div>'; return; }
  el.innerHTML = facts.map(f =>
    `<div class="row"><div class="row-left"><div class="row-title">${esc(f.fact)}</div><div class="row-sub">${esc(f.created_at || '')}</div></div></div>`
  ).join('');
}

async function searchMemory() {
  const q = document.getElementById('mem-search-input').value.trim();
  try {
    const data = await api('/api/memory?q=' + encodeURIComponent(q));
    renderMemoryFacts(data.facts || []);
  } catch (e) { toast(e.message, true); }
}

async function addMemoryFact() {
  const inp = document.getElementById('mem-add-input');
  const fact = inp.value.trim();
  if (!fact) return;
  try {
    const data = await api('/api/memory/remember', { method: 'POST', body: JSON.stringify({ fact }) });
    inp.value = '';
    toast(data.message || 'Memory saved');
    loadMemory();
  } catch (e) { toast(e.message, true); }
}

async function saveMemoryDoc(kind) {
  const content = document.getElementById(kind === 'user' ? 'user-md-editor' : 'memory-md-editor').value;
  try {
    await api('/api/memory/' + kind, { method: 'POST', body: JSON.stringify({ content }) });
    toast((kind === 'user' ? 'USER.md' : 'MEMORY.md') + ' saved');
  } catch (e) { toast(e.message, true); }
}

async function loadTasks() {
  try {
    const data = await api('/api/tasks');
    const todos = data.todos || [];
    document.getElementById('todos-list').innerHTML = todos.length ? todos.map(t =>
      `<div class="row">
         <div class="row-left"><div class="row-title ${t.done ? 'done-text' : ''}">#${esc(t.id)} ${esc(t.text)}</div><div class="row-sub">${esc(t.created_at || '')}</div></div>
         <div style="display:flex;gap:6px;">
           <button type="button" onclick="toggleTodo(${Number(t.id)})">${t.done ? 'Undo' : 'Done'}</button>
           <button type="button" class="danger" onclick="deleteTodo(${Number(t.id)})">Delete</button>
         </div>
       </div>`
    ).join('') : '<div class="row-sub">No todos yet.</div>';
    const timers = data.timers || [];
    document.getElementById('timers-list').innerHTML = timers.length ? timers.map(tm =>
      `<div class="row"><div class="row-left"><div class="row-title">${esc(tm.label || 'Reminder')}</div><div class="row-sub">${esc(tm.fire_at_iso || '')}</div></div><span class="badge ${tm.upcoming ? 'ok' : 'off'}">${tm.upcoming ? 'Upcoming' : 'Elapsed'}</span></div>`
    ).join('') : '<div class="row-sub">No upcoming reminders or alarms.</div>';
  } catch (e) { toast(e.message, true); }
}

async function addTodo() {
  const inp = document.getElementById('todo-input');
  const text = inp.value.trim();
  if (!text) return;
  try {
    await api('/api/tasks/todos', { method: 'POST', body: JSON.stringify({ text }) });
    inp.value = '';
    toast('Todo added');
    loadTasks();
  } catch (e) { toast(e.message, true); }
}

async function toggleTodo(id) {
  try {
    await api('/api/tasks/todos/' + id + '/toggle', { method: 'POST', body: '{}' });
    loadTasks();
  } catch (e) { toast(e.message, true); }
}

async function deleteTodo(id) {
  try {
    await api('/api/tasks/todos/' + id, { method: 'DELETE' });
    toast('Todo deleted');
    loadTasks();
  } catch (e) { toast(e.message, true); }
}

async function loadMcp() {
  try {
    const data = await api('/api/mcp');
    const list = data.servers || [];
    document.getElementById('mcp-list').innerHTML = list.length ? list.map(s =>
      `<div class="row">
         <div class="row-left">
           <div class="row-title">${esc(s.name)} <span class="badge ok">Write-Lock Active</span></div>
           <div class="row-sub">${esc(s.command)} ${esc((s.args || []).join(' '))}</div>
         </div>
         <div style="display:flex;align-items:center;gap:8px;">
           <span class="badge ${s.disabled ? 'off' : 'ok'}">${s.disabled ? 'Disabled' : 'Enabled'}</span>
           <button type="button" data-name="${esc(s.name)}" data-disabled="${s.disabled ? 'true' : 'false'}" onclick="toggleMcp(this.dataset.name)">${s.disabled ? 'Enable' : 'Disable'}</button>
         </div>
       </div>`
    ).join('') : '<div class="row-sub">No MCP servers configured yet. Click a starter preset above.</div>';
  } catch (e) { toast(e.message, true); }
}

async function toggleMcp(name) {
  try {
    await api('/api/mcp/toggle', { method: 'POST', body: JSON.stringify({ name }) });
    toast('Updated ' + name);
    loadMcp();
  } catch (e) { toast(e.message, true); }
}

async function applyMcpPreset(preset) {
  try {
    const data = await api('/api/mcp/preset', { method: 'POST', body: JSON.stringify({ preset }) });
    toast(data.message || ('Applied ' + preset));
    loadMcp();
  } catch (e) { toast(e.message, true); }
}

async function loadMeetings() {
  try {
    const data = await api('/api/meetings');
    const files = data.meetings || [];
    document.getElementById('meetings-list').innerHTML = files.length ? files.map(m =>
      `<div class="row">
         <div class="row-left"><div class="row-title">${esc(m.name)}</div><div class="row-sub">${esc(m.size_bytes)} bytes</div></div>
         <button type="button" data-name="${esc(m.name)}" onclick="openMeeting(this.dataset.name)">Open</button>
       </div>`
    ).join('') : '<div class="row-sub">No meeting transcripts saved yet.</div>';
  } catch (e) { toast(e.message, true); }
}

async function openMeeting(name) {
  try {
    const data = await api('/api/meetings/' + encodeURIComponent(name));
    document.getElementById('meeting-viewer-title').textContent = data.name;
    document.getElementById('meeting-viewer-body').textContent = data.content || '';
  } catch (e) { toast(e.message, true); }
}

async function loadSecrets() {
  try {
    const data = await api('/api/secrets');
    const items = data.secrets || [];
    document.getElementById('secrets-list').innerHTML = items.map(s =>
      `<div class="row" style="flex-wrap:wrap;">
         <div class="row-left" style="min-width:210px;">
           <div class="row-title">${esc(s.key)}</div>
           <div class="row-sub"><span class="badge ${s.configured ? 'ok' : 'off'}">${s.configured ? ('Configured (' + esc(s.source) + ')') : 'Not set'}</span></div>
         </div>
         <div style="display:flex;gap:8px;flex:2;min-width:260px;">
           <input type="password" id="sec-${esc(s.key)}" placeholder="Enter new value (write-only)..." autocomplete="off" />
           <button type="button" class="primary" data-key="${esc(s.key)}" onclick="saveSecret(this.dataset.key)">Save</button>
           <button type="button" class="danger" data-key="${esc(s.key)}" onclick="clearSecret(this.dataset.key)">Clear</button>
         </div>
       </div>`
    ).join('');
  } catch (e) { toast(e.message, true); }
}

async function saveSecret(key) {
  const inp = document.getElementById('sec-' + key);
  const value = inp.value.trim();
  if (!value) { toast('Enter a value first', true); return; }
  try {
    await api('/api/secrets', { method: 'POST', body: JSON.stringify({ key, value }) });
    inp.value = '';
    toast(key + ' saved to secrets.env (0600)');
    loadSecrets();
  } catch (e) { toast(e.message, true); }
}

async function clearSecret(key) {
  try {
    await api('/api/secrets', { method: 'POST', body: JSON.stringify({ key, action: 'clear' }) });
    toast(key + ' cleared from secrets.env');
    loadSecrets();
  } catch (e) { toast(e.message, true); }
}

async function loadVoiceAndRoutines() {
  loadPersonas();
  try {
    const [vp, rt] = await Promise.all([api('/api/voiceprint'), api('/api/routines')]);
    document.getElementById('voiceprint-box').innerHTML = `
      <div class="row"><div class="row-left"><div class="row-title">Status</div><div class="row-sub">${vp.active ? 'Active & Enforcing Owner Voice' : (vp.enrolled ? 'Enrolled (enable wake.voiceprint_enabled in config.yaml)' : 'Not enrolled — run perla-doctor --enroll-voice')}</div></div><span class="badge ${vp.active ? 'ok' : 'off'}">${vp.enrolled ? 'Enrolled' : 'Unenrolled'}</span></div>
      <div class="row"><div class="row-left"><div class="row-title">Engine &amp; Threshold</div><div class="row-sub">${esc(vp.engine)} · threshold=${esc(vp.threshold)} · samples=${esc(vp.sample_count)}</div></div></div>
    `;
    const list = rt.routines || [];
    document.getElementById('routines-list').innerHTML = list.map(r =>
      `<div class="row"><div class="row-left"><div class="row-title">${esc(r.name)} ${r.custom ? '<span class="badge ok">Custom</span>' : '<span class="badge off">Built-in</span>'}</div><div class="row-sub">${esc((r.triggers || []).join(', '))}</div></div></div>`
    ).join('');
    document.getElementById('routines-raw').textContent = rt.raw_yaml || 'No custom ~/.perla/routines.yaml file yet.';
  } catch (e) { toast(e.message, true); }
}

async function clearVoiceprint() {
  try {
    await api('/api/voiceprint/clear', { method: 'POST', body: '{}' });
    toast('Voiceprint cleared');
    loadVoiceAndRoutines();
  } catch (e) { toast(e.message, true); }
}

// ------------------------------------------------------------------
// Senior SWE Mentor & Weakness Radar (100% XSS-safe DOM + Inline SVG)
// ------------------------------------------------------------------

function shortenPillarLabel(name) {
  const map = {
    'Concurrency & Async': 'Async & Conc',
    'Distributed Systems': 'Distributed',
    'Database Internals': 'DB Internals',
    'System Design & Scale': 'System Design',
    'Clean Architecture & APIs': 'Clean Arch',
    'Testing & Verification': 'Testing',
    'Debugging & Reliability': 'Reliability',
    'DSA & Security': 'DSA & Sec',
  };
  return map[name] || String(name || '');
}

function renderMentorRadarSvg(pillars) {
  const host = document.getElementById('mentor-radar-svg-host');
  if (!host) return;
  host.textContent = '';

  const list = Array.isArray(pillars) ? pillars : [];
  if (!list.length) {
    const empty = document.createElement('div');
    empty.className = 'row-sub';
    empty.textContent = 'Mentor radar disabled or no pillars seeded yet.';
    host.appendChild(empty);
    return;
  }

  const size = 400;
  const cx = 200;
  const cy = 200;
  const maxR = 128;
  const n = list.length;

  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${size} ${size}`);
  svg.setAttribute('class', 'mentor-radar-svg');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', '8-Pillar Senior SWE Elo Weakness Radar');

  function polarPoint(idx, radius) {
    const angle = (-Math.PI / 2) + (idx * 2 * Math.PI) / n;
    return [cx + radius * Math.cos(angle), cy + radius * Math.sin(angle)];
  }

  // Concentric reference rings (Elo 600, 900, 1200, 1600)
  const rings = [0.25, 0.5, 0.75, 1.0];
  for (const frac of rings) {
    const r = maxR * frac;
    const pts = [];
    for (let i = 0; i < n; i++) {
      const [x, y] = polarPoint(i, r);
      pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
    }
    const ringPoly = document.createElementNS(SVG_NS, 'polygon');
    ringPoly.setAttribute('points', pts.join(' '));
    ringPoly.setAttribute('fill', 'none');
    ringPoly.setAttribute('stroke', 'var(--border)');
    ringPoly.setAttribute('stroke-width', frac === 1.0 ? '1.4' : '1');
    svg.appendChild(ringPoly);
  }

  // Radial spokes + perimeter labels
  const dataPts = [];
  const vertices = [];
  for (let i = 0; i < n; i++) {
    const p = list[i];
    const [ex, ey] = polarPoint(i, maxR);
    const spoke = document.createElementNS(SVG_NS, 'line');
    spoke.setAttribute('x1', String(cx));
    spoke.setAttribute('y1', String(cy));
    spoke.setAttribute('x2', ex.toFixed(1));
    spoke.setAttribute('y2', ey.toFixed(1));
    spoke.setAttribute('stroke', 'var(--border)');
    spoke.setAttribute('stroke-width', '1');
    svg.appendChild(spoke);

    const elo = Number(p.avg_elo || 1000);
    const norm = Math.max(0.14, Math.min(1.0, (elo - 600) / 1000));
    const [dx, dy] = polarPoint(i, maxR * norm);
    dataPts.push(`${dx.toFixed(1)},${dy.toFixed(1)}`);
    vertices.push({ x: dx, y: dy, p, elo });

    const [lx, ly] = polarPoint(i, maxR + 28);
    const label = document.createElementNS(SVG_NS, 'text');
    label.setAttribute('x', lx.toFixed(1));
    label.setAttribute('y', ly.toFixed(1));
    label.setAttribute('fill', 'var(--muted)');
    label.setAttribute('font-size', '11');
    label.setAttribute('font-weight', '600');
    label.setAttribute('dominant-baseline', 'middle');
    const cosA = Math.cos((-Math.PI / 2) + (i * 2 * Math.PI) / n);
    if (cosA > 0.25) label.setAttribute('text-anchor', 'start');
    else if (cosA < -0.25) label.setAttribute('text-anchor', 'end');
    else label.setAttribute('text-anchor', 'middle');
    label.textContent = shortenPillarLabel(p.name);
    svg.appendChild(label);
  }

  // Filled Elo polygon
  const poly = document.createElementNS(SVG_NS, 'polygon');
  poly.setAttribute('points', dataPts.join(' '));
  poly.setAttribute('fill', 'var(--accent)');
  poly.setAttribute('fill-opacity', '0.22');
  poly.setAttribute('stroke', 'var(--accent)');
  poly.setAttribute('stroke-width', '2.2');
  svg.appendChild(poly);

  // Vertex markers with tooltips
  for (const v of vertices) {
    const dot = document.createElementNS(SVG_NS, 'circle');
    dot.setAttribute('cx', v.x.toFixed(1));
    dot.setAttribute('cy', v.y.toFixed(1));
    dot.setAttribute('r', '4.5');
    const color = (v.p.weak_point_count > 0 || v.elo < 950)
      ? 'var(--warn)'
      : (v.elo >= 1100 ? 'var(--ok)' : 'var(--accent-2)');
    dot.setAttribute('fill', color);
    dot.setAttribute('stroke', 'var(--bg-card)');
    dot.setAttribute('stroke-width', '1.5');
    const tip = document.createElementNS(SVG_NS, 'title');
    tip.textContent = `${v.p.name}: Elo ${v.elo.toFixed(0)} · R=${v.p.avg_retrievability_pct}% · Due ${v.p.due_count} · Weak ${v.p.weak_point_count}`;
    dot.appendChild(tip);
    svg.appendChild(dot);
  }

  host.appendChild(svg);
}

function renderMentorKpis(stats) {
  const host = document.getElementById('mentor-kpis');
  if (!host) return;
  host.textContent = '';
  const passPct = (stats && stats.pass_rate_7d !== null && stats.pass_rate_7d !== undefined)
    ? (Math.round(Number(stats.pass_rate_7d) * 100) + '%')
    : '—';
  const cards = [
    { label: 'Avg Elo Mastery', val: String(Math.round(Number(stats.avg_elo || 1000))), sub: `${stats.total_cards || 0} active FSRS-6 cards` },
    { label: 'Due Cards', val: String(stats.due_cards || 0), sub: `${stats.unresolved_weak_points || 0} unresolved weak point(s)` },
    { label: '7d Pass Rate', val: passPct, sub: `${stats.reviews_7d || 0} review(s) in last 7 days` },
    { label: 'Blind Spots', val: String(stats.blind_spots_count || 0), sub: 'Concepts with confidence bias > 0.25' },
  ];
  for (const m of cards) {
    const card = document.createElement('div');
    card.className = 'card';
    const lbl = document.createElement('div');
    lbl.className = 'row-sub';
    lbl.textContent = m.label;
    const val = document.createElement('div');
    val.className = 'metric-val';
    val.textContent = m.val;
    const sub = document.createElement('div');
    sub.className = 'metric-sub';
    sub.textContent = m.sub;
    card.appendChild(lbl);
    card.appendChild(val);
    card.appendChild(sub);
    host.appendChild(card);
  }
}

function renderMentorPillars(pillars) {
  const host = document.getElementById('mentor-pillar-list');
  if (!host) return;
  host.textContent = '';
  const list = Array.isArray(pillars) ? pillars : [];
  if (!list.length) {
    const empty = document.createElement('div');
    empty.className = 'row-sub';
    empty.textContent = 'No pillars available.';
    host.appendChild(empty);
    return;
  }
  for (const p of list) {
    const row = document.createElement('div');
    row.className = 'row';
    const left = document.createElement('div');
    left.className = 'row-left';
    const title = document.createElement('div');
    title.className = 'row-title';
    title.textContent = String(p.name || '');
    const sub = document.createElement('div');
    sub.className = 'row-sub';
    sub.textContent = `R=${p.avg_retrievability_pct}% · ${p.concept_count} concepts · ${p.due_count} due · ${p.weak_point_count} weak`;
    left.appendChild(title);
    left.appendChild(sub);

    const badge = document.createElement('span');
    badge.className = 'badge ' + (Number(p.avg_elo) < 950 || p.weak_point_count > 0 ? 'warn' : 'ok');
    badge.textContent = 'Elo ' + Math.round(Number(p.avg_elo || 1000));

    row.appendChild(left);
    row.appendChild(badge);
    host.appendChild(row);
  }
}

function renderMentorBlindSpots(items) {
  const host = document.getElementById('mentor-blind-spots');
  if (!host) return;
  host.textContent = '';
  const list = Array.isArray(items) ? items : [];
  if (!list.length) {
    const empty = document.createElement('div');
    empty.className = 'row-sub';
    empty.textContent = 'No overconfidence blind spots detected right now.';
    host.appendChild(empty);
    return;
  }
  for (const b of list) {
    const row = document.createElement('div');
    row.className = 'row';
    const left = document.createElement('div');
    left.className = 'row-left';
    const title = document.createElement('div');
    title.className = 'row-title';
    title.textContent = String(b.title || b.concept_id || '');
    const sub = document.createElement('div');
    sub.className = 'row-sub';
    sub.textContent = `${b.pillar || ''} · Elo ${Math.round(Number(b.elo_mastery || 1000))} · ${b.review_count || 0} review(s)`;
    left.appendChild(title);
    left.appendChild(sub);

    const badge = document.createElement('span');
    badge.className = 'badge danger';
    badge.textContent = `Bias +${Number(b.confidence_bias || 0).toFixed(2)}`;

    row.appendChild(left);
    row.appendChild(badge);
    host.appendChild(row);
  }
}

function renderMentorDueCards(cards) {
  const host = document.getElementById('mentor-due-cards');
  const subEl = document.getElementById('mentor-due-sub');
  if (!host) return;
  host.textContent = '';
  const list = Array.isArray(cards) ? cards : [];
  if (subEl) subEl.textContent = `${list.length} due card(s) shown`;

  if (!list.length) {
    const empty = document.createElement('div');
    empty.className = 'row-sub';
    empty.textContent = 'Sab FSRS-6 cards fresh hain! Koi due card abhi pending nahi hai.';
    host.appendChild(empty);
    return;
  }

  for (const c of list) {
    const item = document.createElement('div');
    item.className = 'mentor-card-item';

    const header = document.createElement('div');
    header.style.display = 'flex';
    header.style.justifyContent = 'space-between';
    header.style.alignItems = 'center';
    header.style.gap = '8px';
    header.style.flexWrap = 'wrap';

    const title = document.createElement('div');
    title.className = 'row-title';
    title.textContent = `#${c.id} · ${c.concept_title || c.concept_id}`;
    header.appendChild(title);

    const badge = document.createElement('span');
    badge.className = 'badge route-brain';
    badge.textContent = `${c.pillar || 'Core'} · Elo ${Math.round(Number(c.elo_mastery || 1000))}`;
    header.appendChild(badge);
    item.appendChild(header);

    const promptEl = document.createElement('div');
    promptEl.style.fontSize = '0.88rem';
    promptEl.textContent = String(c.prompt || '');
    item.appendChild(promptEl);

    const revealBox = document.createElement('div');
    revealBox.className = 'mentor-reveal-box';
    revealBox.style.display = 'none';

    const trickLine = document.createElement('div');
    const trickStrong = document.createElement('strong');
    trickStrong.textContent = 'Yaad Rakhne Ka Trick: ';
    trickLine.appendChild(trickStrong);
    trickLine.appendChild(document.createTextNode(String(c.memory_trick || '—')));
    revealBox.appendChild(trickLine);

    const modelLine = document.createElement('div');
    const modelStrong = document.createElement('strong');
    modelStrong.textContent = 'Mental Model: ';
    modelLine.appendChild(modelStrong);
    modelLine.appendChild(document.createTextNode(String(c.mental_model || '—')));
    revealBox.appendChild(modelLine);
    item.appendChild(revealBox);

    const bar = document.createElement('div');
    bar.className = 'mentor-btn-bar';

    const revealBtn = document.createElement('button');
    revealBtn.type = 'button';
    revealBtn.textContent = 'Reveal Trick & Model';
    revealBtn.addEventListener('click', () => {
      const hidden = revealBox.style.display === 'none';
      revealBox.style.display = hidden ? 'flex' : 'none';
      revealBtn.textContent = hidden ? 'Hide Answer' : 'Reveal Trick & Model';
    });
    bar.appendChild(revealBtn);

    const previews = c.interval_previews || {};
    const ratingDefs = [
      { rating: 1, label: 'Again', cls: 'mentor-btn-again' },
      { rating: 2, label: 'Hard', cls: 'mentor-btn-hard' },
      { rating: 3, label: 'Good', cls: 'mentor-btn-good' },
      { rating: 4, label: 'Easy', cls: 'mentor-btn-easy' },
    ];
    for (const rd of ratingDefs) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = rd.cls;
      const pv = previews[String(rd.rating)] ? ` (${previews[String(rd.rating)]})` : '';
      btn.textContent = `${rd.label}${pv}`;
      btn.addEventListener('click', () => gradeMentorCard(Number(c.id), rd.rating, bar));
      bar.appendChild(btn);
    }

    const snoozeBtn = document.createElement('button');
    snoozeBtn.type = 'button';
    snoozeBtn.textContent = 'Snooze 4h';
    snoozeBtn.addEventListener('click', () => snoozeMentorCard(Number(c.id), 4, bar));
    bar.appendChild(snoozeBtn);

    const suspBtn = document.createElement('button');
    suspBtn.type = 'button';
    suspBtn.className = 'danger';
    suspBtn.textContent = 'Suspend';
    suspBtn.addEventListener('click', () => suspendMentorCard(Number(c.id), true, bar));
    bar.appendChild(suspBtn);

    item.appendChild(bar);
    host.appendChild(item);
  }
}

function renderMentorWeakPoints(items) {
  const host = document.getElementById('mentor-weak-points');
  if (!host) return;
  host.textContent = '';
  const list = Array.isArray(items) ? items : [];
  if (!list.length) {
    const empty = document.createElement('div');
    empty.className = 'row-sub';
    empty.textContent = 'No unresolved weak points logged yet.';
    host.appendChild(empty);
    return;
  }
  for (const wp of list) {
    const row = document.createElement('div');
    row.className = 'row';
    const left = document.createElement('div');
    left.className = 'row-left';

    const title = document.createElement('div');
    title.className = 'row-title';
    title.textContent = String(wp.pattern || '');
    left.appendChild(title);

    const sub = document.createElement('div');
    sub.className = 'row-sub';
    sub.textContent = `${wp.concept_title || wp.concept_id} · sev ${wp.severity} · seen ${wp.occurrences}x`;
    left.appendChild(sub);

    const actions = document.createElement('div');
    actions.style.display = 'flex';
    actions.style.alignItems = 'center';
    actions.style.gap = '6px';

    const sevBadge = document.createElement('span');
    sevBadge.className = 'badge ' + (Number(wp.severity) >= 3 ? 'danger' : 'warn');
    sevBadge.textContent = `S${wp.severity}`;
    actions.appendChild(sevBadge);

    const resBtn = document.createElement('button');
    resBtn.type = 'button';
    resBtn.textContent = 'Resolve ✅';
    resBtn.addEventListener('click', () => resolveMentorWeakPoint(Number(wp.id), resBtn));
    actions.appendChild(resBtn);

    row.appendChild(left);
    row.appendChild(actions);
    host.appendChild(row);
  }
}

function renderMentorFriction(items) {
  const host = document.getElementById('mentor-friction-list');
  if (!host) return;
  host.textContent = '';
  const list = Array.isArray(items) ? items : [];
  if (!list.length) {
    const empty = document.createElement('div');
    empty.className = 'row-sub';
    empty.textContent = 'No pending work-friction suggestions.';
    host.appendChild(empty);
    return;
  }
  for (const f of list) {
    const row = document.createElement('div');
    row.className = 'row';
    const left = document.createElement('div');
    left.className = 'row-left';

    const title = document.createElement('div');
    title.className = 'row-title';
    title.textContent = `${f.concept_title || f.concept_id || 'Friction'} (${f.hit_count || 1}x)`;
    left.appendChild(title);

    const sub = document.createElement('div');
    sub.className = 'row-sub';
    sub.textContent = String(f.summary || '');
    left.appendChild(sub);

    const actions = document.createElement('div');
    actions.style.display = 'flex';
    actions.style.gap = '6px';

    const addBtn = document.createElement('button');
    addBtn.type = 'button';
    addBtn.className = 'primary';
    addBtn.textContent = 'Add Card ✅';
    addBtn.addEventListener('click', () => handleMentorFriction(Number(f.id), 'accept', actions));
    actions.appendChild(addBtn);

    const disBtn = document.createElement('button');
    disBtn.type = 'button';
    disBtn.className = 'danger';
    disBtn.textContent = 'Dismiss ❌';
    disBtn.addEventListener('click', () => handleMentorFriction(Number(f.id), 'dismiss', actions));
    actions.appendChild(disBtn);

    row.appendChild(left);
    row.appendChild(actions);
    host.appendChild(row);
  }
}

async function loadMentorRadar() {
  try {
    const data = await api('/api/mentor/radar');
    const subEl = document.getElementById('mentor-status-sub');
    if (!data.enabled) {
      if (subEl) subEl.textContent = 'Senior SWE Mentor is disabled in config.yaml (set mentor.enabled: true).';
      renderMentorKpis(data.stats || {});
      renderMentorRadarSvg([]);
      renderMentorPillars([]);
      renderMentorBlindSpots([]);
      renderMentorDueCards([]);
      renderMentorWeakPoints([]);
      renderMentorFriction([]);
      return;
    }
    const st = data.stats || {};
    if (subEl) {
      subEl.textContent = `Active · Avg Elo ${Math.round(Number(st.avg_elo || 1000))} · ${st.due_cards || 0} due · ${st.unresolved_weak_points || 0} weak point(s)`;
    }
    renderMentorKpis(st);
    renderMentorRadarSvg(data.pillars || []);
    renderMentorPillars(data.pillars || []);
    renderMentorBlindSpots(data.blind_spots || []);
    renderMentorDueCards(data.due_cards || []);
    renderMentorWeakPoints(data.weak_points || []);
    renderMentorFriction(data.friction_suggestions || []);
  } catch (e) { toast(e.message, true); }
}

async function withMentorButtonsDisabled(container, fn) {
  const btns = container
    ? (container.tagName === 'BUTTON' ? [container] : Array.from(container.querySelectorAll('button')))
    : [];
  for (const b of btns) b.disabled = true;
  try {
    return await fn();
  } finally {
    for (const b of btns) b.disabled = false;
  }
}

async function gradeMentorCard(cardId, rating, container) {
  return withMentorButtonsDisabled(container, async () => {
    try {
      const data = await api('/api/mentor/review', {
        method: 'POST',
        body: JSON.stringify({ card_id: cardId, rating }),
      });
      const rev = data.review || {};
      toast(`Logged · next review in ${rev.next_review_label || 'soon'} (Elo ${rev.elo_after || ''})`);
      await loadMentorRadar();
    } catch (e) { toast(e.message, true); }
  });
}

async function snoozeMentorCard(cardId, hours, container) {
  return withMentorButtonsDisabled(container, async () => {
    try {
      await api('/api/mentor/card', {
        method: 'POST',
        body: JSON.stringify({ action: 'snooze', card_id: cardId, hours }),
      });
      toast(`Snoozed card #${cardId} for ${hours}h`);
      await loadMentorRadar();
    } catch (e) { toast(e.message, true); }
  });
}

async function suspendMentorCard(cardId, suspend, container) {
  return withMentorButtonsDisabled(container, async () => {
    try {
      await api('/api/mentor/card', {
        method: 'POST',
        body: JSON.stringify({ action: suspend ? 'suspend' : 'unsuspend', card_id: cardId }),
      });
      toast(suspend ? `Suspended card #${cardId}` : `Unsuspended card #${cardId}`);
      await loadMentorRadar();
    } catch (e) { toast(e.message, true); }
  });
}

async function logMentorWeakPoint(btn) {
  const cidEl = document.getElementById('mentor-wp-concept');
  const patEl = document.getElementById('mentor-wp-pattern');
  const sevEl = document.getElementById('mentor-wp-severity');
  const concept_id = (cidEl.value || '').trim();
  const pattern = (patEl.value || '').trim();
  const severity = Number(sevEl.value || 2);
  if (!concept_id || !pattern) {
    toast('Concept ID aur pattern dono bharo', true);
    return;
  }
  const submitBtn = btn || document.getElementById('mentor-wp-submit-btn');
  return withMentorButtonsDisabled(submitBtn, async () => {
    try {
      await api('/api/mentor/weak-point', {
        method: 'POST',
        body: JSON.stringify({ action: 'log', concept_id, pattern, severity }),
      });
      patEl.value = '';
      toast('Weak point logged + targeted FSRS card added');
      await loadMentorRadar();
    } catch (e) { toast(e.message, true); }
  });
}

async function resolveMentorWeakPoint(weakPointId, container) {
  return withMentorButtonsDisabled(container, async () => {
    try {
      await api('/api/mentor/weak-point', {
        method: 'POST',
        body: JSON.stringify({ action: 'resolve', weak_point_id: weakPointId }),
      });
      toast(`Resolved weak point #${weakPointId}`);
      await loadMentorRadar();
    } catch (e) { toast(e.message, true); }
  });
}

async function handleMentorFriction(suggestionId, action, container) {
  return withMentorButtonsDisabled(container, async () => {
    try {
      await api('/api/mentor/friction', {
        method: 'POST',
        body: JSON.stringify({ action, suggestion_id: suggestionId }),
      });
      toast(action === 'accept' ? 'FSRS-6 card created from friction!' : 'Friction suggestion dismissed');
      await loadMentorRadar();
    } catch (e) { toast(e.message, true); }
  });
}

let __workersPollTimer = null;
let __lastHeartbeatWorkersActive = null;

function updateWorkersActiveBadge(activeCount) {
  const badge = document.getElementById('workers-active-badge');
  const cancelAllBtn = document.getElementById('workers-cancel-all-btn');
  const count = Math.max(0, Number.isFinite(Number(activeCount)) ? Number(activeCount) : 0);
  if (badge) {
    badge.textContent = count > 0 ? (count + ' active') : '0 active';
    badge.className = 'badge ' + (count > 0 ? 'ok' : 'off');
  }
  if (cancelAllBtn) {
    cancelAllBtn.disabled = count <= 0;
  }
}

function formatWorkerElapsed(task) {
  if (!task || typeof task !== 'object') return '';
  const rawSec = task.elapsed_seconds !== undefined ? task.elapsed_seconds : task.elapsed_s;
  const num = Number(rawSec);
  if (rawSec !== null && rawSec !== undefined && Number.isFinite(num) && num >= 0) {
    return num >= 60 ? (Math.floor(num / 60) + 'm ' + (num % 60).toFixed(0) + 's') : (num.toFixed(1) + 's');
  }
  return '';
}

function workerStatusBadgeClass(status) {
  const st = String(status || '').toLowerCase();
  if (st === 'running') return 'badge ok';
  if (st === 'queued' || st === 'pending') return 'badge warn';
  if (st === 'completed' || st === 'done' || st === 'succeeded') return 'badge route-local';
  if (st === 'failed' || st === 'error' || st === 'timeout') return 'badge danger';
  return 'badge off';
}

function renderWorkersList(data) {
  const sumEl = document.getElementById('workers-summary');
  const listEl = document.getElementById('workers-list');
  const cancelAllBtn = document.getElementById('workers-cancel-all-btn');
  if (!listEl) return;

  const available = Boolean(data && data.available);
  const activeCount = Math.max(0, Number((data && data.active_count) || 0));
  const maxConcurrent = Math.max(0, Number((data && data.max_concurrent) || 0));
  const tasks = Array.isArray(data && data.tasks) ? data.tasks : [];

  updateWorkersActiveBadge(activeCount);
  if (cancelAllBtn) {
    cancelAllBtn.disabled = (!available || activeCount <= 0);
  }

  if (sumEl) {
    if (!available) {
      sumEl.textContent = 'Worker pool not attached (standalone dashboard mode)';
    } else {
      const capPart = maxConcurrent > 0 ? (' / max ' + maxConcurrent) : '';
      sumEl.textContent = activeCount + ' active' + capPart + ' · ' + tasks.length + ' task(s) tracked';
    }
  }

  listEl.textContent = '';
  if (!available) {
    const empty = document.createElement('div');
    empty.className = 'row-sub';
    empty.textContent = 'Start Perla live orchestrator to dispatch and monitor parallel background workers.';
    listEl.appendChild(empty);
    return;
  }
  if (!tasks.length) {
    const empty = document.createElement('div');
    empty.className = 'row-sub';
    empty.textContent = 'No background worker tasks yet.';
    listEl.appendChild(empty);
    return;
  }

  for (const t of tasks) {
    const row = document.createElement('div');
    row.className = 'row';
    row.style.flexWrap = 'wrap';

    const left = document.createElement('div');
    left.className = 'row-left';

    const taskIdRaw = t.task_id !== undefined ? t.task_id : t.id;
    const taskIdNum = Number(taskIdRaw);
    const hasNumericId = Number.isInteger(taskIdNum) && taskIdNum > 0;
    const statusStr = String(t.status || 'unknown').toLowerCase();
    const isActive = statusStr === 'running' || statusStr === 'queued' || statusStr === 'pending';

    const title = document.createElement('div');
    title.className = 'row-title';
    title.textContent = '#' + String(taskIdRaw ?? '?') + ' ' + String(t.title || 'Worker Task');
    left.appendChild(title);

    const metaParts = [];
    const elapsedTxt = formatWorkerElapsed(t);
    if (elapsedTxt) metaParts.push(elapsedTxt);
    const detailText = String(t.error || t.progress || t.summary || '').trim();
    if (detailText) metaParts.push(detailText);

    const sub = document.createElement('div');
    sub.className = 'row-sub';
    sub.textContent = metaParts.join(' · ') || 'Waiting for status update…';
    left.appendChild(sub);

    const actions = document.createElement('div');
    actions.style.display = 'flex';
    actions.style.alignItems = 'center';
    actions.style.gap = '6px';
    actions.style.flexWrap = 'wrap';

    if (t.kind) {
      const kindBadge = document.createElement('span');
      kindBadge.className = 'badge route-agy';
      kindBadge.textContent = String(t.kind);
      actions.appendChild(kindBadge);
    }

    if (t.worker_type) {
      const typeBadge = document.createElement('span');
      typeBadge.className = 'badge route-brain';
      typeBadge.textContent = String(t.worker_type);
      actions.appendChild(typeBadge);
    }

    const statusBadge = document.createElement('span');
    statusBadge.className = workerStatusBadgeClass(statusStr);
    statusBadge.textContent = statusStr;
    actions.appendChild(statusBadge);

    if (isActive && hasNumericId) {
      const cancelBtn = document.createElement('button');
      cancelBtn.type = 'button';
      cancelBtn.className = 'danger';
      cancelBtn.textContent = 'Cancel';
      cancelBtn.addEventListener('click', () => cancelWorkerTask(taskIdNum, cancelBtn));
      actions.appendChild(cancelBtn);
    }

    row.appendChild(left);
    row.appendChild(actions);
    listEl.appendChild(row);
  }
}

async function loadWorkers() {
  try {
    const data = await api('/api/workers');
    renderWorkersList(data);
    clearTimeout(__workersPollTimer);
    if (data && data.available && Number(data.active_count || 0) > 0) {
      __workersPollTimer = setTimeout(() => loadWorkers(), 2500);
    }
  } catch (e) { toast(e.message, true); }
}

async function cancelWorkerTask(taskId, btn) {
  if (btn) btn.disabled = true;
  try {
    const data = await api('/api/workers/' + encodeURIComponent(String(taskId)) + '/cancel', {
      method: 'POST',
      body: '{}',
    });
    toast(data.cancelled ? ('Cancelled worker #' + taskId) : ('Worker #' + taskId + ' is no longer active'));
    await loadWorkers();
  } catch (e) {
    if (btn) btn.disabled = false;
    toast(e.message, true);
  }
}

async function cancelAllWorkers() {
  const btn = document.getElementById('workers-cancel-all-btn');
  if (btn) btn.disabled = true;
  try {
    const data = await api('/api/workers/cancel-all', { method: 'POST', body: '{}' });
    toast('Cancelled ' + Number(data.cancelled_count || 0) + ' active worker(s)');
    await loadWorkers();
  } catch (e) {
    toast(e.message, true);
    await loadWorkers();
  }
}

let __lastHeartbeatPersona = null;

function updateActivePersonaBadge(activeName) {
  const badge = document.getElementById('active-persona-badge');
  if (!badge) return;
  const clean = String(activeName || 'perla').trim() || 'perla';
  badge.textContent = 'Active: ' + clean;
  badge.className = 'badge ok';
}

function renderPersonasList(data) {
  const sumEl = document.getElementById('personas-summary');
  const listEl = document.getElementById('personas-list');
  if (!listEl) return;

  const available = Boolean(data && data.available);
  const activeName = String((data && data.active) || 'perla');
  const voicesDir = String((data && data.voices_dir) || '').trim();
  const personas = Array.isArray(data && data.personas) ? data.personas : [];

  updateActivePersonaBadge(activeName);

  if (sumEl) {
    if (!available) {
      sumEl.textContent = 'Voice persona manager is unavailable';
    } else {
      const dirPart = voicesDir ? (' · Voices dir: ' + voicesDir) : '';
      sumEl.textContent = personas.length + ' persona(s) · Active: ' + activeName + dirPart;
    }
  }

  listEl.textContent = '';
  if (!available) {
    const empty = document.createElement('div');
    empty.className = 'row-sub';
    empty.textContent = 'Voice persona manager is not attached or installed.';
    listEl.appendChild(empty);
    return;
  }
  if (!personas.length) {
    const empty = document.createElement('div');
    empty.className = 'row-sub';
    empty.textContent = 'No voice personas configured yet.';
    listEl.appendChild(empty);
    return;
  }

  for (const p of personas) {
    const row = document.createElement('div');
    row.className = 'row';
    row.style.flexWrap = 'wrap';

    const left = document.createElement('div');
    left.className = 'row-left';

    const nameKey = String(p.name || '');
    const displayName = String(p.display_name || nameKey || 'Persona');
    const isCustom = Boolean(p.custom || p.is_custom);
    const isActive = Boolean(p.active) || (nameKey !== '' && nameKey === activeName);
    const description = String(p.description || '').trim();
    const edgeVoice = String(p.edge_voice || '').trim();
    const rate = String(p.rate || p.edge_rate || '+0%').trim();
    const pitch = String(p.pitch || p.edge_pitch || '+0Hz').trim();
    const hasRefWav = p.has_ref_audio !== undefined
      ? Boolean(p.has_ref_audio)
      : (p.has_ref_wav !== undefined
        ? Boolean(p.has_ref_wav)
        : (p.ref_wav_ready !== undefined
          ? Boolean(p.ref_wav_ready)
          : (p.ref_audio_exists !== undefined
            ? Boolean(p.ref_audio_exists)
            : Boolean(p.ref_audio_path || p.ref_wav_path || p.chatterbox_ref_audio))));

    const titleWrap = document.createElement('div');
    titleWrap.className = 'row-title';
    titleWrap.style.display = 'flex';
    titleWrap.style.alignItems = 'center';
    titleWrap.style.gap = '6px';
    titleWrap.style.flexWrap = 'wrap';

    const nameSpan = document.createElement('span');
    nameSpan.textContent = displayName;
    titleWrap.appendChild(nameSpan);

    const kindPill = document.createElement('span');
    kindPill.className = 'badge ' + (isCustom ? 'route-agy' : 'off');
    kindPill.textContent = isCustom ? 'Custom' : 'Built-in';
    titleWrap.appendChild(kindPill);

    if (isActive) {
      const actPill = document.createElement('span');
      actPill.className = 'badge ok';
      actPill.textContent = 'Active';
      titleWrap.appendChild(actPill);
    }
    left.appendChild(titleWrap);

    if (description) {
      const descEl = document.createElement('div');
      descEl.className = 'row-sub';
      descEl.textContent = description;
      left.appendChild(descEl);
    }

    const metaParts = [];
    if (edgeVoice) metaParts.push('Edge: ' + edgeVoice);
    metaParts.push('Rate: ' + rate);
    metaParts.push('Pitch: ' + pitch);
    if (p.chatterbox_exaggeration !== undefined && p.chatterbox_exaggeration !== null && Number.isFinite(Number(p.chatterbox_exaggeration))) {
      metaParts.push('Exag: ' + Number(p.chatterbox_exaggeration).toFixed(2));
    }

    const metaEl = document.createElement('div');
    metaEl.className = 'row-sub';
    metaEl.textContent = metaParts.join(' · ');
    left.appendChild(metaEl);

    const actions = document.createElement('div');
    actions.style.display = 'flex';
    actions.style.alignItems = 'center';
    actions.style.gap = '6px';
    actions.style.flexWrap = 'wrap';

    const wavBadge = document.createElement('span');
    wavBadge.className = 'badge ' + (hasRefWav ? 'ok' : 'off');
    wavBadge.textContent = hasRefWav ? 'Ref WAV Ready' : 'Default Voice';
    actions.appendChild(wavBadge);

    const activateBtn = document.createElement('button');
    activateBtn.type = 'button';
    activateBtn.className = isActive ? '' : 'primary';
    activateBtn.disabled = isActive || !nameKey;
    activateBtn.textContent = isActive ? 'Active' : 'Activate';
    activateBtn.addEventListener('click', () => selectPersona(nameKey, activateBtn));
    actions.appendChild(activateBtn);

    if (isCustom && nameKey) {
      const deleteBtn = document.createElement('button');
      deleteBtn.type = 'button';
      deleteBtn.className = 'danger';
      deleteBtn.textContent = 'Delete';
      deleteBtn.addEventListener('click', () => deleteCustomPersona(nameKey, deleteBtn));
      actions.appendChild(deleteBtn);
    }

    row.appendChild(left);
    row.appendChild(actions);
    listEl.appendChild(row);
  }
}

async function loadPersonas() {
  try {
    const data = await api('/api/personas');
    renderPersonasList(data);
  } catch (e) { toast(e.message, true); }
}

async function selectPersona(name, btn) {
  if (!name) return;
  if (btn) btn.disabled = true;
  try {
    const data = await api('/api/personas/select', {
      method: 'POST',
      body: JSON.stringify({ name }),
    });
    toast('Active persona: ' + String(data.active || name));
    if (data && data.summary) {
      renderPersonasList(data.summary);
    } else {
      await loadPersonas();
    }
  } catch (e) {
    if (btn) btn.disabled = false;
    toast(e.message, true);
  }
}

async function saveCustomPersona() {
  const nameEl = document.getElementById('persona-name');
  const displayEl = document.getElementById('persona-display-name');
  const descEl = document.getElementById('persona-description');
  const prefixEl = document.getElementById('persona-prompt-prefix');
  const voiceEl = document.getElementById('persona-edge-voice');
  const rateEl = document.getElementById('persona-rate');
  const pitchEl = document.getElementById('persona-pitch');
  const exagEl = document.getElementById('persona-exaggeration');
  const saveBtn = document.getElementById('persona-save-btn');

  const name = (nameEl && nameEl.value ? nameEl.value : '').trim();
  if (!name) {
    toast('Enter a persona name first', true);
    return;
  }

  const payload = {
    name,
    display_name: (displayEl && displayEl.value ? displayEl.value : '').trim(),
    description: (descEl && descEl.value ? descEl.value : '').trim(),
    prompt_prefix: (prefixEl && prefixEl.value ? prefixEl.value : '').trim(),
    edge_voice: (voiceEl && voiceEl.value ? voiceEl.value : '').trim(),
    rate: (rateEl && rateEl.value ? rateEl.value : '').trim(),
    pitch: (pitchEl && pitchEl.value ? pitchEl.value : '').trim(),
  };
  const rawExag = (exagEl && exagEl.value ? exagEl.value : '').trim();
  if (rawExag !== '') {
    const num = Number(rawExag);
    if (!Number.isFinite(num)) {
      toast('Exaggeration must be a valid number', true);
      return;
    }
    payload.chatterbox_exaggeration = num;
  }

  if (saveBtn) saveBtn.disabled = true;
  try {
    const data = await api('/api/personas/custom', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
    if (nameEl) nameEl.value = '';
    if (displayEl) displayEl.value = '';
    if (descEl) descEl.value = '';
    if (prefixEl) prefixEl.value = '';
    if (voiceEl) voiceEl.value = '';
    if (rateEl) rateEl.value = '';
    if (pitchEl) pitchEl.value = '';
    if (exagEl) exagEl.value = '';
    toast('Saved custom persona: ' + name);
    if (data && data.summary) {
      renderPersonasList(data.summary);
    } else {
      await loadPersonas();
    }
  } catch (e) {
    toast(e.message, true);
  } finally {
    if (saveBtn) saveBtn.disabled = false;
  }
}

async function deleteCustomPersona(name, btn) {
  if (!name) return;
  if (btn) btn.disabled = true;
  try {
    const data = await api('/api/personas/delete', {
      method: 'POST',
      body: JSON.stringify({ name }),
    });
    toast(data.deleted ? ('Deleted custom persona: ' + name) : ('Persona not found: ' + name));
    if (data && data.summary) {
      renderPersonasList(data.summary);
    } else {
      await loadPersonas();
    }
  } catch (e) {
    if (btn) btn.disabled = false;
    toast(e.message, true);
  }
}

// ------------------------------------------------------------------
// Intelligence Per Watt ($ Saved), Open Skills & Local Connectors
// (100% XSS-safe DOM: createElement + textContent only)
// ------------------------------------------------------------------

let __lastHeartbeatUsdSaved = null;
let __lastHeartbeatLocalPct = null;

function formatUsdSaved(val) {
  const num = Number(val || 0);
  if (!Number.isFinite(num) || num <= 0) return '$0.00';
  if (num < 0.01) return '$' + num.toFixed(4);
  return '$' + num.toFixed(2);
}

function updateJarvisHeartbeatKpis(usdSaved, localRatioPct) {
  const usdEl = document.getElementById('jarvis-kpi-usd');
  const pctEl = document.getElementById('jarvis-kpi-local-pct');
  const badgeEl = document.getElementById('jarvis-local-badge');
  const pct = Number.isFinite(Number(localRatioPct)) ? Number(localRatioPct) : 0;
  if (usdEl) usdEl.textContent = formatUsdSaved(usdSaved);
  if (pctEl) pctEl.textContent = pct.toFixed(1) + '%';
  if (badgeEl) {
    badgeEl.textContent = pct.toFixed(1) + '% local';
    badgeEl.className = 'badge ' + (pct >= 50 ? 'ok' : (pct > 0 ? 'warn' : 'off'));
  }
}

function renderJarvisTelemetry(data) {
  const sumEl = document.getElementById('jarvis-telemetry-summary');
  const localSubEl = document.getElementById('jarvis-kpi-local-sub');
  const turnsEl = document.getElementById('jarvis-kpi-turns');
  const hedgedEl = document.getElementById('jarvis-kpi-hedged');
  const latEl = document.getElementById('jarvis-kpi-latency');

  const usd = Number((data && data.estimated_usd_saved) || 0);
  const ratio = Number((data && data.local_ratio_pct) || 0);
  const totalTurns = Number((data && data.total_turns) || 0);
  const localTurns = Number((data && data.local_turns) || 0);
  const cloudTurns = Number((data && data.cloud_turns) || 0);
  const hedgedWins = Number((data && data.hedged_wins) || 0);
  const p50 = Number((data && data.latency_p50_ms) || 0);
  const p95 = Number((data && data.latency_p95_ms) || 0);

  updateJarvisHeartbeatKpis(usd, ratio);
  if (localSubEl) localSubEl.textContent = localTurns + ' local · ' + cloudTurns + ' cloud';
  if (turnsEl) turnsEl.textContent = String(totalTurns);
  if (hedgedEl) hedgedEl.textContent = 'Hedged Wins: ' + String(hedgedWins);
  if (latEl) {
    latEl.textContent = (p50 > 0 || p95 > 0)
      ? (Math.round(p50) + ' ms / ' + Math.round(p95) + ' ms')
      : '— / —';
  }
  if (sumEl) {
    sumEl.textContent = 'Saved ' + formatUsdSaved(usd) + ' · ' + ratio.toFixed(1) + '% local · ' + totalTurns + ' turn(s) · ' + hedgedWins + ' hedged win(s)';
  }
}

async function loadJarvisTelemetry() {
  try {
    const data = await api('/api/telemetry/savings');
    renderJarvisTelemetry(data);
  } catch (e) { toast(e.message, true); }
}

function renderSkillsList(data) {
  const sumEl = document.getElementById('skills-summary');
  const listEl = document.getElementById('skills-list');
  if (!listEl) return;

  const skills = Array.isArray(data && data.skills) ? data.skills : [];
  const safeCount = Number((data && data.safe_count) || 0);
  const quarCount = Number((data && data.quarantined_count) || 0);

  if (sumEl) {
    sumEl.textContent = safeCount + ' safe · ' + quarCount + ' quarantined';
  }

  listEl.textContent = '';
  if (!skills.length) {
    const empty = document.createElement('div');
    empty.className = 'row-sub';
    empty.textContent = 'No SKILL.md skills installed in ~/.perla/skills yet.';
    listEl.appendChild(empty);
    return;
  }

  for (const s of skills) {
    const row = document.createElement('div');
    row.className = 'row';
    row.style.flexWrap = 'wrap';

    const left = document.createElement('div');
    left.className = 'row-left';

    const nameKey = String(s.name || '');
    const isSafe = Boolean(s.safe) && String(s.trust_tier || 'local') === 'local';
    const findings = Array.isArray(s.findings) ? s.findings : [];

    const titleWrap = document.createElement('div');
    titleWrap.className = 'row-title';
    titleWrap.style.display = 'flex';
    titleWrap.style.alignItems = 'center';
    titleWrap.style.gap = '6px';
    titleWrap.style.flexWrap = 'wrap';

    const nameSpan = document.createElement('span');
    nameSpan.textContent = nameKey || 'skill';
    titleWrap.appendChild(nameSpan);

    const tierBadge = document.createElement('span');
    tierBadge.className = 'badge ' + (isSafe ? 'ok' : 'danger');
    tierBadge.textContent = isSafe ? 'local' : 'quarantined';
    titleWrap.appendChild(tierBadge);
    left.appendChild(titleWrap);

    const sub = document.createElement('div');
    sub.className = 'row-sub';
    if (!isSafe && findings.length) {
      sub.textContent = 'Blocked findings: ' + findings.map(f => String(f)).join('; ');
    } else {
      const desc = String(s.description || '').trim();
      const trigs = Array.isArray(s.triggers) && s.triggers.length
        ? ('Triggers: ' + s.triggers.map(t => String(t)).join(', '))
        : '';
      sub.textContent = [desc, trigs].filter(Boolean).join(' · ') || 'Local skill guidance';
    }
    left.appendChild(sub);

    const actions = document.createElement('div');
    actions.style.display = 'flex';
    actions.style.alignItems = 'center';
    actions.style.gap = '6px';

    if (nameKey) {
      const rmBtn = document.createElement('button');
      rmBtn.type = 'button';
      rmBtn.className = 'danger';
      rmBtn.textContent = 'Remove';
      rmBtn.addEventListener('click', () => removeSkill(nameKey, rmBtn));
      actions.appendChild(rmBtn);
    }

    row.appendChild(left);
    row.appendChild(actions);
    listEl.appendChild(row);
  }
}

async function loadSkills() {
  try {
    const data = await api('/api/skills');
    renderSkillsList(data);
  } catch (e) { toast(e.message, true); }
}

async function removeSkill(name, btn) {
  if (!name) return;
  if (btn) btn.disabled = true;
  try {
    const data = await api('/api/skills/remove', {
      method: 'POST',
      body: JSON.stringify({ name }),
    });
    toast(data.removed ? ('Removed skill: ' + name) : ('Skill not found: ' + name));
    if (data && data.summary) {
      renderSkillsList(data.summary);
    } else {
      await loadSkills();
    }
  } catch (e) {
    if (btn) btn.disabled = false;
    toast(e.message, true);
  }
}

function renderConnectorsList(data) {
  const sumEl = document.getElementById('connectors-summary');
  const listEl = document.getElementById('connectors-list');
  if (!listEl) return;

  const conns = (data && data.connectors && typeof data.connectors === 'object') ? data.connectors : {};
  const entries = [
    { key: 'apple_notes', label: 'Apple Notes', info: conns.apple_notes || null },
    { key: 'obsidian', label: 'Obsidian Vaults', info: conns.obsidian || null },
  ];

  let totalCached = 0;
  let availCount = 0;
  for (const item of entries) {
    if (item.info) {
      totalCached += Number(item.info.cached_docs || 0);
      if (item.info.enabled && item.info.available) availCount += 1;
    }
  }
  if (sumEl) {
    sumEl.textContent = availCount + '/2 ready · ' + totalCached + ' cached doc(s)';
  }

  listEl.textContent = '';
  for (const item of entries) {
    const info = item.info || {};
    const enabled = Boolean(info.enabled);
    const available = Boolean(info.available);
    const cached = Number(info.cached_docs || 0);
    const lastErr = String(info.last_error || '').trim();

    const row = document.createElement('div');
    row.className = 'row';

    const left = document.createElement('div');
    left.className = 'row-left';

    const title = document.createElement('div');
    title.className = 'row-title';
    title.textContent = item.label;
    left.appendChild(title);

    const sub = document.createElement('div');
    sub.className = 'row-sub';
    const meta = [cached + ' doc(s) mirrored'];
    if (item.key === 'obsidian' && Array.isArray(info.vault_dirs)) {
      meta.push(info.vault_dirs.length + ' vault(s)');
    }
    if (lastErr) meta.push('Error: ' + lastErr);
    sub.textContent = meta.join(' · ');
    left.appendChild(sub);

    const badge = document.createElement('span');
    if (enabled && available) {
      badge.className = 'badge ok';
      badge.textContent = 'Ready';
    } else if (enabled) {
      badge.className = 'badge warn';
      badge.textContent = 'Unavailable';
    } else {
      badge.className = 'badge off';
      badge.textContent = 'Disabled';
    }

    row.appendChild(left);
    row.appendChild(badge);
    listEl.appendChild(row);
  }
}

async function loadConnectors() {
  try {
    const data = await api('/api/connectors');
    renderConnectorsList(data);
  } catch (e) { toast(e.message, true); }
}

async function syncConnectors() {
  const btn = document.getElementById('connectors-sync-btn');
  if (btn) {
    btn.disabled = true;
    btn.textContent = 'Syncing…';
  }
  try {
    const data = await api('/api/connectors/sync', { method: 'POST', body: '{}' });
    const synced = Number(data.synced_docs || 0);
    const chunks = Number(data.total_indexed_chunks || 0);
    toast('Synced ' + synced + ' doc(s) into Second Brain (' + chunks + ' chunks)');
    if (data && data.status) {
      renderConnectorsList(data.status);
    } else {
      await loadConnectors();
    }
    loadRag();
  } catch (e) {
    toast(e.message, true);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = 'Sync Connectors';
    }
  }
}

// SSE Live Heartbeat
function connectSSE() {
  try {
    const es = new EventSource('/api/events');
    es.addEventListener('heartbeat', (ev) => {
      const dot = document.getElementById('sse-dot');
      const lbl = document.getElementById('sse-label');
      dot.className = 'dot';
      try {
        const d = JSON.parse(ev.data);
        const workersActive = Number(d.workers_active || 0);
        const workersPart = workersActive > 0 ? (' · ' + workersActive + ' worker(s)') : '';
        lbl.textContent = 'Live · ' + (d.backend || 'perla') + ' · ' + (d.pending_todos || 0) + ' todo(s)' + workersPart;
        updateWorkersActiveBadge(workersActive);
        if (__lastHeartbeatWorkersActive !== null && __lastHeartbeatWorkersActive !== workersActive) {
          loadWorkers();
        }
        __lastHeartbeatWorkersActive = workersActive;
        if (d.active_persona) {
          updateActivePersonaBadge(d.active_persona);
          if (__lastHeartbeatPersona !== null && __lastHeartbeatPersona !== d.active_persona) {
            loadPersonas();
          }
          __lastHeartbeatPersona = d.active_persona;
        }
        if (d.estimated_usd_saved !== undefined || d.local_ratio_pct !== undefined) {
          const usdVal = Number(d.estimated_usd_saved || 0);
          const pctVal = Number(d.local_ratio_pct || 0);
          updateJarvisHeartbeatKpis(usdVal, pctVal);
          if (
            (__lastHeartbeatUsdSaved !== null && __lastHeartbeatUsdSaved !== usdVal) ||
            (__lastHeartbeatLocalPct !== null && __lastHeartbeatLocalPct !== pctVal)
          ) {
            loadJarvisTelemetry();
          }
          __lastHeartbeatUsdSaved = usdVal;
          __lastHeartbeatLocalPct = pctVal;
        }
      } catch (_) {
        lbl.textContent = 'Live';
      }
    });
    es.onerror = () => {
      document.getElementById('sse-dot').className = 'dot off';
      document.getElementById('sse-label').textContent = 'Reconnecting…';
    };
  } catch (_) {}
}

loadOverview();
connectSSE();
</script>
</body>
</html>
"""


def render_dashboard_html(*, csrf_token: str, port: int) -> str:
    """Render the offline single-page Control Center HTML with per-process CSRF token."""
    return (
        _DASHBOARD_HTML_TEMPLATE.replace("__CSRF_TOKEN__", html.escape(csrf_token, quote=True))
        .replace("__PORT__", str(int(port)))
    )
