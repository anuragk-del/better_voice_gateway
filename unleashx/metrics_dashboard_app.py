"""Lightweight metrics dashboard — lives under ``unleashx`` so uvicorn does not import ``agents.services`` (which pulls STT/TTS/LLM factories and can OOM a small container)."""

import asyncio
import os
from datetime import datetime, timezone
from typing import Any, Dict

import httpx
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

app = FastAPI(title="UnleashX Metrics Dashboard", version="1.0.0")
security = HTTPBasic()

DASHBOARD_USER = os.getenv("DASHBOARD_USERNAME", "Lucifer")
DASHBOARD_PASS = os.getenv("DASHBOARD_PASSWORD", "Morningstar")
TARGET_TIMEOUT_SECS = float(os.getenv("METRICS_TARGET_TIMEOUT_SECS", "1.5"))
REQUEST_REFRESH_SECS = int(os.getenv("DASHBOARD_REFRESH_SECONDS", "10"))
# Where to proxy call-details lookups. The metrics dashboard does NOT open
# a MongoDB connection of its own — that would bloat the small container.
# Instead it calls the agent-api, which already has a warm connection pool.
AGENT_API_URL = os.getenv("AGENT_API_URL", "http://unleashx-agent-api:5656").rstrip("/")
CALL_DETAILS_TIMEOUT_SECS = float(os.getenv("CALL_DETAILS_TIMEOUT_SECS", "5.0"))

# Internal service names in docker-compose network.
DEFAULT_TARGETS = ",".join(
    [f"http://unleashx-connection-{idx}:{8000 + idx}" for idx in range(1, 14)]
)
TARGETS = [
    target.strip().rstrip("/")
    for target in os.getenv("METRICS_TARGETS", DEFAULT_TARGETS).split(",")
    if target.strip()
]

# ---------------------------------------------------------------------------
# Peak concurrency tracking
# ---------------------------------------------------------------------------
# These dicts record the running maximum concurrency observed per-container
# and per-agent, across every /api/metrics fetch. They live in memory on the
# dashboard process — simple, no extra storage, no impact on connection
# containers. Peaks survive indefinitely while the dashboard is up; they
# reset on dashboard restart or when /api/peaks/reset is hit.
#
# Container-level peak: max ``total_calls`` ever seen at each target URL,
# plus the timestamp when that peak occurred.
# Agent-level peak: max concurrent calls summed across all containers for
# each agent_id, plus the timestamp of that peak.
#
# Note: peaks are observed at sample points (every DASHBOARD_REFRESH_SECONDS,
# default 10s — plus any ad-hoc /api/metrics requests). A brief spike that
# fully rises and falls within a 10s window may be missed. For monitoring
# purposes this accuracy is generally sufficient; if you need per-event
# tracking, move this to connection-container side.
# ---------------------------------------------------------------------------
_peak_container_calls: Dict[str, Dict[str, Any]] = {}   # target_url -> {"peak": N, "at": iso_ts}
_peak_agent_concurrency: Dict[str, Dict[str, Any]] = {}  # agent_id -> {"peak": N, "at": iso_ts}
_peaks_since: str = datetime.now(timezone.utc).isoformat()


def _record_peak_container(target_url: str, current_calls: int, now_iso: str) -> None:
    """Update the running peak for a container if current_calls exceeds it."""
    prior = _peak_container_calls.get(target_url)
    if prior is None or current_calls > prior["peak"]:
        _peak_container_calls[target_url] = {"peak": int(current_calls), "at": now_iso}


def _record_peak_agent(agent_id: str, current_count: int, now_iso: str) -> None:
    """Update the running peak for an agent if current_count exceeds it."""
    prior = _peak_agent_concurrency.get(agent_id)
    if prior is None or current_count > prior["peak"]:
        _peak_agent_concurrency[agent_id] = {"peak": int(current_count), "at": now_iso}


@app.get("/health")
async def health() -> JSONResponse:
    """Liveness for Docker / load balancers (no auth)."""
    return JSONResponse(content={"status": "ok", "service": "metrics-dashboard"})


def _auth(credentials: HTTPBasicCredentials = Depends(security)) -> str:
    if credentials.username != DASHBOARD_USER or credentials.password != DASHBOARD_PASS:
        raise HTTPException(
            status_code=401,
            detail="Invalid credentials",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username


# ---------------------------------------------------------------------------
# Lifecycle stage classification (kept inline here so the dashboard stays
# decoupled from the ``agents.utils.lifecycle`` module — we don't want to
# import from ``agents`` at dashboard startup).
#
# Four canonical stages:
#   - initiated: call triggered, not yet connected (status in {initiated, triggered, webhook_received, ...})
#   - running:   call connected, audio flowing (status in {running, active, answer})
#   - finalizing: call ended, post-call work in progress (status == finalizing)
#   - terminal:  post-call work done (status in {user-ended, agent-ended, failed, busy, ...})
# ---------------------------------------------------------------------------
_STAGE_RUNNING = frozenset({"running", "active", "answer"})
_STAGE_INITIATED = frozenset({"initiated", "triggered"})
_STAGE_TERMINAL = frozenset({
    "user-ended", "agent-ended", "completed", "failed",
    "busy", "noanswer", "no-answer", "cancel", "cancelled",
    "ended", "hangup",
})


def _classify_stage(status: Any) -> str:
    """Bucket a raw status string into one of the 4 canonical stage labels."""
    s = str(status or "").strip().lower()
    if s in _STAGE_TERMINAL:
        return "terminal"
    if s == "finalizing":
        return "finalizing"
    if s in _STAGE_RUNNING:
        return "running"
    # initiated / triggered / webhook_received / unknown → initiated bucket
    return "initiated"


def _extract_agent_id(call_info: Dict[str, Any]) -> str:
    if not isinstance(call_info, dict):
        return "unknown"
    # Prefer top-level agent_id — the connection container's sweeper
    # (``_slim_active_call_entry``) preserves it here after stripping the heavy
    # ``full_agent_config`` dict to reclaim memory on stale entries.
    top_level = call_info.get("agent_id")
    if top_level is not None:
        return str(top_level)
    full_cfg = call_info.get("full_agent_config") or {}
    if isinstance(full_cfg, dict):
        call_data = full_cfg.get("callData") or {}
        if isinstance(call_data, dict):
            if call_data.get("agent_id") is not None:
                return str(call_data["agent_id"])
            metadata = call_data.get("metadata") or {}
            if isinstance(metadata, dict) and metadata.get("agent_id") is not None:
                return str(metadata["agent_id"])
    return "unknown"


async def _fetch_target(client: httpx.AsyncClient, base_url: str) -> Dict[str, Any]:
    calls_url = f"{base_url}/calls"
    health_url = f"{base_url}/health"
    runtime_url = f"{base_url}/runtime-metrics"
    result: Dict[str, Any] = {
        "target": base_url,
        "status": "down",
        "total_calls": 0,
        "agent_concurrency": {},
        "stage_counts": {"initiated": 0, "running": 0, "finalizing": 0, "terminal": 0},
        "agent_stage_counts": {},  # agent_id -> {"initiated": N, "running": N, ...}
        "process_rss_mb": None,
        "process_cpu_seconds": None,
        "estimated_mem_per_call_mb": None,
    }

    try:
        calls_resp, health_resp, runtime_resp = await asyncio.gather(
            client.get(calls_url, timeout=TARGET_TIMEOUT_SECS),
            client.get(health_url, timeout=TARGET_TIMEOUT_SECS),
            client.get(runtime_url, timeout=TARGET_TIMEOUT_SECS),
        )
        calls_resp.raise_for_status()
        health_resp.raise_for_status()
        runtime_resp.raise_for_status()

        calls_payload = calls_resp.json()
        runtime_payload = runtime_resp.json()
        active_calls = calls_payload.get("active_calls", {})
        if not isinstance(active_calls, dict):
            active_calls = {}

        per_agent: Dict[str, int] = {}
        stage_counts: Dict[str, int] = {"initiated": 0, "running": 0, "finalizing": 0, "terminal": 0}
        agent_stage_counts: Dict[str, Dict[str, int]] = {}
        for call_info in active_calls.values():
            agent_id = _extract_agent_id(call_info)
            per_agent[agent_id] = per_agent.get(agent_id, 0) + 1
            # Classify lifecycle stage from the entry's status field.
            stage = _classify_stage(call_info.get("status") if isinstance(call_info, dict) else None)
            stage_counts[stage] = stage_counts.get(stage, 0) + 1
            # Per-agent per-stage (for a detailed view if we ever want it).
            per_agent_bucket = agent_stage_counts.setdefault(
                agent_id, {"initiated": 0, "running": 0, "finalizing": 0, "terminal": 0}
            )
            per_agent_bucket[stage] = per_agent_bucket.get(stage, 0) + 1

        result["status"] = "up"
        result["service"] = health_resp.json().get("service", "telephony-bot")
        result["total_calls"] = int(calls_payload.get("total_calls", len(active_calls)))
        result["agent_concurrency"] = per_agent
        result["stage_counts"] = stage_counts
        result["agent_stage_counts"] = agent_stage_counts
        result["process_rss_mb"] = runtime_payload.get("process_rss_mb")
        result["process_cpu_seconds"] = runtime_payload.get("process_cpu_seconds")
        result["estimated_mem_per_call_mb"] = runtime_payload.get("estimated_mem_per_call_mb")
        result["container_id"] = runtime_payload.get("container_id", "unknown")
    except Exception as exc:
        result["error"] = str(exc)

    return result


@app.get("/api/metrics")
async def metrics_api(_: str = Depends(_auth)) -> JSONResponse:
    async with httpx.AsyncClient() as client:
        containers = await asyncio.gather(*[_fetch_target(client, target) for target in TARGETS])

    global_total = 0
    global_agents: Dict[str, int] = {}
    # Aggregate lifecycle-stage counts across all containers.
    global_stages: Dict[str, int] = {"initiated": 0, "running": 0, "finalizing": 0, "terminal": 0}
    # Per-agent breakdown: {agent_id: {"initiated": N, "running": N, "finalizing": N, "terminal": N}}
    global_agent_stages: Dict[str, Dict[str, int]] = {}
    up_targets = 0
    now_iso = datetime.now(timezone.utc).isoformat()

    for item in containers:
        if item.get("status") == "up":
            up_targets += 1
            total_calls = int(item.get("total_calls", 0))
            global_total += total_calls
            # Record per-container peak and attach current peak into the
            # container record so the UI can render it without a lookup.
            target_url = str(item.get("target") or "")
            if target_url:
                _record_peak_container(target_url, total_calls, now_iso)
                peak = _peak_container_calls.get(target_url) or {}
                item["peak_calls"] = int(peak.get("peak", total_calls))
                item["peak_calls_at"] = peak.get("at")
            for agent_id, count in item.get("agent_concurrency", {}).items():
                global_agents[agent_id] = global_agents.get(agent_id, 0) + int(count)
            # Sum per-stage counts from this container into the global buckets.
            for stage, cnt in (item.get("stage_counts") or {}).items():
                try:
                    global_stages[stage] = global_stages.get(stage, 0) + int(cnt)
                except (TypeError, ValueError):
                    pass
            # Sum per-agent per-stage counts.
            for agent_id, stages_map in (item.get("agent_stage_counts") or {}).items():
                dest = global_agent_stages.setdefault(
                    agent_id, {"initiated": 0, "running": 0, "finalizing": 0, "terminal": 0}
                )
                if isinstance(stages_map, dict):
                    for stage, cnt in stages_map.items():
                        try:
                            dest[stage] = dest.get(stage, 0) + int(cnt)
                        except (TypeError, ValueError):
                            pass

    # Record per-agent peaks using the summed concurrency across containers.
    for agent_id, count in global_agents.items():
        _record_peak_agent(str(agent_id), count, now_iso)

    # Attach per-agent peak info for UI rendering.
    agent_peaks_out: Dict[str, Dict[str, Any]] = {}
    for agent_id in global_agents.keys():
        peak = _peak_agent_concurrency.get(str(agent_id))
        if peak:
            agent_peaks_out[str(agent_id)] = peak

    payload = {
        "generated_at": now_iso,
        "targets_total": len(TARGETS),
        "targets_up": up_targets,
        "active_calls_total": global_total,
        # Lifecycle-stage breakdown: how many calls are currently in each stage
        # (initiated, running, finalizing, terminal). Aggregated across all
        # connection containers.
        "stage_counts": global_stages,
        # Per-agent lifecycle-stage breakdown: agent_id -> {stage: count, ...}.
        "agent_stage_counts": global_agent_stages,
        "agent_concurrency": dict(sorted(global_agents.items(), key=lambda kv: kv[1], reverse=True)),
        "agent_peak_concurrency": agent_peaks_out,
        "containers": containers,
        "peaks_tracking_since": _peaks_since,
        "refresh_seconds": REQUEST_REFRESH_SECS,
    }
    return JSONResponse(content=payload)


@app.post("/api/peaks/reset")
async def peaks_reset(_: str = Depends(_auth)) -> JSONResponse:
    """Clear in-memory peak trackers. Useful after a spike-test or to reset
    the "since" reference. Does not affect connection containers or any
    call-path state — this is dashboard-local observation history only."""
    global _peaks_since
    _peak_container_calls.clear()
    _peak_agent_concurrency.clear()
    _peaks_since = datetime.now(timezone.utc).isoformat()
    return JSONResponse(content={"status": "reset", "peaks_tracking_since": _peaks_since})


@app.get("/api/call-details/{call_id:path}")
async def call_details_api(call_id: str, _: str = Depends(_auth)) -> JSONResponse:
    """Thin proxy to the agent-api's call-details endpoint.

    The metrics dashboard deliberately does not hold its own MongoDB client
    (that would bloat a deliberately-small container). Instead we forward
    the lookup to the agent-api which has a warm connection pool. The
    dashboard only streams the response JSON through — no parsing, no
    retention — so per-request memory is O(response size) and is released
    as soon as the response is sent.
    """
    call_id_stripped = (call_id or "").strip()
    if not call_id_stripped:
        raise HTTPException(status_code=400, detail="call_id must not be empty")
    target = f"{AGENT_API_URL}/internal/call-details/{call_id_stripped}"
    try:
        # Use a short-lived client so connections don't pile up in the
        # dashboard process. This endpoint is only hit manually by a human
        # clicking "Get Details" so request volume is tiny.
        async with httpx.AsyncClient(timeout=CALL_DETAILS_TIMEOUT_SECS) as client:
            resp = await client.get(target)
        if resp.status_code != 200:
            return JSONResponse(
                status_code=resp.status_code,
                content={"status": "upstream_error", "code": resp.status_code, "body": resp.text[:500]},
            )
        return JSONResponse(content=resp.json())
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="agent-api timed out")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"agent-api unreachable: {e}")


@app.get("/call-details", response_class=HTMLResponse)
async def call_details_page(_: str = Depends(_auth)) -> str:
    """Dedicated page for fetching a single call record by id.

    The page is fully self-contained static HTML — no build step, no
    external JS, no client-side state beyond what's needed to render one
    record. Memory footprint on the dashboard process is zero beyond the
    response string (same envelope as the main dashboard page).
    """
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>UnleashX — Call Details</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #10131a; color: #e8ecf3; }}
    h2 {{ margin-top: 0; }}
    .row {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
    input[type="text"] {{ background: #1a2230; color: #e8ecf3; border: 1px solid #2a364a; border-radius: 8px; padding: 10px 12px; font-size: 14px; min-width: 360px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
    button {{ background: #2d7ff9; color: white; border: 0; border-radius: 8px; padding: 10px 14px; cursor: pointer; font-size: 14px; }}
    button.secondary {{ background: #4a5568; }}
    a.back {{ color: #a8b4c8; text-decoration: none; font-size: 13px; }}
    a.back:hover {{ text-decoration: underline; }}
    .status-pill {{ display: inline-block; padding: 4px 10px; border-radius: 14px; font-size: 12px; font-weight: 700; }}
    .status-initiated {{ background: #6b611e; color: #f4ebb9; }}
    .status-running {{ background: #1f5e3e; color: #c1f5da; }}
    .status-finalizing {{ background: #1a3e6b; color: #c1dcf5; }}
    .status-terminal {{ background: #4a4a4a; color: #d8d8d8; }}
    .card {{ background: #1a2230; border: 1px solid #2a364a; border-radius: 10px; padding: 14px 16px; margin-top: 14px; }}
    .kvgrid {{ display: grid; grid-template-columns: max-content 1fr; gap: 6px 16px; font-size: 13px; }}
    .kvkey {{ color: #a8b4c8; }}
    .kvval {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; word-break: break-all; }}
    pre.raw {{ background: #0b0e14; border: 1px solid #2a364a; border-radius: 8px; padding: 12px; max-height: 480px; overflow: auto; font-size: 12px; line-height: 1.5; margin-top: 10px; white-space: pre-wrap; word-break: break-word; }}
    .transcript-entry {{ padding: 8px 10px; border-left: 3px solid #2d7ff9; margin: 6px 0; background: #10131a; border-radius: 0 6px 6px 0; font-size: 13px; }}
    .transcript-entry.user {{ border-left-color: #c6c62e; }}
    .transcript-entry.assistant {{ border-left-color: #3bcf8e; }}
    .transcript-speaker {{ font-weight: 700; color: #a8b4c8; font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 2px; }}
    .transcript-text {{ color: #e8ecf3; }}
    .transcript-ts {{ color: #707a8c; font-size: 10px; margin-left: 8px; font-family: ui-monospace; }}
    .error {{ color: #ff6b6b; font-weight: 700; }}
    .muted {{ color: #a8b4c8; }}
    .section-title {{ font-size: 12px; color: #a8b4c8; text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 8px; font-weight: 700; }}
  </style>
</head>
<body>
  <p><a class="back" href="./">← Back to metrics dashboard</a></p>
  <h2>Call Details</h2>
  <p class="muted">Enter a <code>call_id</code> (public id e.g. <code>call_0de688f2558a</code>) or a <code>session_id</code> (internal, e.g. <code>ozonetel_5343efed92...</code>).</p>
  <div class="row">
    <input type="text" id="call_id_input" placeholder="call_XXXXXXXXXXXX" autocomplete="off" spellcheck="false" autofocus />
    <button onclick="fetchDetails()">Get Details</button>
    <button class="secondary" onclick="clearResult()">Clear</button>
  </div>
  <p id="msg" class="muted" style="margin-top:10px">&nbsp;</p>

  <div id="result"></div>

  <script>
    // Keep state minimal: no caching, no history, just render one response at a time.
    function apiUrl(id) {{
      const p = window.location.pathname;
      // Strip the "/call-details" page path to get the dashboard root, then
      // append the api path. Works under both "/" and nginx proxy prefixes.
      const base = p.replace(/\\/call-details\\/?$/, '') + '/';
      return base + 'api/call-details/' + encodeURIComponent(id);
    }}

    function escapeHtml(s) {{
      if (s === null || s === undefined) return '';
      return String(s)
        .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
    }}

    function fmtTs(s) {{
      if (!s) return '-';
      try {{ return new Date(s).toLocaleString(); }} catch (e) {{ return s; }}
    }}

    function statusPill(status) {{
      const s = String(status || '').toLowerCase();
      let cls = 'status-terminal';
      if (s === 'initiated' || s === 'triggered') cls = 'status-initiated';
      else if (s === 'running' || s === 'active' || s === 'answer') cls = 'status-running';
      else if (s === 'finalizing') cls = 'status-finalizing';
      return `<span class="status-pill ${{cls}}">${{escapeHtml(status || 'unknown')}}</span>`;
    }}

    function clearResult() {{
      document.getElementById('result').innerHTML = '';
      document.getElementById('msg').innerText = '';
      document.getElementById('call_id_input').value = '';
      document.getElementById('call_id_input').focus();
    }}

    function renderTranscript(transcript) {{
      if (!Array.isArray(transcript) || !transcript.length) {{
        return '<p class="muted">No transcript entries.</p>';
      }}
      return transcript.map(e => {{
        const speaker = String(e.speaker || e.role || 'unknown').toLowerCase();
        const text = e.text || e.content || '';
        const ts = e.timestamp ? ` <span class="transcript-ts">${{escapeHtml(fmtTs(e.timestamp))}}</span>` : '';
        const cls = (speaker === 'user' || speaker === 'customer') ? 'user'
                  : (speaker === 'assistant' || speaker === 'agent' || speaker === 'bot') ? 'assistant' : '';
        return `<div class="transcript-entry ${{cls}}">
          <div class="transcript-speaker">${{escapeHtml(speaker)}}${{ts}}</div>
          <div class="transcript-text">${{escapeHtml(text)}}</div>
        </div>`;
      }}).join('');
    }}

    function renderKV(obj, keys) {{
      const rows = [];
      for (const k of keys) {{
        const v = obj[k];
        if (v === undefined) continue;
        rows.push(`<div class="kvkey">${{escapeHtml(k)}}</div><div class="kvval">${{escapeHtml(typeof v === 'object' ? JSON.stringify(v) : v)}}</div>`);
      }}
      if (!rows.length) return '<p class="muted">(nothing to show)</p>';
      return '<div class="kvgrid">' + rows.join('') + '</div>';
    }}

    function renderCost(cost) {{
      if (!cost || typeof cost !== 'object') return '<p class="muted">No cost data.</p>';
      const rows = [];
      for (const svc of ['stt', 'llm', 'tts']) {{
        const c = cost[svc];
        if (!c || typeof c !== 'object') continue;
        const keys = Object.keys(c);
        rows.push(`<div class="kvkey">${{svc.toUpperCase()}}</div><div class="kvval">${{keys.map(k => `<b>${{escapeHtml(k)}}</b>: ${{escapeHtml(typeof c[k] === 'object' ? JSON.stringify(c[k]) : c[k])}}`).join(' &middot; ')}}</div>`);
      }}
      return '<div class="kvgrid">' + (rows.join('') || '<span class="muted">empty</span>') + '</div>';
    }}

    function renderCall(call) {{
      // Show-first, dump-last pattern: nice summary at top, raw JSON at bottom
      // in case anyone needs fields not in the summary.
      const summaryKeys = ['call_id', 'session_id', 'call_status', 'call_direction', 'agent_id',
                           'company_id', 'workspace_id', 'duration', 'billsec',
                           'from_number', 'to_number', 'start_time', 'end_time', 'disposition',
                           'call_logs_status_code', 'cost_webhooks_sent', 'recording_url'];
      const summary = renderKV(call, summaryKeys);

      const transcript = call.transcript || [];
      const costData = call.cost_data || {{}};
      const recordingUrls = call.recording_urls || {{}};
      const timeRecord = call.time_record || {{}};

      const recordingsHtml = Object.keys(recordingUrls).length
        ? '<div class="kvgrid">' + Object.entries(recordingUrls).map(([k, v]) =>
            `<div class="kvkey">${{escapeHtml(k)}}</div><div class="kvval">${{v ? `<a href="${{escapeHtml(v)}}" target="_blank" style="color:#6bb3ff">${{escapeHtml(v)}}</a>` : '<span class="muted">(none)</span>'}}</div>`
          ).join('') + '</div>'
        : '<p class="muted">No recording URLs.</p>';

      const timeHtml = Object.keys(timeRecord).length
        ? '<div class="kvgrid">' + Object.entries(timeRecord).map(([k, v]) =>
            `<div class="kvkey">${{escapeHtml(k)}}</div><div class="kvval">${{escapeHtml(fmtTs(v))}}</div>`
          ).join('') + '</div>'
        : '<p class="muted">No time record.</p>';

      return `
        <div class="card">
          <div class="section-title">Status & identifiers</div>
          <p style="margin-top:0">${{statusPill(call.call_status)}}</p>
          ${{summary}}
        </div>
        <div class="card">
          <div class="section-title">Cost data</div>
          ${{renderCost(costData)}}
        </div>
        <div class="card">
          <div class="section-title">Recording URLs</div>
          ${{recordingsHtml}}
        </div>
        <div class="card">
          <div class="section-title">Time record</div>
          ${{timeHtml}}
        </div>
        <div class="card">
          <div class="section-title">Transcript (${{transcript.length}} entries)</div>
          ${{renderTranscript(transcript)}}
        </div>
        <div class="card">
          <div class="section-title">Full raw record (MongoDB)</div>
          <pre class="raw">${{escapeHtml(JSON.stringify(call, null, 2))}}</pre>
        </div>
      `;
    }}

    async function fetchDetails() {{
      const id = document.getElementById('call_id_input').value.trim();
      const msg = document.getElementById('msg');
      const resultBox = document.getElementById('result');
      resultBox.innerHTML = '';
      if (!id) {{
        msg.innerHTML = '<span class="error">Please enter a call_id.</span>';
        return;
      }}
      msg.innerText = 'Fetching…';
      try {{
        const res = await fetch(apiUrl(id), {{ cache: 'no-store', credentials: 'same-origin' }});
        if (!res.ok) {{
          const body = await res.text();
          msg.innerHTML = `<span class="error">HTTP ${{res.status}}: ${{escapeHtml(body.slice(0, 200))}}</span>`;
          return;
        }}
        const data = await res.json();
        if (data.status !== 'found' || !data.call) {{
          msg.innerHTML = `<span class="error">No call record found for <code>${{escapeHtml(id)}}</code>.</span>`;
          return;
        }}
        msg.innerText = '';
        resultBox.innerHTML = renderCall(data.call);
      }} catch (err) {{
        msg.innerHTML = `<span class="error">Request failed: ${{escapeHtml(String(err))}}</span>`;
      }}
    }}

    // Allow pressing Enter in the input to submit.
    document.getElementById('call_id_input').addEventListener('keydown', (e) => {{
      if (e.key === 'Enter') fetchDetails();
    }});
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def dashboard(_: str = Depends(_auth)) -> str:
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>UnleashX Metrics Dashboard</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #10131a; color: #e8ecf3; }}
    .row {{ display: flex; gap: 16px; flex-wrap: wrap; }}
    .card {{ background: #1a2230; border: 1px solid #2a364a; border-radius: 10px; padding: 14px; min-width: 220px; }}
    .title {{ font-size: 13px; color: #a8b4c8; }}
    .value {{ font-size: 26px; font-weight: 700; margin-top: 4px; }}
    button {{ background: #2d7ff9; color: white; border: 0; border-radius: 8px; padding: 10px 14px; cursor: pointer; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 14px; }}
    th, td {{ text-align: left; padding: 10px; border-bottom: 1px solid #2a364a; font-size: 13px; }}
    .ok {{ color: #3bcf8e; font-weight: 700; }}
    .down {{ color: #ff6b6b; font-weight: 700; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
  </style>
</head>
<body>
  <h2>UnleashX Voice Metrics</h2>
  <p id="meta" class="title">Loading...</p>
  <div class="row">
    <div class="card"><div class="title">Active Calls (Total)</div><div class="value" id="active">-</div></div>
    <div class="card"><div class="title">Targets Up</div><div class="value" id="up">-</div></div>
    <div class="card"><div class="title">Refresh Interval</div><div class="value">{REQUEST_REFRESH_SECS}s</div></div>
  </div>
  <h3 style="margin-top:22px">Lifecycle Stage Breakdown (live)</h3>
  <div class="row">
    <div class="card" style="border-left:4px solid #c6c62e"><div class="title">Initiated (triggered, waiting to connect)</div><div class="value" id="stage_initiated">-</div></div>
    <div class="card" style="border-left:4px solid #3bcf8e"><div class="title">Running (audio flowing)</div><div class="value" id="stage_running">-</div></div>
    <div class="card" style="border-left:4px solid #2d7ff9"><div class="title">Finalizing (sending logs / cost / context)</div><div class="value" id="stage_finalizing">-</div></div>
  </div>
  <br />
  <button onclick="refreshNow()">Refresh Now</button>
  <button onclick="resetPeaks()" style="background:#8a4a9e;margin-left:8px">Reset Peaks</button>
  <button onclick="openCallDetails()" style="background:#3bcf8e;color:#10131a;margin-left:8px">Call Details</button>
  <p id="peakSince" class="title" style="margin-top:10px">Peaks tracked since: -</p>
  <h3>Agent-wise Concurrency</h3>
  <table id="agentTable"><thead><tr><th>Agent ID</th><th>Current</th><th>Initiated</th><th>Running</th><th>Finalizing</th><th>Peak</th><th>Peak At</th></tr></thead><tbody></tbody></table>
  <h3>Container Runtime Snapshot</h3>
  <table id="containerTable"><thead><tr><th>Target</th><th>Status</th><th>Current</th><th>Initiated</th><th>Running</th><th>Finalizing</th><th>Peak</th><th>Peak At</th><th>RSS MB</th><th>CPU s</th><th>MB/Call</th></tr></thead><tbody></tbody></table>

  <script>
    // Resolve /api/metrics against the directory of the current page. Without this, opening
    // .../metrics-dashboard (no trailing slash) makes "api/metrics" resolve to /api/metrics
    // (wrong host path → HTML 404/502), not .../metrics-dashboard/api/metrics.
    function metricsApiUrl() {{
      const p = window.location.pathname;
      const base = p.endsWith('/') ? p : p + '/';
      return base + 'api/metrics';
    }}
    async function loadData() {{
      try {{
        const url = metricsApiUrl();
        const res = await fetch(url, {{ cache: 'no-store', credentials: 'same-origin' }});
        const ct = res.headers.get('content-type') || '';
        const raw = await res.text();
        if (!res.ok) {{
          throw new Error('HTTP ' + res.status + ' on ' + url + ': ' + raw.slice(0, 180));
        }}
        if (!ct.includes('application/json')) {{
          throw new Error('Expected JSON from ' + url + ', got ' + ct + '. Start of body: ' + raw.slice(0, 160));
        }}
        const data = JSON.parse(raw);
        document.getElementById('active').innerText = data.active_calls_total ?? 0;
        document.getElementById('up').innerText = `${{data.targets_up}} / ${{data.targets_total}}`;
        document.getElementById('meta').innerText = `Last updated: ${{new Date(data.generated_at).toLocaleString()}}`;
        if (data.peaks_tracking_since) {{
          document.getElementById('peakSince').innerText =
            `Peaks tracked since: ${{new Date(data.peaks_tracking_since).toLocaleString()}}`;
        }}

        // Populate the 3 lifecycle-stage cards at the top (terminal removed —
        // a call in terminal state is released from active_calls almost
        // immediately so the count is always ~0, which was just visual noise).
        const stageCounts = data.stage_counts || {{}};
        document.getElementById('stage_initiated').innerText = stageCounts.initiated ?? 0;
        document.getElementById('stage_running').innerText = stageCounts.running ?? 0;
        document.getElementById('stage_finalizing').innerText = stageCounts.finalizing ?? 0;

        function fmtTs(iso) {{
          if (!iso) return '-';
          try {{ return new Date(iso).toLocaleString(); }} catch (e) {{ return iso; }}
        }}

        const agentBody = document.querySelector('#agentTable tbody');
        agentBody.innerHTML = '';
        const agents = Object.entries(data.agent_concurrency || {{}});
        const agentPeaks = data.agent_peak_concurrency || {{}};
        const agentStages = data.agent_stage_counts || {{}};
        if (!agents.length && Object.keys(agentPeaks).length === 0) {{
          agentBody.innerHTML = '<tr><td colspan="7">No active calls</td></tr>';
        }} else {{
          // Merge: show every agent that has either a current entry, a tracked peak, or a stage count.
          const mergedAgents = new Set(agents.map(([a,]) => a));
          Object.keys(agentPeaks).forEach(a => mergedAgents.add(a));
          Object.keys(agentStages).forEach(a => mergedAgents.add(a));
          const currentMap = Object.fromEntries(agents);
          const rows = Array.from(mergedAgents).map(a => {{
            const s = agentStages[a] || {{}};
            return {{
              agent: a,
              current: currentMap[a] ?? 0,
              initiated: s.initiated ?? 0,
              running: s.running ?? 0,
              finalizing: s.finalizing ?? 0,
              peak: (agentPeaks[a] && agentPeaks[a].peak) || 0,
              peakAt: (agentPeaks[a] && agentPeaks[a].at) || null,
            }};
          }});
          // Sort by peak desc, then current desc so the heaviest agents surface first.
          rows.sort((x, y) => (y.peak - x.peak) || (y.current - x.current));
          for (const row of rows) {{
            agentBody.innerHTML += `<tr>
              <td class="mono">${{row.agent}}</td>
              <td>${{row.current}}</td>
              <td>${{row.initiated}}</td>
              <td>${{row.running}}</td>
              <td>${{row.finalizing}}</td>
              <td><b>${{row.peak}}</b></td>
              <td class="title">${{fmtTs(row.peakAt)}}</td>
            </tr>`;
          }}
        }}

        const cBody = document.querySelector('#containerTable tbody');
        cBody.innerHTML = '';
        for (const c of data.containers || []) {{
          const statusCls = c.status === 'up' ? 'ok' : 'down';
          const peak = c.peak_calls ?? (c.total_calls ?? 0);
          const cStages = c.stage_counts || {{}};
          cBody.innerHTML += `<tr>
            <td class="mono">${{c.target}}</td>
            <td class="${{statusCls}}">${{c.status}}</td>
            <td>${{c.total_calls ?? 0}}</td>
            <td>${{cStages.initiated ?? 0}}</td>
            <td>${{cStages.running ?? 0}}</td>
            <td>${{cStages.finalizing ?? 0}}</td>
            <td><b>${{peak}}</b></td>
            <td class="title">${{fmtTs(c.peak_calls_at)}}</td>
            <td>${{c.process_rss_mb ?? '-'}}</td>
            <td>${{c.process_cpu_seconds ?? '-'}}</td>
            <td>${{c.estimated_mem_per_call_mb ?? '-'}}</td>
          </tr>`;
        }}
      }} catch (err) {{
        document.getElementById('meta').innerText = 'Failed to load metrics: ' + err;
      }}
    }}

    function refreshNow() {{ loadData(); }}
    function openCallDetails() {{
      // Resolve "call-details" against the directory of the current page so
      // this works whether the dashboard is mounted at "/" (dev) or under an
      // nginx proxy prefix like "/metrics-dashboard/" (prod). Open in same
      // tab — the details page has a "← Back" link.
      const p = window.location.pathname;
      const base = p.endsWith('/') ? p : p + '/';
      window.location.href = base + 'call-details';
    }}
    async function resetPeaks() {{
      if (!confirm('Clear all container and agent peak-concurrency history on the dashboard? (Does not affect calls.)')) return;
      try {{
        const p = window.location.pathname;
        const base = p.endsWith('/') ? p : p + '/';
        const res = await fetch(base + 'api/peaks/reset', {{
          method: 'POST', cache: 'no-store', credentials: 'same-origin'
        }});
        if (!res.ok) {{ alert('Reset failed: HTTP ' + res.status); return; }}
        loadData();
      }} catch (err) {{ alert('Reset failed: ' + err); }}
    }}
    loadData();
    setInterval(loadData, {REQUEST_REFRESH_SECS * 1000});
  </script>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8090)
