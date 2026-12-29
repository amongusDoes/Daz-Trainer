"""Lightweight activity & self-repair log + dark-mode dashboard for Daz-Trainer (Altare).

Stores recent sandbox runs and autonomous self-repair decisions in memory + a bounded
local file (/tmp/daz_activity.jsonl) so it uses ZERO Neon CU-hours.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()
_MAX_EVENTS = 150
_LOG_PATH = Path("/tmp/daz_activity.jsonl")
_EVENTS: deque[dict[str, Any]] = deque(maxlen=_MAX_EVENTS)


def _load_existing() -> None:
    try:
        if not _LOG_PATH.is_file():
            return
        lines = _LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines[-_MAX_EVENTS:]:
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    _EVENTS.append(obj)
            except Exception:
                continue
    except Exception:
        pass


_load_existing()


def record_activity(kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    event = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "epoch": time.time(),
        "kind": str(kind or "info").strip().lower(),
        **{k: v for k, v in (payload or {}).items() if k not in {"secret", "token", "api_key", "authorization"}},
    }
    with _LOCK:
        _EVENTS.appendleft(event)
        try:
            items = list(_EVENTS)[:_MAX_EVENTS]
            _LOG_PATH.write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in reversed(items)) + "\n",
                encoding="utf-8",
            )
        except Exception:
            pass
    return event


def get_activity_events(kind: str | None = None, limit: int = 80) -> list[dict[str, Any]]:
    with _LOCK:
        items = list(_EVENTS)
    if kind and kind != "all":
        k_low = kind.strip().lower()
        items = [x for x in items if str(x.get("kind") or "").lower() == k_low]
    return items[: max(1, min(150, int(limit)))]


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Daz Activity & Self-Repair Log</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; --ok:#3fb950; --err:#f85149; --accent:#58a6ff; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--fg); padding:16px; max-width:960px; margin-inline:auto; }
  header { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; border-bottom:1px solid var(--border); padding-bottom:12px; margin-bottom:16px; }
  h1 { font-size:1.25rem; margin:0; }
  .badges { display:flex; gap:8px; flex-wrap:wrap; font-size:0.8rem; }
  .badge { background:var(--card); border:1px solid var(--border); padding:4px 10px; border-radius:999px; color:var(--muted); }
  .badge.ok { border-color:var(--ok); color:var(--ok); }
  .tabs { display:flex; gap:8px; margin-bottom:14px; flex-wrap:wrap; align-items:center; }
  .tab { background:var(--card); border:1px solid var(--border); color:var(--muted); padding:6px 12px; border-radius:8px; cursor:pointer; font-size:0.85rem; }
  .tab.active { border-color:var(--accent); color:var(--fg); background:#1f2937; }
  .right { margin-left:auto; font-size:0.8rem; color:var(--muted); }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 14px; margin-bottom:10px; }
  .row { display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:6px; }
  .kind { font-size:0.72rem; font-weight:700; text-transform:uppercase; letter-spacing:.04em; padding:2px 8px; border-radius:6px; }
  .kind.sandbox { background:#1b3358; color:#79c0ff; }
  .kind.repair { background:#3b2e13; color:#f0b849; }
  .status.ok { color:var(--ok); font-weight:600; font-size:0.82rem; }
  .status.fail { color:var(--err); font-weight:600; font-size:0.82rem; }
  .ts { color:var(--muted); font-size:0.78rem; }
  pre { background:#0b0f14; border:1px solid #21262d; border-radius:6px; padding:8px 10px; overflow-x:auto; font-size:0.78rem; margin:6px 0 0; white-space:pre-wrap; word-break:break-word; color:#c9d1d9; }
  .empty { text-align:center; color:var(--muted); padding:40px 12px; border:1px dashed var(--border); border-radius:10px; }
  .meta { font-size:0.8rem; color:var(--muted); margin-top:4px; }
  code { background:#0b0f14; padding:1px 5px; border-radius:4px; font-size:0.82em; }
</style>
</head>
<body>
<header>
  <h1>Daz Sandbox &amp; Self-Repair Log</h1>
  <div class="badges" id="healthBadges"><span class="badge">Loading status…</span></div>
</header>
<div class="tabs">
  <button class="tab active" data-kind="all">All</button>
  <button class="tab" data-kind="sandbox">Sandbox Runs</button>
  <button class="tab" data-kind="repair">Self-Repairs</button>
  <span class="right" id="updatedAt">Auto-refreshes every 10s</span>
</div>
<div id="feed"><div class="empty">Loading activity…</div></div>
<script>
let currentKind = "all";
const esc = s => String(s ?? "").replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
document.querySelectorAll(".tab").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentKind = btn.dataset.kind;
    load();
  };
});
async function load() {
  try {
    const [hRes, aRes] = await Promise.all([
      fetch("/sandbox/health"),
      fetch("/activity/feed?kind=" + encodeURIComponent(currentKind) + "&limit=80")
    ]);
    const h = await hRes.json();
    const a = await aRes.json();
    const rts = Object.entries(h.runtimes || {}).filter(([,v]) => v).map(([k]) => k).join(", ");
    document.getElementById("healthBadges").innerHTML =
      `<span class="badge ${h.enabled && h.auth_configured ? "ok" : ""}">Sandbox: ${h.enabled && h.auth_configured ? "LIVE" : "LOCKED"}</span>` +
      `<span class="badge">Python ${esc(h.python_version || "?")}</span>` +
      `<span class="badge">/tmp free: ${esc(h.tmp_free_mb ?? "?")} MB</span>` +
      (rts ? `<span class="badge">${esc(rts)}</span>` : "");
    const events = a.events || [];
    const feed = document.getElementById("feed");
    if (!events.length) {
      feed.innerHTML = `<div class="empty">No ${currentKind === "all" ? "" : currentKind + " "}events recorded yet.</div>`;
    } else {
      feed.innerHTML = events.map(ev => {
        const ok = !!ev.ok;
        const kind = ev.kind === "repair" ? "repair" : "sandbox";
        const label = kind === "repair" ? `Self-Repair #${esc(ev.retry || 1)}` : `Sandbox Run ${esc((ev.run_id || "").slice(0,8))}`;
        let body = "";
        if (kind === "repair") {
          body = `<div class="meta">Failed: <code>${esc(ev.failed_action || "?")}</code> &rarr; Retried: <code>${esc(ev.next_action || "?")}</code></div>` +
                 (ev.error ? `<pre>Error: ${esc(ev.error)}</pre>` : "") +
                 (ev.user_request ? `<div class="meta">Ask: ${esc(ev.user_request)}</div>` : "");
        } else {
          body = (ev.command ? `<pre>$ ${esc(ev.command)}</pre>` : "") +
                 `<div class="meta">exit=${esc(ev.exit_code)} · ${esc(ev.duration_ms || 0)}ms` +
                 (ev.files && ev.files.length ? ` · files: ${esc(ev.files.join(", "))}` : "") + `</div>` +
                 (ev.stdout ? `<pre>${esc(ev.stdout)}</pre>` : "") +
                 (ev.stderr ? `<pre style="color:#ff9b95">${esc(ev.stderr)}</pre>` : "");
        }
        return `<div class="card"><div class="row"><span class="kind ${kind}">${label}</span><span class="status ${ok ? "ok" : "fail"}">${ok ? "OK" : "FAILED"}</span><span class="ts">${esc(ev.ts)}</span></div>${body}</div>`;
      }).join("");
    }
    document.getElementById("updatedAt").textContent = "Updated " + new Date().toLocaleTimeString();
  } catch (e) {
    document.getElementById("feed").innerHTML = `<div class="empty">Failed to load feed: ${esc(e)}</div>`;
  }
}
load();
setInterval(load, 10000);
</script>
</body>
</html>
"""
