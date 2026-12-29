"""Lightweight activity, self-repair & learned-lessons log + dark-mode dashboard (Altare).

Stores recent sandbox runs, self-repair retries, and verified fix lessons in memory +
bounded local JSONL files under /tmp so it uses ZERO Neon CU-hours.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()
_MAX_EVENTS = 150
_MAX_LESSONS = 40
_LOG_PATH = Path("/tmp/daz_activity.jsonl")
_LESSONS_PATH = Path("/tmp/daz_repair_lessons.jsonl")
_EVENTS: deque[dict[str, Any]] = deque(maxlen=_MAX_EVENTS)
_LESSONS: deque[dict[str, Any]] = deque(maxlen=_MAX_LESSONS)
_BLOCKED_KEYS = {"secret", "token", "api_key", "authorization"}
_TOKEN_RE = re.compile(r"[a-z0-9_]{3,}")
_STOPWORDS = {"the", "and", "for", "with", "not", "can", "from", "that", "this", "bad", "request", "error", "failed"}


def classify_error(err: str, action: str = "") -> str:
    txt = f"{action} {err}".lower()
    if any(k in txt for k in ("rich_message", "inputrichblock", "media", "photo", "video", "animation", "slideshow", "collage", "wrong file identifier", "webpage_curl_failed")):
        return "telegram_media"
    if any(k in txt for k in ("parse entities", "must be non-empty", "can't find field", "bad request", "chat_id", "invalid")):
        return "telegram_schema"
    if any(k in txt for k in ("too many requests", "retry_after", "429", "rate limit", "flood")):
        return "rate_limit"
    if any(k in txt for k in ("unauthorized", "forbidden", "permission", "401", "403", "not enough rights", "secret")):
        return "auth_permission"
    if any(k in txt for k in ("timeout", "timed out", "connection", "network", "dns", "502", "503", "504")):
        return "timeout_network"
    if any(k in txt for k in ("json", "syntaxerror", "decode", "parse_json", "unterminated")):
        return "syntax_json"
    if "sandbox" in txt or any(k in txt for k in ("traceback", "exit=", "command not found", "modulenotfound")):
        return "sandbox_exec"
    return "other"


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall((text or "").lower()) if t not in _STOPWORDS}


def _load_jsonl(path: Path, target: deque[dict[str, Any]], limit: int) -> None:
    try:
        if not path.is_file():
            return
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines[-limit:]:
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    target.append(obj)
            except Exception:
                continue
    except Exception:
        pass


_load_jsonl(_LOG_PATH, _EVENTS, _MAX_EVENTS)
_load_jsonl(_LESSONS_PATH, _LESSONS, _MAX_LESSONS)


def _save_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    try:
        path.write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in reversed(items)) + "\n",
            encoding="utf-8",
        )
    except Exception:
        pass


def record_activity(kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    k = str(kind or "info").strip().lower()
    clean = {kk: vv for kk, vv in (payload or {}).items() if kk.lower() not in _BLOCKED_KEYS}
    if k == "repair" and not clean.get("category"):
        clean["category"] = classify_error(str(clean.get("error") or ""), str(clean.get("failed_action") or ""))
    event = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "epoch": time.time(),
        "kind": k,
        **clean,
    }
    with _LOCK:
        _EVENTS.appendleft(event)
        _save_jsonl(_LOG_PATH, list(_EVENTS)[:_MAX_EVENTS])
        # Promote successful repairs into Lessons Playbook & track failure counts on matching lessons
        if k == "repair" and clean.get("error"):
            sig_action = str(clean.get("failed_action") or "").strip().lower()
            sig_err = str(clean.get("error") or "").strip()[:160]
            sig_fix = str(clean.get("fix_summary") or clean.get("next_action") or "").strip()[:240]
            cat = str(clean.get("category") or "other")
            ok = bool(clean.get("ok"))
            existing = next(
                (l for l in _LESSONS if l.get("action", "").lower() == sig_action and l.get("error_pattern", "").lower() == sig_err[:80].lower()),
                None,
            )
            if existing:
                if ok:
                    existing["hits"] = int(existing.get("hits", 1)) + 1
                    if sig_fix:
                        existing["fix"] = sig_fix
                else:
                    existing["fails"] = int(existing.get("fails", 0)) + 1
                existing["category"] = cat
                existing["ts"] = event["ts"]
                _save_jsonl(_LESSONS_PATH, list(_LESSONS)[:_MAX_LESSONS])
            elif ok:
                _LESSONS.appendleft({
                    "ts": event["ts"],
                    "action": str(clean.get("failed_action") or "?"),
                    "category": cat,
                    "error_pattern": sig_err[:120],
                    "fix": sig_fix,
                    "hits": 1,
                    "fails": 0,
                })
                _save_jsonl(_LESSONS_PATH, list(_LESSONS)[:_MAX_LESSONS])
    return event


def get_activity_events(kind: str | None = None, limit: int = 80, q: str = "") -> list[dict[str, Any]]:
    with _LOCK:
        items = list(_EVENTS)
    if kind and kind not in {"all", "lessons"}:
        k_low = kind.strip().lower()
        items = [x for x in items if str(x.get("kind") or "").lower() == k_low]
    if q:
        ql = q.strip().lower()
        items = [x for x in items if ql in json.dumps(x, ensure_ascii=False).lower()]
    return items[: max(1, min(150, int(limit)))]


def get_repair_lessons(action: str = "", error: str = "", q: str = "", limit: int = 20) -> list[dict[str, Any]]:
    with _LOCK:
        items = [dict(l) for l in _LESSONS]
    if q:
        ql = q.strip().lower()
        items = [l for l in items if ql in json.dumps(l, ensure_ascii=False).lower()]
    al = (action or "").strip().lower()
    err_toks = _tokens(error or "")
    cat = classify_error(error or "", action or "") if (error or action) else ""

    def _score(l: dict[str, Any]) -> tuple[float, int, float]:
        hits = int(l.get("hits", 1))
        fails = int(l.get("fails", 0))
        rate = hits / max(1, hits + fails)
        s = 0.0
        la = str(l.get("action") or "").lower()
        if al and (al == la or al in la or la in al):
            s += 3.0
        if cat and str(l.get("category") or "") == cat and cat != "other":
            s += 2.0
        if err_toks:
            lt = _tokens(str(l.get("error_pattern") or ""))
            overlap = len(err_toks & lt)
            if overlap:
                s += 4.0 * (overlap / max(1, len(err_toks)))
        return (s + rate * 0.5, hits, rate)

    for l in items:
        h = int(l.get("hits", 1))
        f = int(l.get("fails", 0))
        l["success_pct"] = round((h / max(1, h + f)) * 100)
    if al or err_toks:
        items.sort(key=_score, reverse=True)
    return items[: max(1, min(40, int(limit)))]


def get_stats() -> dict[str, Any]:
    with _LOCK:
        evs = list(_EVENTS)
        les = list(_LESSONS)
    sbx = [e for e in evs if e.get("kind") == "sandbox"]
    rep = [e for e in evs if e.get("kind") == "repair"]
    rep_ok = [e for e in rep if e.get("ok")]
    cats = Counter(str(e.get("category") or classify_error(str(e.get("error") or ""), str(e.get("failed_action") or ""))) for e in rep)
    avg_retries = round(sum(int(e.get("retry") or 1) for e in rep_ok) / len(rep_ok), 1) if rep_ok else 0.0
    return {
        "sandbox_runs": len(sbx),
        "sandbox_ok": sum(1 for e in sbx if e.get("ok")),
        "repair_attempts": len(rep),
        "repair_ok": len(rep_ok),
        "repair_rate_pct": round((len(rep_ok) / len(rep)) * 100) if rep else 100,
        "avg_retries_to_fix": avg_retries,
        "lessons_count": len(les),
        "by_category": dict(cats.most_common(6)),
    }


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Daz Activity & Self-Repair Log</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; --ok:#3fb950; --err:#f85149; --accent:#58a6ff; --warn:#f0b849; --purple:#bc8cff; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--fg); padding:16px; max-width:980px; margin-inline:auto; }
  header { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; border-bottom:1px solid var(--border); padding-bottom:12px; margin-bottom:14px; }
  h1 { font-size:1.25rem; margin:0; }
  .badges { display:flex; gap:8px; flex-wrap:wrap; font-size:0.78rem; }
  .badge { background:var(--card); border:1px solid var(--border); padding:4px 10px; border-radius:999px; color:var(--muted); }
  .badge.ok { border-color:var(--ok); color:var(--ok); }
  .stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:10px; margin-bottom:10px; }
  .stat { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:10px 12px; }
  .stat .num { font-size:1.35rem; font-weight:700; }
  .stat .lbl { font-size:0.75rem; color:var(--muted); margin-top:2px; }
  .catrow { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:12px; }
  .catpill { font-size:0.72rem; background:#1c2128; border:1px solid var(--border); color:#c9d1d9; padding:3px 9px; border-radius:999px; cursor:pointer; }
  .catpill:hover { border-color:var(--purple); color:var(--fg); }
  .tabs { display:flex; gap:8px; margin-bottom:14px; flex-wrap:wrap; align-items:center; }
  .tab { background:var(--card); border:1px solid var(--border); color:var(--muted); padding:6px 12px; border-radius:8px; cursor:pointer; font-size:0.85rem; }
  .tab.active { border-color:var(--accent); color:var(--fg); background:#1f2937; }
  input.search { background:var(--card); border:1px solid var(--border); color:var(--fg); padding:6px 10px; border-radius:8px; font-size:0.84rem; min-width:160px; }
  .right { margin-left:auto; font-size:0.78rem; color:var(--muted); display:flex; align-items:center; gap:8px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 14px; margin-bottom:10px; }
  .row { display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:6px; }
  .kind { font-size:0.72rem; font-weight:700; text-transform:uppercase; letter-spacing:.04em; padding:2px 8px; border-radius:6px; }
  .kind.sandbox { background:#1b3358; color:#79c0ff; }
  .kind.repair { background:#3b2e13; color:#f0b849; }
  .kind.lesson { background:#123823; color:#56d364; }
  .kind.cat { background:#2a1f3d; color:#d2a8ff; font-weight:600; }
  .status.ok { color:var(--ok); font-weight:600; font-size:0.82rem; }
  .status.fail { color:var(--err); font-weight:600; font-size:0.82rem; }
  .ts { color:var(--muted); font-size:0.78rem; }
  pre { background:#0b0f14; border:1px solid #21262d; border-radius:6px; padding:8px 10px; overflow-x:auto; font-size:0.78rem; margin:6px 0 0; white-space:pre-wrap; word-break:break-word; color:#c9d1d9; }
  .trail { font-size:0.76rem; color:#9ecbff; margin-top:6px; background:#0b1320; border:1px solid #1f3350; border-radius:6px; padding:6px 8px; }
  .empty { text-align:center; color:var(--muted); padding:36px 12px; border:1px dashed var(--border); border-radius:10px; }
  .meta { font-size:0.8rem; color:var(--muted); margin-top:4px; }
  code { background:#0b0f14; padding:1px 5px; border-radius:4px; font-size:0.82em; }
</style>
</head>
<body>
<header>
  <h1>Daz Sandbox &amp; Self-Repair Log</h1>
  <div class="badges" id="healthBadges"><span class="badge">Loading…</span></div>
</header>
<div class="stats" id="statsRow"></div>
<div class="catrow" id="catRow"></div>
<div class="tabs">
  <button class="tab active" data-kind="all">All</button>
  <button class="tab" data-kind="sandbox">Sandbox Runs</button>
  <button class="tab" data-kind="repair">Self-Repairs</button>
  <button class="tab" data-kind="lessons">Learned Fixes</button>
  <input class="search" id="searchBox" placeholder="Filter logs & fixes…">
  <span class="right"><span id="updatedAt">Auto-refresh 10s</span> <button class="tab" id="refreshBtn">↻</button></span>
</div>
<div id="feed"><div class="empty">Loading activity…</div></div>
<script>
let currentKind = "all";
const esc = s => String(s ?? "").replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
document.querySelectorAll(".tab[data-kind]").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll(".tab[data-kind]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentKind = btn.dataset.kind;
    load();
  };
});
document.getElementById("refreshBtn").onclick = () => load();
let _deb;
document.getElementById("searchBox").oninput = () => { clearTimeout(_deb); _deb = setTimeout(load, 250); };
window.filterCat = c => { document.getElementById("searchBox").value = c; load(); };
async function load() {
  try {
    const q = document.getElementById("searchBox").value.trim();
    const [hRes, aRes] = await Promise.all([
      fetch("/sandbox/health"),
      fetch("/activity/feed?kind=" + encodeURIComponent(currentKind) + "&limit=80&q=" + encodeURIComponent(q))
    ]);
    const h = await hRes.json();
    const a = await aRes.json();
    const st = a.stats || {};
    const rts = Object.entries(h.runtimes || {}).filter(([,v]) => v).map(([k]) => k).join(", ");
    document.getElementById("healthBadges").innerHTML =
      `<span class="badge ${h.enabled && h.auth_configured ? "ok" : ""}">Sandbox: ${h.enabled && h.auth_configured ? "LIVE" : "LOCKED"}</span>` +
      `<span class="badge">Python ${esc(h.python_version || "?")}</span>` +
      `<span class="badge">/tmp: ${esc(h.tmp_free_mb ?? "?")} MB</span>` +
      (rts ? `<span class="badge">${esc(rts)}</span>` : "");
    document.getElementById("statsRow").innerHTML =
      `<div class="stat"><div class="num">${esc(st.sandbox_runs ?? 0)}</div><div class="lbl">Sandbox Runs</div></div>` +
      `<div class="stat"><div class="num">${esc(st.repair_attempts ?? 0)}</div><div class="lbl">Self-Repair Retries</div></div>` +
      `<div class="stat"><div class="num" style="color:var(--ok)">${esc(st.repair_rate_pct ?? 100)}%</div><div class="lbl">Repair Success Rate</div></div>` +
      `<div class="stat"><div class="num" style="color:var(--warn)">${esc(st.avg_retries_to_fix ?? 0)}</div><div class="lbl">Avg Retries / Fix</div></div>` +
      `<div class="stat"><div class="num" style="color:var(--accent)">${esc(st.lessons_count ?? 0)}</div><div class="lbl">Learned Fix Lessons</div></div>`;
    const cats = Object.entries(st.by_category || {});
    document.getElementById("catRow").innerHTML = cats.map(([k, v]) =>
      `<span class="catpill" onclick="filterCat('${esc(k)}')">${esc(k)}: <b>${esc(v)}</b></span>`
    ).join("");
    const feed = document.getElementById("feed");
    if (currentKind === "lessons") {
      const ls = a.lessons || [];
      feed.innerHTML = !ls.length
        ? `<div class="empty">No matching learned fix lessons yet.</div>`
        : ls.map(l => {
            const pct = l.success_pct ?? Math.round(((l.hits || 1) / Math.max(1, (l.hits || 1) + (l.fails || 0))) * 100);
            const cat = l.category ? `<span class="kind cat">${esc(l.category)}</span>` : "";
            return `<div class="card"><div class="row"><span class="kind lesson">Lesson · ${esc(l.action)}</span>${cat}<span class="ts">ok ${esc(l.hits || 1)}× · fail ${esc(l.fails || 0)}× (${pct}%) · ${esc(l.ts)}</span></div><pre>When: ${esc(l.error_pattern)}</pre><div class="meta">Fix applied: <code>${esc(l.fix)}</code></div></div>`;
          }).join("");
    } else {
      const events = a.events || [];
      feed.innerHTML = !events.length
        ? `<div class="empty">No matching events yet.</div>`
        : events.map(ev => {
            const ok = !!ev.ok;
            const kind = ev.kind === "repair" ? "repair" : "sandbox";
            const label = kind === "repair" ? `Self-Repair #${esc(ev.retry || 1)}` : `Sandbox ${esc((ev.run_id || "").slice(0,8))}`;
            const cat = kind === "repair" && ev.category ? `<span class="kind cat">${esc(ev.category)}</span>` : "";
            const trail = Array.isArray(ev.attempt_trail) && ev.attempt_trail.length
              ? `<div class="trail">Chain: ${ev.attempt_trail.map(t => esc(t)).join(" &rarr; ")}</div>` : "";
            const body = kind === "repair"
              ? `<div class="meta">Failed: <code>${esc(ev.failed_action || "?")}</code> &rarr; Retried: <code>${esc(ev.next_action || "?")}</code></div>` +
                (ev.error ? `<pre>Error: ${esc(ev.error)}</pre>` : "") +
                (ev.fix_summary ? `<div class="meta">Fix: <code>${esc(ev.fix_summary)}</code></div>` : "") +
                trail +
                (ev.user_request ? `<div class="meta">Ask: ${esc(ev.user_request)}</div>` : "")
              : (ev.command ? `<pre>$ ${esc(ev.command)}</pre>` : "") +
                `<div class="meta">exit=${esc(ev.exit_code)} · ${esc(ev.duration_ms || 0)}ms` +
                (ev.files && ev.files.length ? ` · files: ${esc(ev.files.join(", "))}` : "") + `</div>` +
                (ev.stdout ? `<pre>${esc(ev.stdout)}</pre>` : "") +
                (ev.stderr ? `<pre style="color:#ff9b95">${esc(ev.stderr)}</pre>` : "");
            return `<div class="card"><div class="row"><span class="kind ${kind}">${label}</span>${cat}<span class="status ${ok ? "ok" : "fail"}">${ok ? "OK" : "FAILED"}</span><span class="ts">${esc(ev.ts)}</span></div>${body}</div>`;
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
