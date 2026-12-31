"""Lightweight activity, self-repair, learned-lessons & AI discussion log + dark-mode dashboard (Altare).

Stores recent sandbox runs, self-repair retries, verified fix lessons, and Daz <-> Repair AI
discussion threads in memory + bounded local JSONL files under /tmp (ZERO Neon CU-hours).
"""

from __future__ import annotations

import json
import os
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
_MAX_DISCUSSIONS = 40
_MAX_REVISIONS = 30
_LOG_PATH = Path("/tmp/daz_activity.jsonl")
_LESSONS_PATH = Path("/tmp/daz_repair_lessons.jsonl")
_DISCUSSIONS_PATH = Path("/tmp/daz_repair_discussions.jsonl")
_REVISIONS_PATH = Path("/tmp/daz_shadow_revisions.jsonl")
_EVENTS: deque[dict[str, Any]] = deque(maxlen=_MAX_EVENTS)
_LESSONS: deque[dict[str, Any]] = deque(maxlen=_MAX_LESSONS)
_DISCUSSIONS: deque[dict[str, Any]] = deque(maxlen=_MAX_DISCUSSIONS)
_REVISIONS: deque[dict[str, Any]] = deque(maxlen=_MAX_REVISIONS)
_PG_BACKUP_TIMER: threading.Timer | None = None
_PG_LOCK = threading.Lock()
_DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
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
_load_jsonl(_DISCUSSIONS_PATH, _DISCUSSIONS, _MAX_DISCUSSIONS)
_load_jsonl(_REVISIONS_PATH, _REVISIONS, _MAX_REVISIONS)


def _pg_connect():
    if not _DATABASE_URL:
        return None
    import psycopg2
    return psycopg2.connect(_DATABASE_URL, connect_timeout=6)


def _restore_from_pg() -> None:
    """One-time startup restore from Postgres if /tmp JSONL cache is empty (0 CU during polling)."""
    if not _DATABASE_URL:
        return
    try:
        conn = _pg_connect()
        if not conn:
            return
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS daz_activity_kv (
                        key TEXT PRIMARY KEY,
                        payload JSONB NOT NULL,
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                    """
                )
                cur.execute("SELECT key, payload FROM daz_activity_kv WHERE key IN ('discussions','lessons','revisions')")
                rows = cur.fetchall()
            conn.commit()
        finally:
            conn.close()
        with _LOCK:
            for k, payload in (rows or []):
                if not isinstance(payload, list) or not payload:
                    continue
                if k == "discussions" and not _DISCUSSIONS:
                    for item in payload[:_MAX_DISCUSSIONS]:
                        if isinstance(item, dict):
                            _DISCUSSIONS.append(item)
                    _save_jsonl(_DISCUSSIONS_PATH, list(_DISCUSSIONS))
                elif k == "lessons" and not _LESSONS:
                    for item in payload[:_MAX_LESSONS]:
                        if isinstance(item, dict):
                            _LESSONS.append(item)
                    _save_jsonl(_LESSONS_PATH, list(_LESSONS))
                elif k == "revisions" and not _REVISIONS:
                    for item in payload[:_MAX_REVISIONS]:
                        if isinstance(item, dict):
                            _REVISIONS.append(item)
                    _save_jsonl(_REVISIONS_PATH, list(_REVISIONS))
    except Exception:
        pass


def _flush_backup_to_pg() -> None:
    if not _DATABASE_URL:
        return
    with _LOCK:
        snap = {
            "discussions": list(_DISCUSSIONS)[:_MAX_DISCUSSIONS],
            "lessons": list(_LESSONS)[:_MAX_LESSONS],
            "revisions": list(_REVISIONS)[:_MAX_REVISIONS],
        }
    try:
        conn = _pg_connect()
        if not conn:
            return
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS daz_activity_kv (
                        key TEXT PRIMARY KEY,
                        payload JSONB NOT NULL,
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                    """
                )
                for k, val in snap.items():
                    cur.execute(
                        """
                        INSERT INTO daz_activity_kv (key, payload, updated_at)
                        VALUES (%s, %s::jsonb, NOW())
                        ON CONFLICT (key) DO UPDATE SET payload = EXCLUDED.payload, updated_at = NOW()
                        """,
                        (k, json.dumps(val, ensure_ascii=False)),
                    )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        pass


def _schedule_pg_backup() -> None:
    """Debounced write-through backup to Postgres so Neon auto-suspends cleanly."""
    global _PG_BACKUP_TIMER
    if not _DATABASE_URL:
        return
    with _PG_LOCK:
        if _PG_BACKUP_TIMER is not None:
            _PG_BACKUP_TIMER.cancel()
        t = threading.Timer(3.0, _flush_backup_to_pg)
        t.daemon = True
        _PG_BACKUP_TIMER = t
        t.start()


threading.Thread(target=_restore_from_pg, daemon=True).start()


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
    now_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    # Dedicated upsert path for Daz <-> Repair AI discussion threads
    if k == "discussion":
        did = str(clean.get("discussion_id") or "").strip() or f"rep_{int(time.time() * 1000)}"
        cat = str(clean.get("category") or classify_error(str(clean.get("error") or ""), str(clean.get("failed_action") or "")))
        raw_msgs = clean.get("messages") if isinstance(clean.get("messages"), list) else []
        msgs = []
        for m in raw_msgs[-24:]:
            if not isinstance(m, dict):
                continue
            msgs.append({
                "role": str(m.get("role") or "system")[:24],
                "speaker": str(m.get("speaker") or "")[:40],
                "text": str(m.get("text") or "")[:2400],
                "ok": m.get("ok"),
                "ts": str(m.get("ts") or now_ts)[:32],
            })
        thread = {
            "discussion_id": did,
            "ts": now_ts,
            "epoch": time.time(),
            "status": str(clean.get("status") or ("resolved" if clean.get("ok") else "in_progress"))[:24],
            "ok": bool(clean.get("ok")),
            "failed_action": str(clean.get("failed_action") or "?")[:80],
            "category": cat,
            "repair_ai_name": str(clean.get("repair_ai_name") or "Repair AI")[:40],
            "repair_ai_model": str(clean.get("repair_ai_model") or "")[:80],
            "user_request": str(clean.get("user_request") or "")[:240],
            "error": str(clean.get("error") or "")[:400],
            "retries": int(clean.get("retries") or 0),
            "messages": msgs,
        }
        with _LOCK:
            existing_idx = next((i for i, d in enumerate(_DISCUSSIONS) if d.get("discussion_id") == did), None)
            if existing_idx is not None:
                # Move updated thread to the front
                old_list = list(_DISCUSSIONS)
                old_list.pop(existing_idx)
                _DISCUSSIONS.clear()
                _DISCUSSIONS.append(thread)
                _DISCUSSIONS.extend(old_list[: _MAX_DISCUSSIONS - 1])
            else:
                _DISCUSSIONS.appendleft(thread)
            _save_jsonl(_DISCUSSIONS_PATH, list(_DISCUSSIONS)[:_MAX_DISCUSSIONS])
        _schedule_pg_backup()
        return thread

    # Dedicated path for Shadow-Intent daily/weekly revisions
    if k == "revision":
        period = "weekly" if str(clean.get("period") or "daily").lower().startswith("w") else "daily"
        note = str(clean.get("note") or "").strip()[:1200]
        if not note:
            return {"ok": False, "error": "empty note"}
        rev = {
            "revision_id": str(clean.get("revision_id") or f"rev_{period}_{int(time.time() * 1000)}")[:64],
            "ts": now_ts,
            "epoch": time.time(),
            "period": period,
            "note": note,
            "messages_seen": int(clean.get("messages_seen") or 0),
            "chats_updated": int(clean.get("chats_updated") or 0),
            "model": str(clean.get("model") or "")[:80],
            "source": str(clean.get("source") or "auto")[:24],
        }
        with _LOCK:
            _REVISIONS.appendleft(rev)
            _save_jsonl(_REVISIONS_PATH, list(_REVISIONS)[:_MAX_REVISIONS])
        _schedule_pg_backup()
        return rev

    if k == "repair" and not clean.get("category"):
        clean["category"] = classify_error(str(clean.get("error") or ""), str(clean.get("failed_action") or ""))
    event = {
        "ts": now_ts,
        "epoch": time.time(),
        "kind": k,
        **clean,
    }
    with _LOCK:
        _EVENTS.appendleft(event)
        _save_jsonl(_LOG_PATH, list(_EVENTS)[:_MAX_EVENTS])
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
    if k == "repair" and clean.get("error"):
        _schedule_pg_backup()
    return event


def get_activity_events(kind: str | None = None, limit: int = 80, q: str = "") -> list[dict[str, Any]]:
    with _LOCK:
        items = list(_EVENTS)
    if kind and kind not in {"all", "lessons", "discussions"}:
        k_low = kind.strip().lower()
        items = [x for x in items if str(x.get("kind") or "").lower() == k_low]
    if q:
        ql = q.strip().lower()
        items = [x for x in items if ql in json.dumps(x, ensure_ascii=False).lower()]
    return items[: max(1, min(150, int(limit)))]


def get_discussions(limit: int = 30, q: str = "") -> list[dict[str, Any]]:
    with _LOCK:
        items = [dict(d) for d in _DISCUSSIONS]
    if q:
        ql = q.strip().lower()
        items = [d for d in items if ql in json.dumps(d, ensure_ascii=False).lower()]
    return items[: max(1, min(40, int(limit)))]


def get_revisions(limit: int = 30, period: str = "", q: str = "") -> list[dict[str, Any]]:
    with _LOCK:
        items = [dict(r) for r in _REVISIONS]
    if period in {"daily", "weekly"}:
        items = [r for r in items if r.get("period") == period]
    if q:
        ql = q.strip().lower()
        items = [r for r in items if ql in json.dumps(r, ensure_ascii=False).lower()]
    return items[: max(1, min(_MAX_REVISIONS, int(limit)))]


def apply_revision_to_pg(period: str, note: str, source: str = "edit") -> dict[str, Any]:
    """Update shadow_intent_<period> in shared Postgres memories table across known chats, and record revision."""
    p = "weekly" if str(period).lower().startswith("w") else "daily"
    clean_note = str(note or "").strip()[:1200]
    if not clean_note:
        return {"ok": False, "error": "Note cannot be empty"}
    chats_updated = 0
    if _DATABASE_URL:
        try:
            conn = _pg_connect()
            if conn:
                try:
                    with conn.cursor() as cur:
                        cur.execute(
                            "SELECT DISTINCT chat_id FROM memories WHERE key IN ('shadow_intent_daily','shadow_intent_weekly')"
                        )
                        cids = [r[0] for r in (cur.fetchall() or [])]
                        mem_key = f"shadow_intent_{p}"
                        for cid in cids:
                            cur.execute(
                                """
                                INSERT INTO memories (chat_id, key, value, updated_at)
                                VALUES (%s, %s, %s, NOW())
                                ON CONFLICT (chat_id, key) DO UPDATE SET value = EXCLUDED.value, updated_at = NOW()
                                """,
                                (cid, mem_key, clean_note[:800]),
                            )
                            chats_updated += 1
                    conn.commit()
                finally:
                    conn.close()
        except Exception as exc:
            return {"ok": False, "error": f"DB update failed: {exc}"}
    rev = record_activity("revision", {
        "period": p,
        "note": clean_note,
        "chats_updated": chats_updated,
        "source": source,
    })
    return {"ok": True, "revision": rev, "chats_updated": chats_updated}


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
        dis = list(_DISCUSSIONS)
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
        "discussions_count": len(dis),
        "revisions_count": len(_REVISIONS),
        "by_category": dict(cats.most_common(6)),
    }


DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Daz Autonomous Repair Console</title>
<style>
  :root {
    --bg:#0b0f14; --card:#131922; --card2:#18202c; --border:#2a3340;
    --fg:#e6edf3; --muted:#8b949e; --ok:#3fb950; --err:#f85149;
    --accent:#58a6ff; --warn:#f0b849; --purple:#c084fc;
    --daz-bg:#13253e; --daz-bd:#2a4f80; --ai-bg:#241938; --ai-bd:#5b3b8c;
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--fg); padding:16px; max-width:1020px; margin-inline:auto; }
  header { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; border-bottom:1px solid var(--border); padding-bottom:12px; margin-bottom:14px; }
  h1 { font-size:1.25rem; margin:0; letter-spacing:-.01em; }
  .subtitle { font-size:0.78rem; color:var(--muted); margin-top:2px; }
  .badges { display:flex; gap:8px; flex-wrap:wrap; font-size:0.76rem; }
  .badge { background:var(--card); border:1px solid var(--border); padding:4px 10px; border-radius:999px; color:var(--muted); }
  .badge.ok { border-color:var(--ok); color:var(--ok); }
  .stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(135px,1fr)); gap:10px; margin-bottom:10px; }
  .stat { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:10px 12px; }
  .stat .num { font-size:1.35rem; font-weight:700; }
  .stat .lbl { font-size:0.74rem; color:var(--muted); margin-top:2px; }
  .catrow { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:12px; }
  .catpill { font-size:0.72rem; background:var(--card2); border:1px solid var(--border); color:#c9d1d9; padding:3px 10px; border-radius:999px; cursor:pointer; transition:.15s; }
  .catpill:hover { border-color:var(--purple); color:var(--fg); }
  .tabs { display:flex; gap:8px; margin-bottom:14px; flex-wrap:wrap; align-items:center; }
  .tab { background:var(--card); border:1px solid var(--border); color:var(--muted); padding:6px 13px; border-radius:9px; cursor:pointer; font-size:0.84rem; transition:.15s; }
  .tab:hover { color:var(--fg); border-color:#445063; }
  .tab.active { border-color:var(--accent); color:var(--fg); background:#172436; }
  .tab.ai.active { border-color:var(--purple); background:#231836; }
  input.search { background:var(--card); border:1px solid var(--border); color:var(--fg); padding:6px 11px; border-radius:9px; font-size:0.84rem; min-width:170px; outline:none; }
  input.search:focus { border-color:var(--accent); }
  .right { margin-left:auto; font-size:0.76rem; color:var(--muted); display:flex; align-items:center; gap:8px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:13px 15px; margin-bottom:11px; }
  .card.highlight { border-color:var(--purple); box-shadow:0 0 0 1px rgba(192,132,252,.35); }
  .row { display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:6px; }
  .kind { font-size:0.7rem; font-weight:700; text-transform:uppercase; letter-spacing:.04em; padding:2px 8px; border-radius:6px; }
  .kind.sandbox { background:#1b3358; color:#79c0ff; }
  .kind.repair { background:#3b2e13; color:#f0b849; }
  .kind.lesson { background:#123823; color:#56d364; }
  .kind.discuss { background:#2c1d45; color:#d8b4fe; }
  .kind.cat { background:#221c30; color:#c4b5fd; font-weight:600; }
  .status.ok { color:var(--ok); font-weight:600; font-size:0.8rem; }
  .status.fail { color:var(--err); font-weight:600; font-size:0.8rem; }
  .status.prog { color:var(--warn); font-weight:600; font-size:0.8rem; }
  .ts { color:var(--muted); font-size:0.75rem; }
  pre { background:#090d12; border:1px solid #21262d; border-radius:8px; padding:8px 10px; overflow-x:auto; font-size:0.77rem; margin:6px 0 0; white-space:pre-wrap; word-break:break-word; color:#c9d1d9; }
  .trail { font-size:0.75rem; color:#9ecbff; margin-top:6px; background:#0b1320; border:1px solid #1f3350; border-radius:7px; padding:6px 9px; }
  .empty { text-align:center; color:var(--muted); padding:38px 14px; border:1px dashed var(--border); border-radius:12px; font-size:0.9rem; }
  .meta { font-size:0.8rem; color:var(--muted); margin-top:5px; }
  code { background:#090d12; padding:1px 5px; border-radius:4px; font-size:0.83em; border:1px solid #222a35; }
  .jump { color:var(--purple); font-size:0.76rem; cursor:pointer; text-decoration:underline; margin-left:8px; }

  /* Rich Chat Discussion UI */
  .thread-head { display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap; cursor:pointer; }
  .thread-title { font-weight:600; font-size:0.93rem; color:var(--fg); }
  .chat { display:flex; flex-direction:column; gap:10px; margin-top:12px; padding-top:12px; border-top:1px solid var(--border); }
  .chat.collapsed { display:none; }
  .msg { max-width:86%; padding:10px 13px; border-radius:13px; font-size:0.86rem; line-height:1.48; word-break:break-word; }
  .msg.daz { align-self:flex-start; background:var(--daz-bg); border:1px solid var(--daz-bd); border-bottom-left-radius:4px; }
  .msg.repair_ai { align-self:flex-end; background:var(--ai-bg); border:1px solid var(--ai-bd); border-bottom-right-radius:4px; }
  .msg.result { align-self:center; max-width:94%; font-size:0.78rem; padding:5px 12px; border-radius:999px; border:1px solid var(--border); background:#0f1722; }
  .msg.result.ok { border-color:rgba(63,185,80,.55); color:var(--ok); background:rgba(63,185,80,.08); }
  .msg.result.fail { border-color:rgba(248,81,73,.55); color:#ff9b95; background:rgba(248,81,73,.08); }
  .msg-who { font-size:0.72rem; font-weight:700; margin-bottom:4px; display:flex; justify-content:space-between; gap:12px; opacity:.9; }
  .msg.daz .msg-who { color:#79c0ff; }
  .msg.repair_ai .msg-who { color:#d8b4fe; }
  .msg-body p { margin:0 0 6px; }
  .msg-body p:last-child { margin-bottom:0; }
  .msg-body ul { margin:4px 0 6px 18px; padding:0; }
  .msg-body a { color:#79c0ff; text-decoration:underline; }
  .msg-body pre { margin:6px 0; font-size:0.75rem; }
  .toggle-hint { font-size:0.74rem; color:var(--muted); }
  .kind.rev-daily { background:#102f4d; color:#79c0ff; }
  .kind.rev-weekly { background:#2a1f45; color:#d8b4fe; }
  .btn-sm { background:var(--card2); border:1px solid var(--border); color:var(--fg); padding:4px 10px; border-radius:7px; font-size:0.76rem; cursor:pointer; margin-right:6px; margin-top:8px; }
  .btn-sm:hover { border-color:var(--accent); }
  textarea.rev-edit { width:100%; min-height:92px; background:#090d12; border:1px solid var(--border); color:var(--fg); border-radius:8px; padding:8px; font-size:0.82rem; margin-top:8px; font-family:inherit; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Daz Autonomous Repair Console</h1>
    <div class="subtitle">Live sandbox runs, self-repair retries, learned lessons &amp; Daz &harr; Repair AI discussions (0 Neon CU)</div>
  </div>
  <div class="badges" id="healthBadges"><span class="badge">Loading…</span></div>
</header>
<div class="stats" id="statsRow"></div>
<div class="catrow" id="catRow"></div>
<div class="tabs">
  <button class="tab active ai" data-kind="discussions">AI Discussions</button>
  <button class="tab" data-kind="all">All Activity</button>
  <button class="tab" data-kind="repair">Self-Repairs</button>
  <button class="tab" data-kind="sandbox">Sandbox Runs</button>
  <button class="tab" data-kind="lessons">Learned Fixes</button>
  <button class="tab" data-kind="revisions">Shadow Revisions</button>
  <input class="search" id="searchBox" placeholder="Filter discussions & logs…">
  <span class="right"><span id="updatedAt">Auto-refresh 10s</span> <button class="tab" id="refreshBtn">↻</button></span>
</div>
<div id="feed"><div class="empty">Loading…</div></div>
<script>
let currentKind = "discussions";
let openThreads = new Set();
let focusThread = null;
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

// Safe XSS-escaped mini-Markdown renderer for rich chat bubbles
function renderRich(raw) {
  const src = String(raw ?? "");
  const parts = src.split(/```([a-zA-Z0-9_-]*)\n?([\s\S]*?)```/g);
  let html = "";
  for (let i = 0; i < parts.length; i += 3) {
    let text = esc(parts[i] || "");
    text = text.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    text = text.replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>");
    text = text.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    const lines = text.split(/\n/);
    let out = "", inUl = false;
    for (const ln of lines) {
      if (/^\s*[-*]\s+/.test(ln)) {
        if (!inUl) { out += "<ul>"; inUl = true; }
        out += "<li>" + ln.replace(/^\s*[-*]\s+/, "") + "</li>";
      } else {
        if (inUl) { out += "</ul>"; inUl = false; }
        if (ln.trim()) out += "<p>" + ln + "</p>";
      }
    }
    if (inUl) out += "</ul>";
    html += out;
    if (i + 2 < parts.length) {
      const lang = parts[i + 1] ? ` title="${esc(parts[i + 1])}"` : "";
      html += `<pre${lang}>${esc((parts[i + 2] || "").replace(/^\n|\n$/g, ""))}</pre>`;
    }
  }
  return html || "<p></p>";
}

document.querySelectorAll(".tab[data-kind]").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll(".tab[data-kind]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentKind = btn.dataset.kind;
    focusThread = null;
    load();
  };
});
document.getElementById("refreshBtn").onclick = () => load();
let _deb;
document.getElementById("searchBox").oninput = () => { clearTimeout(_deb); _deb = setTimeout(load, 250); };
window.filterCat = c => { document.getElementById("searchBox").value = c; load(); };
window.toggleThread = id => {
  if (openThreads.has(id)) openThreads.delete(id); else openThreads.add(id);
  const el = document.getElementById("chat_" + id);
  if (el) el.classList.toggle("collapsed");
};
let _revsCache = [];
function getAdminSecret() {
  let s = sessionStorage.getItem("daz_admin_secret") || "";
  if (!s) {
    s = prompt("Enter SANDBOX_SECRET to save/roll back Shadow Revisions (stored only in this browser tab):") || "";
    if (s) sessionStorage.setItem("daz_admin_secret", s.trim());
  }
  return s.trim();
}
window.toggleRevEdit = idx => {
  const el = document.getElementById("rev_edit_" + idx);
  if (el) el.style.display = el.style.display === "none" ? "block" : "none";
};
window.saveRev = async (idx, source) => {
  const r = _revsCache[idx];
  if (!r) return;
  const noteEl = document.getElementById("rev_txt_" + idx);
  const note = source === "rollback" ? r.note : (noteEl ? noteEl.value.trim() : "");
  if (!note) { alert("Note cannot be empty."); return; }
  const secret = getAdminSecret();
  if (!secret) return;
  try {
    const res = await fetch("/activity/revisions/save", {
      method: "POST",
      headers: { "Content-Type": "application/json", "Authorization": "Bearer " + secret },
      body: JSON.stringify({ period: r.period, note, source })
    });
    const j = await res.json();
    if (!res.ok || !j.ok) {
      if (res.status === 401 || res.status === 403) sessionStorage.removeItem("daz_admin_secret");
      alert("Save failed: " + (j.error || res.status));
      return;
    }
    load();
  } catch (e) {
    alert("Request failed: " + e);
  }
};
window.jumpThread = id => {
  currentKind = "discussions";
  focusThread = id;
  openThreads.add(id);
  document.querySelectorAll(".tab[data-kind]").forEach(b => b.classList.toggle("active", b.dataset.kind === "discussions"));
  load();
};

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
      `<div class="stat"><div class="num" style="color:var(--purple)">${esc(st.discussions_count ?? 0)}</div><div class="lbl">AI Discussions</div></div>` +
      `<div class="stat"><div class="num">${esc(st.repair_attempts ?? 0)}</div><div class="lbl">Self-Repair Retries</div></div>` +
      `<div class="stat"><div class="num" style="color:var(--ok)">${esc(st.repair_rate_pct ?? 100)}%</div><div class="lbl">Repair Success Rate</div></div>` +
      `<div class="stat"><div class="num" style="color:var(--warn)">${esc(st.avg_retries_to_fix ?? 0)}</div><div class="lbl">Avg Retries / Fix</div></div>` +
      `<div class="stat"><div class="num" style="color:var(--accent)">${esc(st.lessons_count ?? 0)}</div><div class="lbl">Learned Fix Lessons</div></div>` +
      `<div class="stat"><div class="num">${esc(st.sandbox_runs ?? 0)}</div><div class="lbl">Sandbox Runs</div></div>`;
    const cats = Object.entries(st.by_category || {});
    document.getElementById("catRow").innerHTML = cats.map(([k, v]) =>
      `<span class="catpill" onclick="filterCat('${esc(k)}')">${esc(k)}: <b>${esc(v)}</b></span>`
    ).join("");

    const feed = document.getElementById("feed");
    if (currentKind === "discussions") {
      const ds = a.discussions || [];
      if (ds.length && !openThreads.size) openThreads.add(ds[0].discussion_id);
      feed.innerHTML = !ds.length
        ? `<div class="empty">No Daz &harr; Repair AI discussions yet. The next time an action fails, their full collaborative debug chat will appear here live!</div>`
        : ds.map(d => {
            const isOpen = openThreads.has(d.discussion_id);
            const stCls = d.ok ? "ok" : (d.status === "in_progress" ? "prog" : "fail");
            const stTxt = d.ok ? "FIXED" : (d.status === "in_progress" ? "DISCUSSING…" : "UNRESOLVED");
            const modelTag = d.repair_ai_model ? ` · ${esc(d.repair_ai_model)}` : "";
            const msgsHtml = (d.messages || []).map(m => {
              if (m.role === "result") {
                return `<div class="msg result ${m.ok ? "ok" : "fail"}">${renderRich(m.text)}</div>`;
              }
              const cls = m.role === "repair_ai" ? "repair_ai" : "daz";
              const who = m.speaker || (cls === "repair_ai" ? (d.repair_ai_name || "Repair AI") : "Daz");
              return `<div class="msg ${cls}"><div class="msg-who"><span>${esc(who)}</span><span>${esc((m.ts || "").slice(11,19))}</span></div><div class="msg-body">${renderRich(m.text)}</div></div>`;
            }).join("");
            return `<div class="card ${focusThread === d.discussion_id ? "highlight" : ""}">
              <div class="thread-head" onclick="toggleThread('${esc(d.discussion_id)}')">
                <div>
                  <span class="kind discuss">Chat</span>
                  <span class="kind cat">${esc(d.category || "other")}</span>
                  <span class="thread-title"> ${esc(d.failed_action || "?")}</span>
                  <span class="toggle-hint"> · ${(d.messages || []).length} msgs · ${esc(d.retries || 0)} retries${modelTag}</span>
                </div>
                <div><span class="status ${stCls}">${stTxt}</span> <span class="ts">${esc(d.ts)}</span></div>
              </div>
              ${d.user_request ? `<div class="meta">User asked: ${esc(d.user_request)}</div>` : ""}
              <div class="chat ${isOpen ? "" : "collapsed"}" id="chat_${esc(d.discussion_id)}">${msgsHtml}</div>
            </div>`;
          }).join("");
    } else if (currentKind === "lessons") {
      const ls = a.lessons || [];
      feed.innerHTML = !ls.length
        ? `<div class="empty">No matching learned fix lessons yet.</div>`
        : ls.map(l => {
            const pct = l.success_pct ?? Math.round(((l.hits || 1) / Math.max(1, (l.hits || 1) + (l.fails || 0))) * 100);
            const cat = l.category ? `<span class="kind cat">${esc(l.category)}</span>` : "";
            return `<div class="card"><div class="row"><span class="kind lesson">Lesson · ${esc(l.action)}</span>${cat}<span class="ts">ok ${esc(l.hits || 1)}× · fail ${esc(l.fails || 0)}× (${pct}%) · ${esc(l.ts)}</span></div><pre>When: ${esc(l.error_pattern)}</pre><div class="meta">Fix applied: <code>${esc(l.fix)}</code></div></div>`;
          }).join("");
    } else if (currentKind === "revisions") {
      const rs = a.revisions || [];
      _revsCache = rs;
      feed.innerHTML = !rs.length
        ? `<div class="empty">No Shadow-Intent revisions logged yet. Run <code>/revise</code> in Telegram to create the first one!</div>`
        : rs.map((r, i) => {
            const pCls = r.period === "weekly" ? "rev-weekly" : "rev-daily";
            const srcTag = `<span class="kind cat">${esc(r.source || "auto")}</span>`;
            const meta = `${esc(r.chats_updated || 0)} chats · ${esc(r.messages_seen || 0)} msgs` + (r.model ? ` · ${esc(r.model)}` : "");
            return `<div class="card">
              <div class="row">
                <div><span class="kind ${pCls}">${esc((r.period || "daily").toUpperCase())}</span> ${srcTag} <span class="toggle-hint">${meta}</span></div>
                <span class="ts">${esc(r.ts)}</span>
              </div>
              <div class="msg-body">${renderRich(r.note)}</div>
              <div>
                <button class="btn-sm" onclick="toggleRevEdit(${i})">Edit</button>
                ${i > 0 ? `<button class="btn-sm" onclick="saveRev(${i}, 'rollback')">Roll back to this</button>` : ""}
              </div>
              <div id="rev_edit_${i}" style="display:none">
                <textarea class="rev-edit" id="rev_txt_${i}">${esc(r.note)}</textarea>
                <button class="btn-sm" onclick="saveRev(${i}, 'edit')">Save &amp; apply to chats</button>
              </div>
            </div>`;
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
            const jump = kind === "repair" && ev.discussion_id ? `<span class="jump" onclick="jumpThread('${esc(ev.discussion_id)}')">View AI chat &rarr;</span>` : "";
            const trail = Array.isArray(ev.attempt_trail) && ev.attempt_trail.length
              ? `<div class="trail">Chain: ${ev.attempt_trail.map(t => esc(t)).join(" &rarr; ")}</div>` : "";
            const body = kind === "repair"
              ? `<div class="meta">Failed: <code>${esc(ev.failed_action || "?")}</code> &rarr; Retried: <code>${esc(ev.next_action || "?")}</code>${jump}</div>` +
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
