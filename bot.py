import asyncio
import base64
import json
import logging
import os
import random
import shutil
import sys
import requests
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from telegram import Update
from telegram.constants import ChatAction, ChatType
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from config import Config
from memory import MemoryStore
from trainer import TrainerBot
from activity import DASHBOARD_HTML, apply_revision_to_pg, get_activity_events, get_discussions, get_repair_lessons, get_revisions, get_stats, record_activity
from sandbox import get_sandbox_health, run_ephemeral_task, verify_sandbox_auth
from vision import analyze_image_with_vision, get_vision_config, is_vision_configured, tag_emoji_with_vision

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("DazTrainer")

BOT_VERSION = "v1.4 (Ephemeral Task Sandbox + OpenAI-Compatible Vision + Trainer)"
_MAX_SANDBOX_BODY_BYTES = 4 * 1024 * 1024
_MAX_VISION_BODY_BYTES = 12 * 1024 * 1024
_BOT_CONSECUTIVE_TURNS: dict[int, int] = {}


class _HealthHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, obj: dict) -> None:
        payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        path = (self.path or "/").split("?", 1)[0].rstrip("/") or "/"
        if path == "/dashboard":
            payload = DASHBOARD_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if path == "/activity/feed":
            from urllib.parse import parse_qs, urlparse
            qs = parse_qs(urlparse(self.path or "").query)
            kind = (qs.get("kind") or ["all"])[0]
            try:
                limit = int((qs.get("limit") or ["80"])[0])
            except Exception:
                limit = 80
            q = (qs.get("q") or [""])[0]
            self._send_json(200, {
                "status": "ok",
                "stats": get_stats(),
                "events": get_activity_events(kind=kind, limit=limit, q=q),
                "lessons": get_repair_lessons(q=q, limit=40),
                "discussions": get_discussions(q=q, limit=30),
                "revisions": get_revisions(q=q, limit=30),
            })
            return
        if path == "/activity/revisions":
            from urllib.parse import parse_qs, urlparse
            qs = parse_qs(urlparse(self.path or "").query)
            q = (qs.get("q") or [""])[0]
            period = (qs.get("period") or [""])[0]
            try:
                limit = int((qs.get("limit") or ["30"])[0])
            except Exception:
                limit = 30
            self._send_json(200, {"status": "ok", "revisions": get_revisions(limit=limit, period=period, q=q)})
            return
        if path == "/activity/discussions":
            from urllib.parse import parse_qs, urlparse
            qs = parse_qs(urlparse(self.path or "").query)
            q = (qs.get("q") or [""])[0]
            try:
                limit = int((qs.get("limit") or ["30"])[0])
            except Exception:
                limit = 30
            self._send_json(200, {"status": "ok", "discussions": get_discussions(limit=limit, q=q)})
            return
        if path == "/activity/lessons":
            from urllib.parse import parse_qs, urlparse
            qs = parse_qs(urlparse(self.path or "").query)
            act = (qs.get("action") or [""])[0]
            err_q = (qs.get("error") or [""])[0]
            self._send_json(200, {"status": "ok", "lessons": get_repair_lessons(action=act, error=err_q, limit=15)})
            return
        if path == "/sandbox/health":
            self._send_json(200, {"status": "ok", **get_sandbox_health()})
            return
        if path == "/vision/health":
            try:
                cwd_free = round(shutil.disk_usage(".").free / (1024 * 1024), 1)
            except Exception:
                cwd_free = -1
            try:
                tmp_free = round(shutil.disk_usage("/tmp").free / (1024 * 1024), 1)
            except Exception:
                tmp_free = -1
            self._send_json(
                200,
                {
                    "status": "ok",
                    "model": get_vision_config()[2],
                    "loaded": is_vision_configured(),
                    "disk_free_mb": cwd_free,
                    "tmp_free_mb": tmp_free,
                },
            )
            return
        self._send_json(
            200,
            {
                "status": "ok",
                "bot": "DaZ (Trainer)",
                "version": BOT_VERSION,
                "vision_endpoint": "/vision/tag-emoji",
                "vision_analyze_endpoint": "/vision/analyze",
                "vision_model": get_vision_config()[2],
                "vision_loaded": is_vision_configured(),
                "sandbox_endpoint": "/sandbox/run",
                "sandbox_health_endpoint": "/sandbox/health",
                "sandbox_enabled": get_sandbox_health()["enabled"],
                "sandbox_auth_configured": get_sandbox_health()["auth_configured"],
                "dashboard_url": "/dashboard",
            },
        )

    def do_POST(self) -> None:
        path = (self.path or "/").split("?", 1)[0].rstrip("/") or "/"
        if path == "/daz/autosleep":
            ok_auth, auth_code, auth_err = verify_sandbox_auth(self.headers)
            if not ok_auth:
                self._send_json(auth_code, {"status": "error", "ok": False, "error": auth_err})
                return
            cfg = _ACTIVE_CONFIG
            if cfg is None:
                self._send_json(503, {"status": "error", "ok": False, "error": "Trainer config not initialized"})
                return
            try:
                _render_api_call(cfg, "POST", "/suspend")
                record_activity("sleep", {"ok": True, "action": "auto_sleep", "note": "Suspended Daz after idle timeout"})
                self._send_json(200, {"status": "ok", "ok": True, "suspended": True})
            except Exception as exc:
                self._send_json(500, {"status": "error", "ok": False, "error": str(exc)})
            return

        if path == "/daz/wake":
            ok_auth, auth_code, auth_err = verify_sandbox_auth(self.headers)
            if not ok_auth:
                self._send_json(auth_code, {"status": "error", "ok": False, "error": auth_err})
                return
            started = _trigger_wake_async(None)
            self._send_json(200, {"status": "ok", "ok": True, "waking": True, "started": started})
            return

        if path == "/daz/webhook":
            if _DAZ_WEBHOOK_SECRET:
                got_tok = str(self.headers.get("X-Telegram-Bot-Api-Secret-Token") or "").strip()
                if got_tok != _DAZ_WEBHOOK_SECRET:
                    self._send_json(401, {"status": "error", "ok": False, "error": "Invalid webhook secret"})
                    return
            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                upd = json.loads(self.rfile.read(content_len).decode("utf-8"))
                if not isinstance(upd, dict):
                    raise ValueError("JSON body must be an object")
            except Exception as exc:
                self._send_json(400, {"status": "error", "ok": False, "error": f"Invalid JSON: {exc}"})
                return
            if _forward_update_to_daz(upd, timeout=3):
                self._send_json(200, {"ok": True, "forwarded": True})
            elif not _should_wake_for_update(upd):
                self._send_json(200, {"ok": True, "ignored_while_sleeping": True})
            else:
                threading.Thread(target=_send_wake_typing, args=(upd,), daemon=True).start()
                started = _trigger_wake_async(upd)
                self._send_json(200, {"ok": True, "queued": True, "wake_started": started})
            return

        if path == "/activity/revisions/save":
            ok_auth, auth_code, auth_err = verify_sandbox_auth(self.headers)
            if not ok_auth:
                self._send_json(auth_code, {"status": "error", "ok": False, "error": auth_err})
                return
            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(content_len).decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("JSON body must be an object")
            except Exception as exc:
                self._send_json(400, {"status": "error", "ok": False, "error": f"Invalid JSON: {exc}"})
                return
            res_rev = apply_revision_to_pg(
                str(data.get("period") or "daily"),
                str(data.get("note") or ""),
                source=str(data.get("source") or "edit"),
            )
            self._send_json(200 if res_rev.get("ok") else 400, {"status": "ok" if res_rev.get("ok") else "error", **res_rev})
            return

        if path == "/activity/log":
            ok_auth, auth_code, auth_err = verify_sandbox_auth(self.headers)
            if not ok_auth:
                self._send_json(auth_code, {"status": "error", "ok": False, "error": auth_err})
                return
            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(content_len).decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("JSON body must be an object")
            except Exception as exc:
                self._send_json(400, {"status": "error", "ok": False, "error": f"Invalid JSON: {exc}"})
                return
            ev = record_activity(str(data.get("kind") or "repair"), data)
            self._send_json(200, {"status": "ok", "ok": True, "event": ev})
            return

        if path == "/sandbox/run":
            ok_auth, auth_code, auth_err = verify_sandbox_auth(self.headers)
            if not ok_auth:
                self._send_json(auth_code, {"status": "error", "ok": False, "error": auth_err})
                return
            try:
                content_len = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"status": "error", "ok": False, "error": "Invalid Content-Length"})
                return
            if content_len <= 0 or content_len > _MAX_SANDBOX_BODY_BYTES:
                self._send_json(400, {"status": "error", "ok": False, "error": "Invalid sandbox request body size"})
                return
            try:
                raw_body = self.rfile.read(content_len)
                data = json.loads(raw_body.decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("JSON body must be an object")
            except Exception as exc:
                self._send_json(400, {"status": "error", "ok": False, "error": f"Invalid JSON: {exc}"})
                return
            res = run_ephemeral_task(
                command=str(data.get("command") or ""),
                code=str(data.get("code") or ""),
                files=data.get("files") if isinstance(data.get("files"), list) else None,
                return_files=data.get("return_files") if isinstance(data.get("return_files"), list) else None,
                timeout=data.get("timeout", 30),
            )
            record_activity("sandbox", {
                "ok": bool(res.get("ok")),
                "run_id": res.get("run_id", ""),
                "command": (str(data.get("command") or "") or (str(data.get("code") or "").splitlines()[0] if str(data.get("code") or "").strip() else ""))[:240],
                "exit_code": res.get("exit_code"),
                "duration_ms": res.get("duration_ms"),
                "files": [str(f.get("path")) for f in (res.get("created_files") or []) if isinstance(f, dict)][:10],
                "stdout": str(res.get("stdout") or "")[:1000],
                "stderr": str(res.get("stderr") or res.get("error") or "")[:600],
            })
            self._send_json(200, {"status": "ok" if res.get("ok") else "error", **res})
            return

        if path not in {"/vision/tag-emoji", "/vision/analyze"}:
            self._send_json(404, {"status": "error", "error": "Not found"})
            return

        try:
            content_len = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"status": "error", "error": "Invalid Content-Length"})
            return

        if content_len <= 0 or content_len > _MAX_VISION_BODY_BYTES:
            self._send_json(400, {"status": "error", "error": "Invalid request body size"})
            return

        try:
            raw_body = self.rfile.read(content_len)
            data = json.loads(raw_body.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
        except Exception as exc:
            self._send_json(400, {"status": "error", "error": f"Invalid JSON: {exc}"})
            return

        img_b64 = str(data.get("image_base64") or "").strip()
        if not img_b64:
            self._send_json(400, {"status": "error", "error": "image_base64 is required"})
            return
        if "," in img_b64 and img_b64.startswith("data:"):
            img_b64 = img_b64.split(",", 1)[1]

        try:
            image_bytes = base64.b64decode(img_b64, validate=False)
        except Exception as exc:
            self._send_json(400, {"status": "error", "error": f"Invalid base64 image: {exc}"})
            return

        if not image_bytes:
            self._send_json(400, {"status": "error", "error": "Decoded image is empty"})
            return

        if path == "/vision/analyze":
            prompt = str(data.get("prompt") or "Describe this image clearly and concisely.").strip()
            max_new_tokens = data.get("max_new_tokens", 160)
            try:
                result = analyze_image_with_vision(
                    image_bytes,
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                )
                self._send_json(200, {"status": "ok", **result})
            except Exception as exc:
                logger.exception("OpenAI-compatible /vision/analyze failed")
                self._send_json(500, {"status": "error", "error": str(exc)})
            return

        fallback_emoji = str(data.get("fallback_emoji") or "").strip()
        pack_name = str(data.get("pack_name") or "").strip()
        max_new_tokens = data.get("max_new_tokens", 40)

        try:
            result = tag_emoji_with_vision(
                image_bytes,
                fallback_emoji=fallback_emoji,
                pack_name=pack_name,
                max_new_tokens=max_new_tokens,
            )
            self._send_json(200, {"status": "ok", **result})
        except Exception as exc:
            logger.exception("OpenAI-compatible /vision/tag-emoji failed")
            self._send_json(500, {"status": "error", "error": str(exc)})

    def do_HEAD(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()

    def log_message(self, format: str, *args) -> None:
        return


def _start_health_server(port: int) -> None:
    try:
        server = ThreadingHTTPServer(("0.0.0.0", port), _HealthHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        logger.info("Health server listening on port %d", port)
    except Exception as exc:
        logger.warning("Could not start health server on port %d: %s", port, exc)


def _is_owner(user_id: int | None, config: Config) -> bool:
    if not config.owner_ids:
        return True
    return bool(user_id and user_id in config.owner_ids)


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return
    await update.message.reply_text(
        "Hey! I'm DaZ (Trainer) — Daz's autonomous QA coach.\n"
        "Talk to me naturally (e.g. 'start training', 'train every 10s', 'test Daz on X') or use /train, /status, /files, /read, /providers, /addapi, /setpool, /stopdaz, /startdaz, /dazstatus."
    )


async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return
    trainer: TrainerBot = context.bot_data["trainer"]
    await update.message.reply_text(
        "Trainer Status:\n" + json.dumps(trainer.get_status(), indent=2, ensure_ascii=False, default=str)
    )


async def cmd_providers(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    if not update.message or not _is_owner(update.effective_user.id if update.effective_user else None, config):
        return
    trainer: TrainerBot = context.bot_data["trainer"]
    await update.message.reply_text(
        "Trainer AI Providers:\n" + json.dumps(trainer.list_ai_providers(), indent=2, ensure_ascii=False)
    )


def _looks_like_api_key(val: str) -> bool:
    v = val.strip()
    return v.startswith(("sk-", "AIza", "gsk_", "xai-", "ghp_", "hf_", "Bearer "))


async def cmd_addapi(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    if not update.message or not _is_owner(update.effective_user.id if update.effective_user else None, config):
        return
    trainer: TrainerBot = context.bot_data["trainer"]
    args = context.args or []
    if not args:
        await update.message.reply_text("Usage: /addapi <base_url> [model] [api_key]")
        return
    base_url = args[0]
    model = ""
    api_key = ""
    if len(args) == 2:
        if _looks_like_api_key(args[1]):
            api_key = args[1]
        elif args[1].lower() not in {"-", "none", "null"}:
            model = args[1]
    elif len(args) >= 3:
        if args[1].lower() in {"-", "none", "null"} or _looks_like_api_key(args[1]):
            api_key = "" if args[1].lower() in {"-", "none", "null"} else args[1]
            model = args[2]
        else:
            model = args[1]
            api_key = "" if args[2].lower() in {"-", "none", "null"} else args[2]
    res = await asyncio.to_thread(trainer.add_ai_provider, base_url=base_url, api_key=api_key, model=model, activate=True)
    await update.message.reply_text(json.dumps(res, indent=2, ensure_ascii=False))


async def cmd_setpool(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    if not update.message or not _is_owner(update.effective_user.id if update.effective_user else None, config):
        return
    trainer: TrainerBot = context.bot_data["trainer"]
    args = context.args or []
    if len(args) < 2:
        await update.message.reply_text(
            "Usage: /setpool <training|code_fix> <provider1,provider2,...|clear>\n"
            "Example: /setpool code_fix jarvisclaw,openai\n"
            "Example: /setpool training grexlabs,inherit"
        )
        return
    role = args[0]
    providers_arg = " ".join(args[1:])
    res = await asyncio.to_thread(trainer.set_role_providers, role, providers_arg)
    await update.message.reply_text(json.dumps(res, indent=2, ensure_ascii=False))


async def cmd_files(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    if not update.message or not _is_owner(update.effective_user.id if update.effective_user else None, config):
        return
    trainer: TrainerBot = context.bot_data["trainer"]
    prefix = " ".join(context.args or []).strip()
    out = await asyncio.to_thread(trainer.format_daz_files, prefix)
    await update.message.reply_text(out[:4000])


async def cmd_read(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    if not update.message or not _is_owner(update.effective_user.id if update.effective_user else None, config):
        return
    args = context.args or []
    if not args:
        await update.message.reply_text("Usage: /read <file_path> [start-end]")
        return
    file_path = args[0]
    start_line, end_line = 1, 100
    if len(args) > 1:
        rng = args[1].replace(":", "-").split("-")
        if rng[0].isdigit():
            start_line = int(rng[0])
            end_line = int(rng[1]) if len(rng) > 1 and rng[1].isdigit() else start_line + 99
    trainer: TrainerBot = context.bot_data["trainer"]
    out = await asyncio.to_thread(trainer.format_daz_file, file_path, start_line, end_line)
    await update.message.reply_text(out[:4000])


async def cmd_train(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    if not update.message or not _is_owner(update.effective_user.id if update.effective_user else None, config):
        return
    trainer: TrainerBot = context.bot_data["trainer"]
    arg = " ".join(context.args or []).strip().lower()
    chat_id = update.effective_chat.id

    if not arg or arg == "status":
        await update.message.reply_text(
            json.dumps(trainer.get_status(), indent=2, ensure_ascii=False, default=str)
        )
        return
    if arg == "here":
        trainer.set_training_chat(chat_id)
        trainer.set_enabled(True)
        await update.message.reply_text(f"✅ Training chat set to {chat_id} and autonomous trainer enabled.")
        return
    if arg in {"on", "start", "resume"}:
        if not trainer.get_training_chat_id():
            trainer.set_training_chat(chat_id)
        trainer.set_enabled(True)
        await update.message.reply_text("✅ Autonomous trainer enabled.")
        return
    if arg in {"off", "stop", "pause"}:
        trainer.set_enabled(False)
        await update.message.reply_text("⏸️ Autonomous trainer paused.")
        return
    if arg.isdigit():
        val = trainer.set_target_interval(int(arg))
        await update.message.reply_text(f"⏱️ Target training interval set to ~{val}s.")
        return
    if arg == "now":
        await update.message.reply_text("🧪 Running a training episode now...")
        res = await asyncio.to_thread(trainer.run_episode_sync, None, chat_id)
        if res.get("status") != "ok":
            await update.message.reply_text(f"Result: {json.dumps(res, ensure_ascii=False)}")
        return
    await update.message.reply_text("Usage: /train [status|here|on|off|now|<seconds>]")




_ACTIVE_CONFIG: "Config | None" = None
_WAKE_LOCK = threading.Lock()
_WAKE_INFLIGHT = False
_WAKE_QUEUE: "deque[dict]" = deque(maxlen=25)
_DAZ_BOT_URL = os.getenv("DAZ_BOT_URL", "https://daz-bot-6zui.onrender.com").strip().rstrip("/")
_DAZ_BOT_TOKEN = os.getenv("DAZ_BOT_TOKEN", "").strip()
_DAZ_WEBHOOK_SECRET = os.getenv("DAZ_WEBHOOK_SECRET", "").strip()
_DAZ_SHARED_SECRET = os.getenv("SANDBOX_SECRET", "").strip() or os.getenv("DAZ_SECRET", "").strip()


_DAZ_BOT_USERNAME = os.getenv("DAZ_BOT_USERNAME", "").strip().lstrip("@").lower()


def _should_wake_for_update(update_json: dict) -> bool:
    """Smart wake filter: only wake Render if a DM, reply to Daz, @mention, 'daz', or /command."""
    msg = update_json.get("message") or update_json.get("edited_message") or {}
    if not isinstance(msg, dict) or not msg:
        return False
    chat = msg.get("chat") or {}
    if str(chat.get("type") or "").lower() == "private":
        return True
    text = str(msg.get("text") or msg.get("caption") or "").strip()
    low = text.lower()
    if low.startswith("/"):
        return True
    if "daz" in low:
        return True
    if _DAZ_BOT_USERNAME and f"@{_DAZ_BOT_USERNAME}" in low:
        return True
    rt = msg.get("reply_to_message") or {}
    rt_from = rt.get("from") or {}
    if isinstance(rt_from, dict) and rt_from.get("is_bot"):
        rt_un = str(rt_from.get("username") or "").strip().lower()
        if not _DAZ_BOT_USERNAME or rt_un == _DAZ_BOT_USERNAME:
            return True
    return False


def _forward_update_to_daz(update_json: dict, timeout: int = 4) -> bool:
    if not _DAZ_BOT_URL:
        return False
    headers = {"Content-Type": "application/json"}
    if _DAZ_SHARED_SECRET:
        headers["Authorization"] = f"Bearer {_DAZ_SHARED_SECRET}"
    try:
        r = requests.post(f"{_DAZ_BOT_URL}/telegram/webhook", json=update_json, headers=headers, timeout=timeout)
        return 200 <= r.status_code < 300
    except Exception:
        return False


def _send_wake_typing(update_json: dict) -> None:
    if not _DAZ_BOT_TOKEN:
        return
    try:
        msg = update_json.get("message") or update_json.get("edited_message") or {}
        cid = (msg.get("chat") or {}).get("id")
        if cid is not None:
            requests.post(
                f"https://api.telegram.org/bot{_DAZ_BOT_TOKEN}/sendChatAction",
                json={"chat_id": cid, "action": "typing"},
                timeout=3,
            )
    except Exception:
        pass


def _wake_daz_and_flush() -> None:
    global _WAKE_INFLIGHT
    try:
        cfg = _ACTIVE_CONFIG
        if cfg is not None:
            try:
                _start_daz_on_render(cfg)
                record_activity("wake", {"ok": True, "action": "auto_wake", "note": "Triggered Render resume + deploy"})
            except Exception as exc:
                logger.warning("Auto-wake Render call failed: %s", exc)
        # Poll Daz /health until awake (up to ~120s)
        awake = False
        deadline = time.time() + 120
        while time.time() < deadline:
            time.sleep(4)
            try:
                hr = requests.get(f"{_DAZ_BOT_URL}/health", timeout=4)
                if hr.status_code == 200:
                    awake = True
                    break
            except Exception:
                continue
        if awake:
            # Flush queued Telegram updates in original order
            while True:
                with _WAKE_LOCK:
                    if not _WAKE_QUEUE:
                        break
                    item = _WAKE_QUEUE.popleft()
                _forward_update_to_daz(item, timeout=6)
    finally:
        with _WAKE_LOCK:
            _WAKE_INFLIGHT = False


def _trigger_wake_async(update_json: dict | None = None) -> bool:
    global _WAKE_INFLIGHT
    started = False
    with _WAKE_LOCK:
        if update_json is not None:
            _WAKE_QUEUE.append(update_json)
        if not _WAKE_INFLIGHT:
            _WAKE_INFLIGHT = True
            started = True
    if started:
        threading.Thread(target=_wake_daz_and_flush, daemon=True).start()
    return started


def _render_api_call(config: Config, method: str, suffix: str = "") -> dict:
    if not config.render_api_key:
        raise RuntimeError("RENDER_API_KEY is not configured.")
    if not config.render_service_id:
        raise RuntimeError("RENDER_SERVICE_ID is not configured.")
    url = f"https://api.render.com/v1/services/{config.render_service_id}{suffix}"
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {config.render_api_key}",
    }
    resp = requests.request(method, url, headers=headers, timeout=20)
    resp.raise_for_status()
    if resp.text.strip():
        try:
            return resp.json()
        except ValueError:
            return {}
    return {}


async def cmd_stopdaz(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    if not update.message or not _is_owner(update.effective_user.id if update.effective_user else None, config):
        return
    try:
        await asyncio.to_thread(_render_api_call, config, "POST", "/suspend")
        await update.message.reply_text("⏸️ Daz suspended on Render (stopped using monthly hours).")
    except Exception as exc:
        await update.message.reply_text(f"Failed to stop Daz: {exc}")


def _start_daz_on_render(config: Config) -> None:
    _render_api_call(config, "POST", "/resume")
    _render_api_call(config, "POST", "/deploys")


async def cmd_startdaz(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    if not update.message or not _is_owner(update.effective_user.id if update.effective_user else None, config):
        return
    try:
        await asyncio.to_thread(_start_daz_on_render, config)
        await update.message.reply_text("▶️ Daz resumed and deploy triggered on Render (will be online in ~1 min).")
    except Exception as exc:
        await update.message.reply_text(f"Failed to start Daz: {exc}")


async def cmd_dazstatus(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    if not update.message or not _is_owner(update.effective_user.id if update.effective_user else None, config):
        return
    try:
        data = await asyncio.to_thread(_render_api_call, config, "GET")
        suspended = data.get("suspended", "unknown")
        if suspended == "suspended":
            await update.message.reply_text("⏸️ Daz is currently suspended (stopped).")
        elif suspended == "not_suspended":
            await update.message.reply_text("▶️ Daz is currently active (running).")
        else:
            await update.message.reply_text(f"Daz Render status: {suspended}")
    except Exception as exc:
        await update.message.reply_text(f"Failed to check Daz status: {exc}")


async def cmd_testvision(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config: Config = context.bot_data["config"]
    msg = update.effective_message
    if not msg or not _is_owner(update.effective_user.id if update.effective_user else None, config):
        return
    target = msg if (msg.photo or msg.sticker) else msg.reply_to_message
    file_id = ""
    if target:
        if target.photo:
            file_id = target.photo[-1].file_id
        elif target.sticker:
            thumb = target.sticker.thumbnail
            file_id = thumb.file_id if thumb else target.sticker.file_id
    if not file_id:
        await msg.reply_text("Reply to a photo/sticker (or send one with caption) using: /testvision [optional question]")
        return
    prompt = " ".join(context.args or []).strip() or "Describe this image clearly and concisely."
    await msg.reply_text("Analyzing image with vision endpoint...")
    try:
        tg_file = await context.bot.get_file(file_id)
        raw_bytes = bytes(await tg_file.download_as_bytearray())
        res = await asyncio.to_thread(analyze_image_with_vision, raw_bytes, prompt)
        await msg.reply_text(f"Vision Analysis ({res.get('model', 'vision')}):\n{res.get('analysis', '')[:3800]}")
    except Exception as exc:
        await msg.reply_text(f"Vision test failed: {exc}")


async def handle_trainer_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    chat = update.effective_chat
    user = update.effective_user
    if not msg or not chat or not user or user.id == context.bot.id:
        return

    trainer: TrainerBot = context.bot_data["trainer"]
    memory: MemoryStore = context.bot_data["memory"]
    text = (msg.text or msg.caption or "").strip()
    if not text:
        return

    if user.is_bot:
        daz_id = memory.recall("_daz_bot_id").get("value")
        is_daz_bot = bool(
            (daz_id and str(user.id) == str(daz_id))
            or "daz" in (user.username or "").lower()
        )
        if not is_daz_bot or trainer._busy:
            return
        turns = _BOT_CONSECUTIVE_TURNS.get(chat.id, 0)
        if turns >= 3:
            return
        replied_to_me = bool(
            msg.reply_to_message
            and msg.reply_to_message.from_user
            and msg.reply_to_message.from_user.id == context.bot.id
        )
        # Trainer doesn't reply to every single Daz message; skips some to avoid loops
        if random.random() > (0.75 if replied_to_me else 0.45):
            return
        _BOT_CONSECUTIVE_TURNS[chat.id] = turns + 1
        await context.bot.send_chat_action(chat_id=chat.id, action=ChatAction.TYPING)
        reply_text = await asyncio.to_thread(trainer.reply_to_daz_chat, chat.id, text)
        if reply_text:
            # Sometimes quote-reply Daz, sometimes send as a standalone message (no reply)
            if random.random() < 0.70:
                await msg.reply_text(reply_text[:4000])
            else:
                await context.bot.send_message(chat_id=chat.id, text=reply_text[:4000])
        return

    _BOT_CONSECUTIVE_TURNS[chat.id] = 0
    config: Config = context.bot_data["config"]
    if not _is_owner(user.id, config):
        return

    is_private = chat.type == ChatType.PRIVATE
    replied_to_me = bool(
        msg.reply_to_message
        and msg.reply_to_message.from_user
        and msg.reply_to_message.from_user.id == context.bot.id
    )
    bot_username = (context.bot.username or "").lower()
    mentioned = bool(bot_username and f"@{bot_username}" in text.lower())
    called_trainer = "trainer" in text.lower()

    if not (is_private or replied_to_me or mentioned or called_trainer):
        return

    await context.bot.send_chat_action(chat_id=chat.id, action=ChatAction.TYPING)
    chat_ctx = {
        "chat_id": chat.id,
        "chat_type": chat.type,
        "sender_id": user.id,
        "sender_name": user.full_name or user.username or "Owner",
    }
    resp = await asyncio.to_thread(trainer.handle_trainer_turn, chat.id, text, str(chat.type), chat_ctx)
    if resp.text:
        await msg.reply_text(resp.text[:4000])


async def _post_init(application: Application) -> None:
    await application.bot.delete_webhook(drop_pending_updates=True)
    memory: MemoryStore = application.bot_data["memory"]
    memory.remember("_trainer_bot_id", str(application.bot.id))
    if application.bot.username:
        memory.remember("_trainer_bot_username", application.bot.username)
    trainer: TrainerBot = application.bot_data["trainer"]
    asyncio.create_task(trainer.worker_loop())
    logger.info("Cleared webhook and started TrainerBot worker loop.")


def main() -> None:
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass

    port_raw = os.getenv("PORT", "").strip() or os.getenv("SERVER_PORT", "").strip()
    if port_raw.isdigit():
        _start_health_server(int(port_raw))

    global _ACTIVE_CONFIG
    config = Config()
    _ACTIVE_CONFIG = config
    config.validate()
    memory = MemoryStore(config.db_path, database_url=config.database_url)
    trainer = TrainerBot(config, memory)

    app = (
        Application.builder()
        .token(config.trainer_bot_token)
        .concurrent_updates(True)
        .post_init(_post_init)
        .build()
    )
    app.bot_data["config"] = config
    app.bot_data["memory"] = memory
    app.bot_data["trainer"] = trainer

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("train", cmd_train))
    app.add_handler(CommandHandler("files", cmd_files))
    app.add_handler(CommandHandler("read", cmd_read))
    app.add_handler(CommandHandler("providers", cmd_providers))
    app.add_handler(CommandHandler("addapi", cmd_addapi))
    app.add_handler(CommandHandler("setpool", cmd_setpool))
    app.add_handler(CommandHandler("stopdaz", cmd_stopdaz))
    app.add_handler(CommandHandler("startdaz", cmd_startdaz))
    app.add_handler(CommandHandler("dazstatus", cmd_dazstatus))
    app.add_handler(CommandHandler("testvision", cmd_testvision))
    app.add_handler(
        MessageHandler((filters.TEXT | filters.CAPTION) & ~filters.COMMAND, handle_trainer_message)
    )

    logger.info("DaZ (Trainer) %s starting polling...", BOT_VERSION)
    app.run_polling(
        poll_interval=0.0,
        timeout=10,
        drop_pending_updates=True,
        allowed_updates=Update.ALL_TYPES,
    )


if __name__ == "__main__":
    main()
