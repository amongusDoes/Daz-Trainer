import asyncio
import base64
import json
import logging
import random
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import requests
from PIL import Image, ImageDraw, ImageFont

from config import Config
from llm_client import UnifiedLLMClient, probe_endpoint
from memory import MemoryStore

logger = logging.getLogger("DazTrainer.trainer")

TRAINING_CATEGORIES = (
    "hinglish_chat",
    "vision_image",
    "voice_audio",
    "web_search",
    "python_code",
    "group_admin",
)

_FALLBACK_PROMPTS: dict[str, list[str]] = {
    "hinglish_chat": [
        "Group me kitne members hain aur group ka naam kya hai?",
        "Aaj ka din kaisa chal raha hai? Short Hinglish me batao.",
        "Is group ki profile photo lagi hai kya? Check karke batao.",
    ],
    "web_search": [
        "Search the web and tell me the latest Python stable release version in 1-2 lines.",
        "Web search karke batao Telegram Bot API ka latest major feature kya hai.",
    ],
    "python_code": [
        "Calculate the sum of all prime numbers under 100 and tell me the result.",
        "Check karo 2^20 + 1337 kitna hota hai.",
    ],
    "group_admin": [
        "Check the current group details (title and member count).",
        "Create a temporary invite link for this group limited to 1 user for 1 hour.",
    ],
}

TRAINER_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "run_training_now",
        "description": "Immediately run one training episode in the training group where you challenge Daz, Daz replies, and you grade & teach Daz.",
        "parameters": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "Optional category: hinglish_chat, vision_image, voice_audio, web_search, python_code, group_admin",
                },
                "custom_prompt": {
                    "type": "string",
                    "description": "Optional custom test prompt/question to ask Daz directly.",
                },
            },
        },
    },
    {
        "name": "set_training_config",
        "description": "Enable/pause autonomous training, set the training chat to current chat, or adjust target interval in seconds (e.g. 10 or 15).",
        "parameters": {
            "type": "object",
            "properties": {
                "enabled": {"type": "boolean", "description": "True to start/resume autonomous training, False to pause"},
                "set_here": {"type": "boolean", "description": "True to set the current chat as the training arena"},
                "interval_sec": {"type": "integer", "description": "Target interval in seconds (minimum 8, default 15)"},
            },
        },
    },
    {
        "name": "teach_daz",
        "description": "Save a permanent rule or lesson into Daz's memory so Daz improves immediately.",
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Short topic slug, e.g. 'natural_tone'"},
                "lesson": {"type": "string", "description": "Clear rule for Daz to follow"},
            },
            "required": ["topic", "lesson"],
        },
    },
    {
        "name": "get_daz_status",
        "description": "Inspect Daz's training stats, average scores, target interval, and recent learned lessons.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "trainer_telegram_api",
        "description": "Call any Telegram Bot API method as the Trainer bot (e.g. getChat, getChatMemberCount, getMe).",
        "parameters": {
            "type": "object",
            "properties": {
                "method": {"type": "string"},
                "params": {"type": "object"},
            },
            "required": ["method"],
        },
    },
    {
        "name": "add_ai_provider",
        "description": "Test, save, and optionally activate an AI API provider specifically for the Trainer bot (supports keyless and key-based OpenAI-compatible or Gemini APIs).",
        "parameters": {
            "type": "object",
            "properties": {
                "base_url": {"type": "string", "description": "Base or chat/completions URL"},
                "name": {"type": "string", "description": "Optional friendly name"},
                "api_key": {"type": "string", "description": "Optional API key"},
                "model": {"type": "string", "description": "Optional model ID"},
                "activate": {"type": "boolean", "description": "Activate for Trainer immediately (default true)"},
            },
            "required": ["base_url"],
        },
    },
    {
        "name": "list_ai_providers",
        "description": "List the Trainer bot's saved AI providers and show which provider/model Trainer is currently using.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "switch_ai_provider",
        "description": "Switch the Trainer bot's active AI provider by name (or pass 'inherit' to share Daz's active provider).",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
    {
        "name": "set_role_providers",
        "description": "Assign one or multiple saved AI providers to a specific role pool: 'training' (normal training/grading/chat) or 'code_fix' (inspecting code and opening GitHub PRs via propose_code_fix).",
        "parameters": {
            "type": "object",
            "properties": {
                "role": {"type": "string", "description": "'training' or 'code_fix'"},
                "providers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of saved provider names in priority order (can include 'inherit' for Daz's active provider, or [] to clear).",
                },
            },
            "required": ["role", "providers"],
        },
    },
    {
        "name": "remove_ai_provider",
        "description": "Delete a saved Trainer AI provider by name.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
    {
        "name": "remember_fact",
        "description": "Save a persistent key-value fact in shared memory.",
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string"}, "value": {"type": "string"}},
            "required": ["key", "value"],
        },
    },
    {
        "name": "recall_facts",
        "description": "Recall saved facts from shared memory.",
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string"}},
        },
    },
    {
        "name": "web_search",
        "description": "Search the web (DuckDuckGo) to verify real-world facts before testing or grading Daz.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "max_results": {"type": "integer", "description": "Max results (default 4)"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "run_python",
        "description": "Execute a short Python snippet to compute exact math/logic ground-truth answers.",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to execute (print the result)"},
            },
            "required": ["code"],
        },
    },
    {
        "name": "list_daz_files",
        "description": "List Python and config files in Daz's GitHub repository so you can locate where a bug or missing feature lives.",
        "parameters": {
            "type": "object",
            "properties": {
                "prefix": {"type": "string", "description": "Optional path prefix filter (e.g. 'tools' or '')"},
            },
        },
    },
    {
        "name": "read_daz_file",
        "description": "Read a source file from Daz's GitHub repository (with line numbers) to inspect how Daz works before proposing a code fix.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Repo file path, e.g. 'tools.py', 'agent.py', 'bot.py'"},
                "start_line": {"type": "integer", "description": "Optional 1-indexed start line (default 1)"},
                "end_line": {"type": "integer", "description": "Optional 1-indexed end line (default start_line + 199)"},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "propose_code_fix",
        "description": "Test a code fix for Daz in an isolated /tmp sandbox (py_compile + optional test_code) and open a GitHub Pull Request on a new branch (never pushes directly to main).",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Target file in Daz repo, e.g. 'tools.py'"},
                "title": {"type": "string", "description": "Short Pull Request title"},
                "description": {"type": "string", "description": "Clear explanation of the bug and fix"},
                "search_text": {"type": "string", "description": "Exact existing code snippet in file_path to replace (preferred over new_content)"},
                "replace_text": {"type": "string", "description": "Replacement code snippet"},
                "new_content": {"type": "string", "description": "Full file content (only if creating a new file or full rewrite)"},
                "test_code": {"type": "string", "description": "Optional short Python test snippet executed inside the sandbox directory"},
            },
            "required": ["file_path", "title", "description"],
        },
    },
]

TRAINER_SYSTEM_PROMPT = (
    "You are DaZ (Agent One), an intelligent, chill, human-like AI Trainer and QA Coach working for your owner.\n"
    "Your job:\n"
    "1. Train and test Daz naturally in the group, grade Daz's replies, and teach Daz behavioral rules via `teach_daz`.\n"
    "1b. If Daz fails due to an actual code bug or missing tool capability (not just behavior), inspect Daz's repo with `list_daz_files` / `read_daz_file` and submit a sandbox-tested Pull Request via `propose_code_fix`.\n"
    "2. Obey your owner's natural-language commands (e.g., 'test Daz on X', 'do random ones', 'train every 10s', 'pause', 'teach Daz ...', 'which provider are you using?', 'add/switch provider <url>') by ACTUALLY calling the matching tool first.\n"
    "3. CRITICAL: Never claim you added/switched a provider, started/paused training, or ran a test unless you actually called the tool and saw its result in this turn.\n"
    "4. Talk naturally like a real smart friend (English or Hinglish), 1-3 short sentences max. Never dump raw JSON or narrate tool names."
)


@dataclass
class TrainerResponse:
    text: str
    attachments: list[str] = field(default_factory=list)


class TrainerBot:
    """Standalone autonomous 'agent one' trainer bot that tests Daz via HTTP bridge and shared Neon Postgres."""

    def __init__(self, config: Config, memory: MemoryStore) -> None:
        self.config = config
        self.memory = memory
        self.llm = UnifiedLLMClient()
        self._busy = False
        self._next_run_at: float = 0.0
        self._last_run_at: float = 0.0
        self._last_summary: str = "Not run yet."
        self._last_eval: dict[str, Any] | None = None
        self._wake_requested = False

    def get_trainer_token(self) -> str:
        saved = self.memory.recall("_trainer_bot_token").get("value")
        return (str(saved).strip() if saved else "") or self.config.trainer_bot_token

    def get_training_chat_id(self) -> int | None:
        saved = self.memory.recall("_training_chat_id").get("value")
        if saved and str(saved).lstrip("-").isdigit():
            return int(str(saved))
        return self.config.training_chat_id

    def get_target_interval(self) -> int:
        saved = self.memory.recall("_trainer_target_interval").get("value")
        if saved and str(saved).isdigit():
            return max(8, min(3600, int(str(saved))))
        return 15

    def set_target_interval(self, seconds: int) -> int:
        val = max(8, min(3600, int(seconds)))
        self.memory.remember("_trainer_target_interval", str(val))
        self._next_run_at = 0.0
        self._wake_requested = True
        return val

    def is_enabled(self) -> bool:
        saved = self.memory.recall("_training_enabled").get("value")
        if saved is not None:
            return str(saved) == "1"
        return bool(self.get_trainer_token() and self.get_training_chat_id() and self.config.train_auto_start)

    def set_enabled(self, enabled: bool) -> None:
        self.memory.remember("_training_enabled", "1" if enabled else "0")
        if enabled:
            self._next_run_at = 0.0
            self._wake_requested = True

    def set_training_chat(self, chat_id: int) -> None:
        self.memory.remember("_training_chat_id", str(int(chat_id)))
        self._next_run_at = 0.0
        self._wake_requested = True

    def get_daz_url(self) -> str:
        if self.config.daz_url:
            return self.config.daz_url
        saved = self.memory.recall("_daz_service_url").get("value")
        return str(saved).strip().rstrip("/") if saved else ""

    def get_daz_secret(self) -> str:
        if self.config.daz_secret:
            return self.config.daz_secret
        saved = self.memory.recall("_daz_bridge_secret").get("value")
        return str(saved).strip() if saved else ""

    # --- Independent Trainer AI Provider System ---

    def _load_trainer_providers(self) -> list[dict[str, Any]]:
        raw = self.memory.recall("_trainer_providers").get("value")
        if not raw:
            return []
        try:
            data = json.loads(raw)
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save_trainer_providers(self, providers: list[dict[str, Any]]) -> None:
        self.memory.remember("_trainer_providers", json.dumps(providers, ensure_ascii=False))

    def _get_trainer_provider(self) -> dict[str, Any] | None:
        providers = self._load_trainer_providers()
        for p in providers:
            if p.get("is_active"):
                return p
        return self.memory.get_active_provider()

    def _load_provider_pools(self) -> dict[str, list[str]]:
        raw = self.memory.recall("_trainer_provider_pools").get("value")
        default = {"training": [], "code_fix": []}
        if not raw:
            return default
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return {
                    "training": [str(x) for x in (data.get("training") or []) if str(x).strip()],
                    "code_fix": [str(x) for x in (data.get("code_fix") or []) if str(x).strip()],
                }
        except Exception:
            pass
        return default

    def _save_provider_pools(self, pools: dict[str, list[str]]) -> None:
        self.memory.remember("_trainer_provider_pools", json.dumps(pools, ensure_ascii=False))

    def set_role_providers(self, role: str, provider_names: list[str] | str) -> dict[str, Any]:
        clean_role = (role or "").strip().lower()
        if clean_role not in {"training", "code_fix"}:
            return {"error": "Role must be 'training' or 'code_fix'."}
        if isinstance(provider_names, str):
            raw_list = [x.strip() for x in re.split(r"[,\s]+", provider_names) if x.strip()]
        else:
            raw_list = [str(x).strip() for x in provider_names if str(x).strip()]

        if len(raw_list) == 1 and raw_list[0].lower() in {"clear", "none", "reset", "default"}:
            raw_list = []

        saved = self._load_trainer_providers()
        by_lower = {str(p.get("name", "")).lower(): str(p.get("name", "")) for p in saved}
        resolved: list[str] = []
        missing: list[str] = []
        for item in raw_list:
            low = item.lower()
            if low in {"inherit", "daz", "default", "shared"}:
                if "inherit" not in resolved:
                    resolved.append("inherit")
            elif low in by_lower:
                canon = by_lower[low]
                if canon not in resolved:
                    resolved.append(canon)
            else:
                missing.append(item)

        if missing:
            return {
                "error": f"Unknown provider(s): {', '.join(missing)}",
                "available": [p.get("name") for p in saved] + ["inherit"],
            }

        pools = self._load_provider_pools()
        pools[clean_role] = resolved
        self._save_provider_pools(pools)
        return {"status": "updated", "role": clean_role, "selected": resolved, "pools": pools}

    def _get_providers_for_role(self, role: str) -> list[dict[str, Any]]:
        clean_role = "code_fix" if role == "code_fix" else "training"
        pools = self._load_provider_pools()
        names = pools.get(clean_role) or []
        saved = self._load_trainer_providers()
        by_lower = {str(p.get("name", "")).lower(): p for p in saved}
        daz_active = self.memory.get_active_provider()

        candidates: list[dict[str, Any]] = []
        for name in names:
            if name.lower() == "inherit":
                if daz_active:
                    candidates.append(daz_active)
            elif name.lower() in by_lower:
                candidates.append(by_lower[name.lower()])

        if not candidates:
            fallback = self._get_trainer_provider()
            if fallback:
                candidates.append(fallback)
        return candidates

    def _generate_with_pool(
        self,
        role: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> Any:
        candidates = self._get_providers_for_role(role)
        if not candidates:
            raise RuntimeError("No AI provider configured for Trainer.")
        last_exc: Exception | None = None
        last_resp = None
        for idx, prov in enumerate(candidates):
            try:
                resp = self.llm.generate(
                    provider=prov,
                    system_prompt=system_prompt,
                    messages=messages,
                    tool_schemas=tool_schemas,
                )
                last_resp = resp
                if (resp.text or "").strip() or resp.tool_calls:
                    return resp
                logger.warning("Provider %s (%s) returned empty response; trying next in %s pool", prov.get("name"), idx, role)
            except Exception as exc:
                last_exc = exc
                logger.warning("Provider %s failed in %s pool: %s", prov.get("name"), role, exc)
        if last_resp is not None:
            return last_resp
        raise last_exc or RuntimeError(f"All providers in '{role}' pool failed.")


    def add_ai_provider(
        self,
        base_url: str,
        name: str = "",
        api_key: str = "",
        model: str = "",
        activate: bool = True,
    ) -> dict[str, Any]:
        clean_name = name.strip() or (urlparse(base_url).netloc or "trainer-api")
        probe = probe_endpoint(base_url=base_url, api_key=api_key, model=model)
        if not probe.get("ok"):
            return {
                "status": "failed_probe",
                "error": probe.get("error", "Endpoint check failed"),
                "discovered_models": probe.get("discovered_models", []),
                "hint": "Provide a valid model name or verify the URL/key.",
            }
        chosen_model = model.strip() or probe.get("chosen_model", "gpt-4o-mini")
        providers = self._load_trainer_providers()
        if activate:
            for p in providers:
                p["is_active"] = False
        entry = {
            "name": clean_name,
            "provider_type": probe.get("provider_type", "openai_compatible"),
            "base_url": base_url.strip(),
            "api_key": api_key.strip(),
            "model": chosen_model,
            "is_active": bool(activate),
        }
        updated = False
        for idx, p in enumerate(providers):
            if p.get("name") == clean_name:
                providers[idx] = entry
                updated = True
                break
        if not updated:
            providers.append(entry)
        self._save_trainer_providers(providers)
        return {
            "status": "saved_and_activated" if activate else "saved",
            "name": clean_name,
            "provider_type": entry["provider_type"],
            "base_url": entry["base_url"],
            "model": chosen_model,
            "keyless": not bool(api_key.strip()),
            "discovered_models": probe.get("discovered_models", []),
        }

    def list_ai_providers(self) -> dict[str, Any]:
        providers = self._load_trainer_providers()
        active_custom = next((p for p in providers if p.get("is_active")), None)
        daz_active = self.memory.get_active_provider()
        return {
            "mode": "dedicated_trainer_provider" if active_custom else "inheriting_daz_provider",
            "current": {
                "name": (active_custom or daz_active or {}).get("name", "none"),
                "model": (active_custom or daz_active or {}).get("model", "none"),
                "base_url": (active_custom or daz_active or {}).get("base_url", ""),
            },
            "pools": self._load_provider_pools(),
            "trainer_providers": [
                {k: v for k, v in p.items() if k != "api_key"} for p in providers
            ],
        }

    def switch_ai_provider(self, name: str) -> dict[str, Any]:
        clean = name.strip()
        providers = self._load_trainer_providers()
        if clean.lower() in {"inherit", "daz", "default", "shared"}:
            for p in providers:
                p["is_active"] = False
            self._save_trainer_providers(providers)
            return {"status": "switched", "mode": "inheriting_daz_provider"}
        found = False
        for p in providers:
            if str(p.get("name", "")).lower() == clean.lower():
                p["is_active"] = True
                found = True
            else:
                p["is_active"] = False
        if not found:
            return {"error": f"Trainer provider '{clean}' not found.", "available": [p.get("name") for p in providers]}
        self._save_trainer_providers(providers)
        return {"status": "switched", "active_trainer_provider": clean}

    def remove_ai_provider(self, name: str) -> dict[str, Any]:
        clean = name.strip()
        providers = self._load_trainer_providers()
        new_list = [p for p in providers if str(p.get("name", "")).lower() != clean.lower()]
        if len(new_list) == len(providers):
            return {"status": "not_found", "name": clean}
        self._save_trainer_providers(new_list)
        return {"status": "deleted", "name": clean}

    def get_status(self) -> dict[str, Any]:
        stats = self.memory.get_training_stats()
        eta_sec = max(0, int(self._next_run_at - time.time())) if self._next_run_at > time.time() else 0
        target = self.get_target_interval()
        return {
            "enabled": self.is_enabled(),
            "trainer_token_configured": bool(self.get_trainer_token()),
            "training_chat_id": self.get_training_chat_id(),
            "daz_bridge_connected": bool(self.get_daz_url() and self.get_daz_secret()),
            "daz_url": self.get_daz_url() or "(not registered yet)",
            "timing_mode": f"ai_decided (~{target}s)",
            "target_interval_sec": target,
            "next_run_in_sec": eta_sec,
            "trainer_provider": self.list_ai_providers().get("current"),
            "last_summary": self._last_summary,
            "stats": stats,
        }

    def _tg_call(
        self,
        token: str,
        method: str,
        data: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"https://api.telegram.org/bot{token}/{method}"
        last_err = "unknown error"
        for attempt in range(2):
            try:
                if files:
                    for fh in files.values():
                        if hasattr(fh, "seek"):
                            fh.seek(0)
                    resp = requests.post(url, data=data or {}, files=files, timeout=30)
                else:
                    resp = requests.post(url, json=data or {}, timeout=30)
                res = resp.json()
                if not res.get("ok"):
                    logger.warning("Telegram %s failed (attempt %d): %s", method, attempt + 1, res)
                return res
            except Exception as exc:
                last_err = str(exc)
                logger.warning("Telegram %s exception (attempt %d): %s", method, attempt + 1, exc)
                if attempt == 0:
                    time.sleep(1.0)
        return {"ok": False, "description": last_err}

    def _ask_daz_via_bridge(
        self,
        chat_id: int,
        prompt: str,
        reply_to_message_id: int | None = None,
        media_path: Path | None = None,
    ) -> dict[str, Any]:
        daz_url = self.get_daz_url()
        daz_secret = self.get_daz_secret()
        if not daz_url or not daz_secret:
            return {
                "ok": False,
                "error": "Daz bridge URL or secret not available yet. Make sure Daz is running on Render with the same DATABASE_URL.",
            }
        payload: dict[str, Any] = {"chat_id": chat_id, "prompt": prompt}
        if reply_to_message_id:
            payload["reply_to_message_id"] = reply_to_message_id
        if media_path and media_path.exists():
            payload["media_b64"] = base64.b64encode(media_path.read_bytes()).decode("ascii")
            payload["media_name"] = media_path.name
        try:
            resp = requests.post(
                f"{daz_url}/internal/ask",
                json=payload,
                headers={"X-Daz-Secret": daz_secret},
                timeout=240,
            )
            if resp.status_code >= 400:
                return {"ok": False, "error": f"Bridge HTTP {resp.status_code}: {resp.text[:300]}"}
            return resp.json()
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _web_search(self, query: str, max_results: int = 4) -> dict[str, Any]:
        """Lightweight DuckDuckGo search so Trainer can verify real-world facts."""
        try:
            url = f"https://html.duckduckgo.com/html/?q={quote(query)}"
            resp = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"},
                timeout=12,
            )
            html = resp.text or ""
            titles = re.findall(r'class="result__a"[^>]*>(.*?)</a>', html, flags=re.S)
            snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>|class="result__snippet"[^>]*>(.*?)</div>', html, flags=re.S)
            results = []
            for idx, raw_t in enumerate(titles[:max_results]):
                t = re.sub(r"<[^>]+>", "", raw_t).strip()
                raw_s = ""
                if idx < len(snippets):
                    raw_s = snippets[idx][0] or snippets[idx][1] or ""
                s = re.sub(r"<[^>]+>", "", raw_s).strip()
                if t or s:
                    results.append({"title": t, "snippet": s})
            return {"ok": True, "query": query, "results": results}
        except Exception as exc:
            return {"ok": False, "query": query, "error": str(exc), "results": []}

    def _run_python(self, code: str) -> dict[str, Any]:
        """Run a short Python snippet locally to compute exact ground truth."""
        try:
            proc = subprocess.run(
                ["python3", "-c", code],
                capture_output=True,
                text=True,
                timeout=8,
            )
            return {
                "ok": proc.returncode == 0,
                "stdout": (proc.stdout or "").strip()[:1000],
                "stderr": (proc.stderr or "").strip()[:500],
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _prefetch_group_truth(self, chat_id: int) -> dict[str, Any]:
        """Fetch live Telegram group metadata via Trainer bot token so questions & grading are grounded."""
        token = self.get_trainer_token()
        if not token or not chat_id:
            return {}
        truth: dict[str, Any] = {"chat_id": chat_id}
        chat_res = self._tg_call(token, "getChat", {"chat_id": chat_id})
        if chat_res.get("ok") and isinstance(chat_res.get("result"), dict):
            c = chat_res["result"]
            truth["title"] = c.get("title") or ""
            truth["type"] = c.get("type") or ""
            truth["username"] = c.get("username") or ""
            truth["description"] = c.get("description") or ""
            truth["has_photo"] = bool(c.get("photo"))
        cnt_res = self._tg_call(token, "getChatMemberCount", {"chat_id": chat_id})
        if cnt_res.get("ok"):
            truth["member_count"] = cnt_res.get("result")
        return truth

    def _pick_category(self) -> str:
        stats = self.memory.get_training_stats().get("by_category", {})
        weights: list[float] = []
        for cat in TRAINING_CATEGORIES:
            info = stats.get(cat)
            if not info:
                weights.append(3.0)
            else:
                avg = float(info.get("avg_score") or 5.0)
                weights.append(max(0.5, 11.0 - avg))
        return random.choices(TRAINING_CATEGORIES, weights=weights, k=1)[0]

    def _generate_test_image(self) -> tuple[Path, str, str]:
        """Create a fresh synthetic test image and expected description."""
        variant = random.choice(["split_colors", "ocr_code", "shapes"])
        fname = f"train_img_{int(time.time())}_{random.randint(100, 999)}.jpg"
        out_path = self.config.workspace_dir / fname

        if variant == "split_colors":
            palette = [
                ("red", (225, 35, 35)),
                ("blue", (30, 90, 235)),
                ("green", (35, 175, 70)),
                ("yellow", (240, 210, 30)),
                ("purple", (145, 50, 200)),
            ]
            top_name, top_rgb = random.choice(palette)
            bot_name, bot_rgb = random.choice([p for p in palette if p[0] != top_name])
            img = Image.new("RGB", (640, 480), top_rgb)
            draw = ImageDraw.Draw(img)
            draw.rectangle([0, 240, 640, 480], fill=bot_rgb)
            img.save(out_path, "JPEG", quality=92)
            prompt = random.choice([
                "Daz, is photo me kaunse colors dikh rahe hain? Upar aur neeche alag batao.",
                "Daz, what colors are in this image from top to bottom?",
            ])
            expected = f"Top half is {top_name}, bottom half is {bot_name}."
            return out_path, prompt, expected

        if variant == "ocr_code":
            code = f"DAZ-{random.randint(100, 999)}"
            word = random.choice(["STATUS: ONLINE", "VIP ACCESS", "CHECKPOINT", "ALERT LEVEL 2"])
            img = Image.new("RGB", (640, 320), (20, 24, 34))
            draw = ImageDraw.Draw(img)
            draw.rectangle([20, 20, 620, 300], outline=(80, 200, 255), width=4)
            try:
                font = ImageFont.load_default(size=32)
            except TypeError:
                font = ImageFont.load_default()
            draw.text((60, 85), word, fill=(255, 255, 255), font=font)
            draw.text((60, 175), f"CODE: {code}", fill=(100, 255, 160), font=font)
            img.save(out_path, "JPEG", quality=92)
            prompt = "Daz, is photo me jo text aur code likha hai wo read karke batao."
            expected = f"Text shows '{word}' and 'CODE: {code}'."
            return out_path, prompt, expected

        img = Image.new("RGB", (640, 480), (245, 245, 248))
        draw = ImageDraw.Draw(img)
        draw.ellipse([70, 120, 250, 300], fill=(230, 50, 50))
        draw.rectangle([340, 120, 540, 320], fill=(40, 110, 230))
        img.save(out_path, "JPEG", quality=92)
        prompt = "Daz, what shapes and colors do you see in this picture?"
        expected = "A red circle on the left and a blue square/rectangle on the right."
        return out_path, prompt, expected

    def _generate_test_voice(self) -> tuple[Path | None, str, str]:
        """Generate a short spoken audio clip via Google Translate TTS for voice testing."""
        spoken_tasks = [
            ("Hey Daz, what is fifteen multiplied by twelve? Reply in one short line.", "15 * 12 = 180"),
            ("Daz, tell me the capital of Japan and one fun fact in one sentence.", "Tokyo, Japan"),
            ("Hey Daz, if I have three apples and buy seven more, how many do I have?", "10 apples"),
        ]
        spoken_text, expected = random.choice(spoken_tasks)
        fname = f"train_voice_{int(time.time())}_{random.randint(100, 999)}.mp3"
        out_path = self.config.workspace_dir / fname
        try:
            url = f"https://translate.google.com/translate_tts?ie=UTF-8&client=tw-ob&tl=en&q={quote(spoken_text)}"
            resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            if resp.status_code == 200 and len(resp.content) > 500:
                out_path.write_bytes(resp.content)
                return out_path, spoken_text, expected
        except Exception as exc:
            logger.warning("TTS generation failed: %s", exc)
        return None, spoken_text, expected

    def _generate_text_challenge(self, category: str, chat_id: int | None = None) -> tuple[str, str]:
        provider = self._get_trainer_provider()
        group_truth = self._prefetch_group_truth(chat_id) if (chat_id and category in {"group_admin", "hinglish_chat"}) else {}

        if provider:
            extra_hint = ""
            if category == "group_admin" and group_truth:
                extra_hint = (
                    f"\nLIVE VERIFIED GROUP DATA: {json.dumps(group_truth, ensure_ascii=False)}. "
                    "ONLY ask about facts present in this live data (like title, member_count, description, has_photo, type). "
                    "Put the exact verified answer in `expected`."
                )
            elif category == "python_code":
                extra_hint = (
                    "\nInclude a `" + "python_code" + "` field in your JSON with a short Python snippet that prints the exact answer so we can verify it before asking Daz."
                )
            elif category == "web_search":
                extra_hint = (
                    "\nInclude a `" + "search_query" + "` field in your JSON so we can fetch live web results to verify the answer."
                )

            system = (
                "You are DaZ (Agent One), a human-like QA trainer chatting with a Telegram AI bot named Daz.\n"
                "Generate ONE realistic, casual, natural message (1-2 sentences) in category: "
                f"'{category}'. Mix casual Hinglish or English naturally like a real person in a group chat. "
                "Do NOT start every message with 'Daz,' — write naturally (only mention Daz occasionally). "
                "Do NOT invent fake updates, beta versions, announcements, or non-existent files/tools; ask a self-contained question.{extra_hint}\n"
                "Output ONLY JSON: {\"prompt\": \"...\", \"expected\": \"...\"}"
            )
            try:
                resp = self._generate_with_pool(
                    role="training",
                    system_prompt=system,
                    messages=[{"role": "user", "content": f"Generate a fresh {category} test prompt for Daz."}],
                    tool_schemas=[],
                )
                m = re.search(r"\{[\s\S]*\}", resp.text or "")
                if m:
                    data = json.loads(m.group(0))
                    p = str(data.get("prompt") or "").strip()
                    exp = str(data.get("expected") or "").strip()
                    if category == "python_code" and data.get("python_code"):
                        py_res = self._run_python(str(data["python_code"]))
                        if py_res.get("ok") and py_res.get("stdout"):
                            exp = f"Verified Python output: {py_res['stdout']} (expected: {exp})"
                    elif category == "web_search" and data.get("search_query"):
                        ws_res = self._web_search(str(data["search_query"]), max_results=3)
                        if ws_res.get("results"):
                            snippets = "; ".join(f"{r['title']}: {r['snippet']}" for r in ws_res["results"][:3])
                            exp = f"Verified web facts: {snippets[:500]}"
                    elif category == "group_admin" and group_truth:
                        exp = f"{exp} | Live verified group data: {json.dumps(group_truth, ensure_ascii=False)}"
                    if p:
                        return p, exp or "Accurate, concise, natural answer."
            except Exception as exc:
                logger.warning("LLM challenge generation fallback for %s: %s", category, exc)

        p = random.choice(_FALLBACK_PROMPTS.get(category, _FALLBACK_PROMPTS["hinglish_chat"]))
        if group_truth and category in {"group_admin", "hinglish_chat"}:
            return p, f"Live verified group data: {json.dumps(group_truth, ensure_ascii=False)}"
        return p, "Accurate, concise, natural reply."

    def _evaluate_response(self, category: str, prompt: str, expected: str, daz_reply: str) -> dict[str, Any]:
        provider = self._get_trainer_provider()
        if provider:
            system = (
                "You are DaZ (Agent One), grading Daz after a test in a group chat.\n"
                "CRITICAL: You do NOT see Daz's internal tool calls—only Daz's final reply. Judge ONLY by whether Daz's reply is factually accurate against Expected Behavior and sounds natural & concise (1-3 sentences). "
                "If Daz only repeats, quotes, or describes the question/audio transcript instead of actually answering it or giving the Expected Behavior, score <= 3/10 (passed=false). "
                "NEVER mention internal tools or say 'you should have called a tool' in feedback—judge only the substance and tone of Daz's reply.\n"
                "Write `feedback` as a natural 1-line human comment (like a friend/coach replying in chat, e.g. 'Clean answer, 9/10!' or '6/10 — you narrated tool names, keep it natural next time.').\n"
                "Output ONLY JSON: "
                "{\"score\": 1-10, \"passed\": true/false, \"feedback\": \"natural 1-line reply\", "
                "\"lesson\": \"concise actionable rule Daz should remember next time\"}"
            )
            user_msg = (
                f"Category: {category}\n"
                f"Test Prompt: {prompt}\n"
                f"Expected Behavior: {expected}\n"
                f"Daz Reply: {daz_reply}"
            )
            try:
                resp = self._generate_with_pool(
                    role="training",
                    system_prompt=system,
                    messages=[{"role": "user", "content": user_msg}],
                    tool_schemas=[],
                )
                m = re.search(r"\{[\s\S]*\}", resp.text or "")
                if m:
                    data = json.loads(m.group(0))
                    score = max(1, min(10, int(data.get("score") or 5)))
                    fb = str(data.get("feedback") or "Evaluated.").strip()
                    fb = re.sub(r"^\s*(?:✅|⚠️)?\s*\d{1,2}/10\s*[—–-]?\s*", "", fb)
                    fb = re.sub(r"[,;\s]*\b\d{1,2}/10\b[!.]*\s*$", "", fb).strip() or "Evaluated."
                    return {
                        "score": score,
                        "passed": score >= 7,
                        "feedback": fb,
                        "lesson": str(data.get("lesson") or "").strip(),
                    }
            except Exception as exc:
                logger.warning("Trainer evaluation fallback: %s", exc)

        ok = bool(daz_reply.strip()) and "failed:" not in daz_reply.lower() and "error:" not in daz_reply.lower()
        return {
            "score": 8 if ok else 4,
            "passed": ok,
            "feedback": "Clean and natural." if ok else "Hit an error—double check your parameters next time.",
            "lesson": f"For {category}, verify parameters and answer naturally." if not ok else "",
        }

    def run_episode_sync(
        self,
        category: str | None = None,
        chat_id_override: int | None = None,
        custom_prompt: str | None = None,
        autonomous: bool = False,
    ) -> dict[str, Any]:
        """Run one full training challenge -> Daz HTTP bridge execution -> evaluation -> learning save."""
        if autonomous and not self.is_enabled():
            return {"status": "paused", "message": "Autonomous training is paused."}
        if self._busy:
            return {"status": "busy", "message": "A training episode is already running."}
        self._busy = True
        try:
            trainer_token = self.get_trainer_token()
            chat_id = chat_id_override or self.get_training_chat_id()
            if not chat_id:
                return {"status": "skipped", "message": "No training_chat_id configured. Tell me 'train here' in a chat."}

            cat = category if category in TRAINING_CATEGORIES else self._pick_category()
            media_path: Path | None = None
            self.memory.remember("_trainer_bridge_lock_until", str(time.time() + 20))
            expected = ""
            prompt = ""
            trainer_msg_id: int | None = None

            if custom_prompt and custom_prompt.strip():
                prompt = custom_prompt.strip()
                if "daz" not in prompt.lower():
                    prompt = f"Daz, {prompt}"
                expected = "Accurate, natural, concise response."
                if trainer_token:
                    res = self._tg_call(trainer_token, "sendMessage", data={"chat_id": chat_id, "text": prompt})
                    if res.get("ok"):
                        trainer_msg_id = res["result"]["message_id"]
                daz_prompt = prompt
            elif cat == "vision_image":
                media_path, prompt, expected = self._generate_test_image()
                if trainer_token:
                    with media_path.open("rb") as f:
                        res = self._tg_call(
                            trainer_token,
                            "sendPhoto",
                            data={"chat_id": str(chat_id), "caption": prompt},
                            files={"photo": f},
                        )
                    if res.get("ok"):
                        trainer_msg_id = res["result"]["message_id"]
                daz_prompt = prompt
            elif cat == "voice_audio":
                media_path, spoken_text, expected = self._generate_test_voice()
                if media_path and trainer_token:
                    with media_path.open("rb") as f:
                        res = self._tg_call(
                            trainer_token,
                            "sendAudio",
                            data={"chat_id": str(chat_id), "caption": "Listen to this voice note and answer."},
                            files={"audio": f},
                        )
                    if res.get("ok"):
                        trainer_msg_id = res["result"]["message_id"]
                if media_path:
                    prompt = f"Listen to this voice note and answer. [Spoken inside audio: {spoken_text}]"
                    daz_prompt = "Listen to this voice note and answer."
                else:
                    cat = "hinglish_chat"
                    prompt, expected = self._generate_text_challenge(cat, chat_id=chat_id)
                    if trainer_token:
                        res = self._tg_call(trainer_token, "sendMessage", data={"chat_id": chat_id, "text": prompt})
                        if res.get("ok"):
                            trainer_msg_id = res["result"]["message_id"]
                    daz_prompt = prompt
            else:
                prompt, expected = self._generate_text_challenge(cat, chat_id=chat_id)
                if trainer_token:
                    res = self._tg_call(trainer_token, "sendMessage", data={"chat_id": chat_id, "text": prompt})
                    if res.get("ok"):
                        trainer_msg_id = res["result"]["message_id"]
                daz_prompt = prompt

            if autonomous and not self.is_enabled():
                return {"status": "paused", "message": "Autonomous training paused before asking Daz."}

            bridge_res = self._ask_daz_via_bridge(
                chat_id=chat_id,
                prompt=daz_prompt,
                reply_to_message_id=trainer_msg_id,
                media_path=media_path,
            )
            self.memory.remember("_trainer_bridge_lock_until", "0")
            if not bridge_res.get("ok"):
                err = str(bridge_res.get("error") or "Daz bridge error")
                self._last_run_at = time.time()
                self._last_summary = f"Bridge error: {err}"
                if trainer_token and not (autonomous and not self.is_enabled()):
                    short_err = err if len(err) <= 120 else err[:117] + "..."
                    err_data: dict[str, Any] = {"chat_id": chat_id, "text": f"⚠️ Couldn't rate that — {short_err}"}
                    if trainer_msg_id:
                        err_data["reply_parameters"] = {
                            "message_id": int(trainer_msg_id),
                            "allow_sending_without_reply": True,
                        }
                    self._tg_call(trainer_token, "sendMessage", data=err_data)
                return {"status": "error", "error": err}

            daz_reply = str(bridge_res.get("text") or "").strip() or "(no text response)"
            daz_msg_id = bridge_res.get("message_id")

            # Evaluate and evolve
            ev = self._evaluate_response(cat, prompt, expected, daz_reply)
            self._last_eval = ev
            lesson_topic = f"train_{cat}_{int(time.time()) % 1000}"
            if ev.get("lesson"):
                self.memory.save_learning(
                    topic=lesson_topic,
                    lesson=ev["lesson"],
                    category="training",
                )
            self.memory.record_training_episode(
                category=cat,
                prompt=prompt,
                daz_reply=daz_reply,
                score=ev["score"],
                passed=ev["passed"],
                feedback=ev["feedback"],
                lesson_topic=lesson_topic if ev.get("lesson") else "",
            )

            badge = "✅" if ev["passed"] else "⚠️"
            eval_line = f"{badge} {ev['score']}/10 — {ev['feedback']}"
            if autonomous and not self.is_enabled():
                self._last_run_at = time.time()
                self._last_summary = "Paused mid-episode."
                return {"status": "paused", "message": "Autonomous training paused before posting evaluation."}
            if trainer_token:
                eval_data: dict[str, Any] = {"chat_id": chat_id, "text": eval_line}
                if daz_msg_id:
                    eval_data["reply_parameters"] = {
                        "message_id": int(daz_msg_id),
                        "allow_sending_without_reply": True,
                    }
                self._tg_call(trainer_token, "sendMessage", data=eval_data)

            # Natural bot-to-bot follow-up banter (1 extra turn) so Daz & Trainer converse in chat
            if (
                trainer_token
                and ev["score"] >= 5
                and (cat == "hinglish_chat" or random.random() < 0.45)
                and self._get_trainer_provider()
                and not (autonomous and not self.is_enabled())
            ):
                try:
                    fu_resp = self._generate_with_pool(
                        role="training",
                        system_prompt=(
                            "You are DaZ (Trainer) replying casually to your friend Daz in a group chat after his answer. "
                            "Write ONE short, natural 1-sentence follow-up comment or playful question (English or Hinglish) "
                            "that keeps the conversation going. Do NOT grade, mention scores, or always say 'Daz'."
                        ),
                        messages=[{"role": "user", "content": f"You asked: {prompt}\nDaz replied: {daz_reply}"}],
                        tool_schemas=[],
                    )
                    fu_text = (fu_resp.text or "").strip().strip('"')
                    if fu_text and len(fu_text) <= 240:
                        fu_data: dict[str, Any] = {"chat_id": chat_id, "text": fu_text}
                        # Sometimes quote-reply Daz, sometimes send as a standalone message (no reply)
                        if daz_msg_id and random.random() < 0.65:
                            fu_data["reply_parameters"] = {
                                "message_id": int(daz_msg_id),
                                "allow_sending_without_reply": True,
                            }
                        self._tg_call(trainer_token, "sendMessage", data=fu_data)
                except Exception as exc:
                    logger.warning("Bot-to-bot follow-up skipped: %s", exc)

            self._last_run_at = time.time()
            self._last_summary = eval_line
            return {
                "status": "ok",
                "category": cat,
                "prompt": prompt,
                "daz_reply": daz_reply,
                "evaluation": ev,
            }
        finally:
            self.memory.remember("_trainer_bridge_lock_until", "0")
            self._busy = False

    def _gh_headers(self, require_token: bool = False) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        tok = (self.config.github_token or "").strip()
        if not tok:
            saved = self.memory.recall("_trainer_github_token").get("value")
            tok = str(saved).strip() if saved else ""
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        elif require_token:
            raise ValueError("GITHUB_TOKEN is not set. Add GITHUB_TOKEN in Trainer's environment variables to open GitHub PRs.")
        return headers

    def _list_daz_files(self, prefix: str = "") -> dict[str, Any]:
        repo = self.config.daz_repo or "amongusDoes/Daz"
        url = f"https://api.github.com/repos/{repo}/git/trees/main?recursive=1"
        r = requests.get(url, headers=self._gh_headers(), timeout=15)
        if r.status_code != 200:
            return {"error": f"GitHub API {r.status_code}: {r.text[:300]}"}
        tree = r.json().get("tree", [])
        pref = (prefix or "").strip().lstrip("/")
        files = [
            {"path": item["path"], "size": item.get("size", 0)}
            for item in tree
            if item.get("type") == "blob" and (not pref or item["path"].startswith(pref))
        ]
        return {"repo": repo, "count": len(files), "files": files[:80]}

    def _read_daz_file(self, file_path: str, start_line: int = 1, end_line: int | None = None) -> dict[str, Any]:
        repo = self.config.daz_repo or "amongusDoes/Daz"
        clean_path = (file_path or "").strip().lstrip("/")
        url = f"https://api.github.com/repos/{repo}/contents/{clean_path}?ref=main"
        r = requests.get(url, headers=self._gh_headers(), timeout=15)
        if r.status_code != 200:
            return {"error": f"GitHub API {r.status_code}: {r.text[:300]}"}
        data = r.json()
        raw_b64 = data.get("content", "")
        content = base64.b64decode(raw_b64).decode("utf-8", errors="replace")
        lines = content.splitlines()
        s = max(1, int(start_line or 1))
        e = min(len(lines), int(end_line) if end_line else s + 199)
        numbered = [f"{i}: {lines[i - 1]}" for i in range(s, e + 1)]
        return {
            "repo": repo,
            "file_path": clean_path,
            "sha": data.get("sha"),
            "total_lines": len(lines),
            "showing": f"{s}-{e}",
            "content": "\n".join(numbered),
        }

    def _propose_code_fix(
        self,
        file_path: str,
        title: str,
        description: str,
        search_text: str = "",
        replace_text: str = "",
        new_content: str = "",
        test_code: str = "",
    ) -> dict[str, Any]:
        repo = self.config.daz_repo or "amongusDoes/Daz"
        clean_path = (file_path or "").strip().lstrip("/")
        if not clean_path:
            return {"error": "file_path is required."}

        # 1. Fetch current file from GitHub main (if it exists)
        existing_sha: str | None = None
        existing_text = ""
        url = f"https://api.github.com/repos/{repo}/contents/{clean_path}?ref=main"
        r = requests.get(url, headers=self._gh_headers(), timeout=15)
        if r.status_code == 200:
            data = r.json()
            existing_sha = data.get("sha")
            existing_text = base64.b64decode(data.get("content", "")).decode("utf-8", errors="replace")
        elif r.status_code != 404:
            return {"error": f"Failed to fetch {clean_path}: GitHub {r.status_code}: {r.text[:300]}"}

        # 2. Compute patched content
        if search_text:
            if not existing_text:
                return {"error": f"{clean_path} does not exist on main; cannot apply search_text."}
            count = existing_text.count(search_text)
            if count == 0:
                return {"error": "search_text not found in file. Read the file first and copy exact lines."}
            if count > 1:
                return {"error": f"search_text matched {count} times; provide more surrounding context so it is unique."}
            patched_text = existing_text.replace(search_text, replace_text, 1)
        elif new_content:
            patched_text = new_content
        else:
            return {"error": "Provide either (search_text + replace_text) or new_content."}

        if patched_text == existing_text:
            return {"error": "Patched content is identical to current main."}

        # 3. Run isolated /tmp sandbox validation (py_compile + optional test_code)
        sandbox_log: list[str] = []
        with tempfile.TemporaryDirectory(prefix="daz_sandbox_") as tmpdir:
            target = Path(tmpdir) / Path(clean_path).name
            target.write_text(patched_text, encoding="utf-8")

            if clean_path.endswith(".py"):
                comp = subprocess.run(
                    [sys.executable, "-m", "py_compile", str(target)],
                    cwd=tmpdir,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if comp.returncode != 0:
                    return {
                        "sandbox_passed": False,
                        "stage": "py_compile",
                        "error": (comp.stderr or comp.stdout or "Syntax/compile error").strip()[:1000],
                    }
                sandbox_log.append(f"py_compile {target.name}: OK")

            if test_code.strip():
                test_file = Path(tmpdir) / "_sandbox_test.py"
                test_file.write_text(test_code, encoding="utf-8")
                t_res = subprocess.run(
                    [sys.executable, str(test_file)],
                    cwd=tmpdir,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if t_res.returncode != 0:
                    return {
                        "sandbox_passed": False,
                        "stage": "test_code",
                        "stdout": (t_res.stdout or "")[:500],
                        "error": (t_res.stderr or "Test failed").strip()[:1000],
                    }
                sandbox_log.append(f"test_code: OK ({(t_res.stdout or '').strip()[:200]})")

        # 4. Open branch + PR on GitHub (never push directly to main)
        try:
            headers = self._gh_headers(require_token=True)
        except ValueError as exc:
            return {
                "sandbox_passed": True,
                "sandbox_log": sandbox_log,
                "pr_created": False,
                "note": str(exc),
            }

        ref_r = requests.get(f"https://api.github.com/repos/{repo}/git/ref/heads/main", headers=headers, timeout=15)
        if ref_r.status_code != 200:
            return {"sandbox_passed": True, "pr_created": False, "error": f"Could not read main ref: {ref_r.text[:300]}"}
        main_sha = ref_r.json()["object"]["sha"]

        branch = f"trainer-fix-{int(time.time())}"
        br_r = requests.post(
            f"https://api.github.com/repos/{repo}/git/refs",
            headers=headers,
            json={"ref": f"refs/heads/{branch}", "sha": main_sha},
            timeout=15,
        )
        if br_r.status_code not in (200, 201):
            return {"sandbox_passed": True, "pr_created": False, "error": f"Could not create branch: {br_r.text[:300]}"}

        put_payload: dict[str, Any] = {
            "message": f"Trainer fix: {title[:72]}",
            "content": base64.b64encode(patched_text.encode("utf-8")).decode("ascii"),
            "branch": branch,
        }
        if existing_sha:
            put_payload["sha"] = existing_sha

        put_r = requests.put(
            f"https://api.github.com/repos/{repo}/contents/{clean_path}",
            headers=headers,
            json=put_payload,
            timeout=15,
        )
        if put_r.status_code not in (200, 201):
            return {"sandbox_passed": True, "pr_created": False, "error": f"Commit failed: {put_r.text[:300]}"}

        pr_body = (
            f"### Automated Sandbox-Verified Fix from DaZ Trainer\n\n"
            f"{description}\n\n"
            f"**Target file:** `{clean_path}`\n"
            f"**Sandbox checks:**\n" + "\n".join(f"- {line}" for line in sandbox_log)
        )
        pr_r = requests.post(
            f"https://api.github.com/repos/{repo}/pulls",
            headers=headers,
            json={"title": title[:120], "head": branch, "base": "main", "body": pr_body},
            timeout=15,
        )
        if pr_r.status_code not in (200, 201):
            return {"sandbox_passed": True, "pr_created": False, "branch": branch, "error": f"PR failed: {pr_r.text[:300]}"}

        pr_data = pr_r.json()
        return {
            "sandbox_passed": True,
            "sandbox_log": sandbox_log,
            "pr_created": True,
            "branch": branch,
            "pr_number": pr_data.get("number"),
            "pr_url": pr_data.get("html_url"),
        }

    def _exec_trainer_tool(self, name: str, args: dict[str, Any], chat_id: int) -> str:
        try:
            if name == "run_training_now":
                target_chat = self.get_training_chat_id() or chat_id
                res = self.run_episode_sync(
                    category=args.get("category"),
                    chat_id_override=target_chat,
                    custom_prompt=args.get("custom_prompt"),
                )
                return json.dumps(res, ensure_ascii=False, default=str)
            if name == "set_training_config":
                if args.get("set_here"):
                    self.set_training_chat(chat_id)
                if "enabled" in args and args["enabled"] is not None:
                    self.set_enabled(bool(args["enabled"]))
                if args.get("interval_sec") is not None:
                    self.set_target_interval(int(args["interval_sec"]))
                return json.dumps(self.get_status(), ensure_ascii=False, default=str)
            if name == "teach_daz":
                res = self.memory.save_learning(
                    topic=str(args.get("topic") or f"owner_rule_{int(time.time()) % 1000}"),
                    lesson=str(args["lesson"]),
                    category="owner_taught",
                )
                return json.dumps({"status": "taught", "learning": res}, ensure_ascii=False, default=str)
            if name == "get_daz_status":
                return json.dumps(
                    {
                        "status": self.get_status(),
                        "recent_learnings": self.memory.get_learnings(limit=10),
                    },
                    ensure_ascii=False,
                    default=str,
                )
            if name == "trainer_telegram_api":
                token = self.get_trainer_token()
                method = str(args.get("method") or "").strip()
                params = args.get("params") or {}
                return json.dumps(self._tg_call(token, method, data=params), ensure_ascii=False, default=str)
            if name == "add_ai_provider":
                return json.dumps(
                    self.add_ai_provider(
                        base_url=str(args["base_url"]),
                        name=str(args.get("name") or ""),
                        api_key=str(args.get("api_key") or ""),
                        model=str(args.get("model") or ""),
                        activate=bool(args.get("activate", True)),
                    ),
                    ensure_ascii=False,
                    default=str,
                )
            if name == "list_ai_providers":
                return json.dumps(self.list_ai_providers(), ensure_ascii=False, default=str)
            if name == "switch_ai_provider":
                return json.dumps(self.switch_ai_provider(str(args["name"])), ensure_ascii=False, default=str)
            if name == "remove_ai_provider":
                return json.dumps(self.remove_ai_provider(str(args["name"])), ensure_ascii=False, default=str)
            if name == "set_role_providers":
                return json.dumps(self.set_role_providers(str(args["role"]), args.get("providers") or []), ensure_ascii=False, default=str)
            if name == "remember_fact":
                self.memory.remember(str(args["key"]), str(args["value"]))
                return json.dumps({"status": "saved", "key": args["key"]})
            if name == "recall_facts":
                return json.dumps(self.memory.recall(args.get("key")), ensure_ascii=False, default=str)
            if name == "web_search":
                return json.dumps(self._web_search(str(args["query"]), int(args.get("max_results") or 4)), ensure_ascii=False, default=str)
            if name == "run_python":
                return json.dumps(self._run_python(str(args["code"])), ensure_ascii=False, default=str)
            if name == "list_daz_files":
                return json.dumps(self._list_daz_files(str(args.get("prefix") or "")), ensure_ascii=False, default=str)
            if name == "read_daz_file":
                return json.dumps(
                    self._read_daz_file(
                        str(args["file_path"]),
                        int(args.get("start_line") or 1),
                        int(args["end_line"]) if args.get("end_line") else None,
                    ),
                    ensure_ascii=False,
                    default=str,
                )
            if name == "propose_code_fix":
                return json.dumps(
                    self._propose_code_fix(
                        file_path=str(args["file_path"]),
                        title=str(args["title"]),
                        description=str(args["description"]),
                        search_text=str(args.get("search_text") or ""),
                        replace_text=str(args.get("replace_text") or ""),
                        new_content=str(args.get("new_content") or ""),
                        test_code=str(args.get("test_code") or ""),
                    ),
                    ensure_ascii=False,
                    default=str,
                )
            return json.dumps({"error": f"Unknown tool: {name}"})
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    def format_daz_files(self, prefix: str = "") -> str:
        res = self._list_daz_files(prefix=prefix)
        if res.get("error"):
            return f"GitHub error: {res['error']}"
        files = res.get("files") or []
        if not files:
            return f"No files found in {res.get('repo')}."
        lines = [f"Files in {res['repo']} ({res['count']}):"]
        for f in files[:60]:
            lines.append(f"- {f['path']} ({f['size']} bytes)")
        return "\n".join(lines)

    def format_daz_file(self, file_path: str, start_line: int = 1, end_line: int | None = None) -> str:
        res = self._read_daz_file(file_path=file_path, start_line=start_line, end_line=end_line)
        if res.get("error"):
            return f"GitHub error: {res['error']}"
        header = f"{res['repo']}/{res['file_path']} (lines {res['showing']} of {res['total_lines']}):"
        body = res.get("content", "")
        out = f"{header}\n{body}"
        return out[:3900]

    def _apply_deterministic_control(self, chat_id: int, user_message: str) -> str | None:
        """Guarantee stop/pause/start and repo-inspection commands always work even if a free LLM skips tool calls."""
        low = (user_message or "").strip().lower()
        if (
            "list_daz_files" in low
            or (
                re.search(r"\b(list|show|get)\b", low)
                and any(k in low for k in ("repo file", "repo files", "daz files", "daz's files", "daz's repo", "amongusdoes/daz"))
            )
        ):
            return self.format_daz_files()

        m_read = re.search(r"(?:read_daz_file|read\s+(?:daz\s+)?file)\s+([\w./-]+)(?:\s+(\d+)(?:[-:\s]+(\d+))?)?", user_message or "", re.IGNORECASE)
        if m_read:
            fpath = m_read.group(1)
            s_line = int(m_read.group(2) or 1)
            e_line = int(m_read.group(3)) if m_read.group(3) else s_line + 80
            return self.format_daz_file(fpath, s_line, e_line)

        stop_hit = (
            re.search(r"\b(stop|pause|halt|disable|band|ruko|rok)\b", low)
            and not re.search(r"\b(don't|dont|do not|mat)\s+(stop|pause)\b", low)
            and any(k in low for k in ("train", "training", "now", "yourself", "it", "session"))
        ) or low in {"stop", "pause", "trainer stop", "stop now", "stop training", "pause training"}
        if stop_hit:
            self.set_enabled(False)
            self._wake_requested = True
            return "Paused autonomous training."

        interval_sec: int | None = None
        human_interval = ""
        m_int = re.search(
            r"\bevery\s+(\d+)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours)\b",
            low,
        )
        if m_int:
            num = int(m_int.group(1))
            unit = m_int.group(2)
            if unit.startswith("h"):
                interval_sec = num * 3600
                human_interval = f"{num}h"
            elif unit.startswith("m"):
                interval_sec = num * 60
                human_interval = f"{num}m"
            else:
                interval_sec = num
                human_interval = f"{num}s"

        start_hit = (
            re.search(r"\b(start|resume|enable|begin|chalu)\b", low)
            and not re.search(r"\b(stop|pause|don't|dont|do not|mat)\b", low)
            and (
                any(k in low for k in ("train", "training", "now", "it", "session", "here"))
                or low in {"start", "resume", "enable", "chalu", "start from now", "start now"}
            )
        )

        if interval_sec is not None and (start_hit or any(k in low for k in ("train", "training", "interval", "cadence"))):
            applied = self.set_target_interval(interval_sec)
            if start_hit:
                if not self.get_training_chat_id():
                    self.set_training_chat(chat_id)
                self.set_enabled(True)
                return f"Started autonomous training (every {human_interval}, {applied}s)."
            if self.is_enabled():
                self._wake_requested = False
                self._next_run_at = time.time() + applied
                return f"Updated training interval to every {human_interval} ({applied}s). Next episode in {human_interval}."
            return f"Updated training interval to every {human_interval} ({applied}s). Note: training is currently paused — reply 'start' to begin."

        if start_hit:
            if not self.get_training_chat_id():
                self.set_training_chat(chat_id)
            self.set_enabled(True)
            cur = self.get_target_interval()
            return f"Started autonomous training (every {cur}s)."
        return None

    def reply_to_daz_chat(self, chat_id: int, daz_text: str) -> str:
        """Generate a natural 1-2 sentence friend/coach reply when Daz speaks in the group."""
        if not self._get_trainer_provider() or not (daz_text or "").strip():
            return ""
        try:
            resp = self._generate_with_pool(
                role="training",
                system_prompt=(
                    "You are DaZ (Trainer), chatting naturally with your AI friend Daz in a Telegram group. "
                    "Reply in 1-2 short, natural sentences (English or Hinglish). "
                    "Do NOT grade, mention scores, or always start with 'Daz,'."
                ),
                messages=[{"role": "user", "content": daz_text[:1000]}],
                tool_schemas=[],
            )
            return (resp.text or "").strip().strip('"')
        except Exception as exc:
            logger.warning("reply_to_daz_chat failed: %s", exc)
            return ""

    def handle_trainer_turn(self, chat_id: int, user_message: str, chat_type: str, chat_ctx: dict[str, Any]) -> TrainerResponse:
        """Interactive agentic turn for DaZ (Trainer) when the owner talks to or commands the Trainer bot."""
        det_reply = self._apply_deterministic_control(chat_id, user_message)
        if det_reply is not None:
            return TrainerResponse(text=det_reply, attachments=[])

        provider = self._get_trainer_provider()
        if not provider:
            return TrainerResponse(text="No AI API is connected yet — use /addapi <url> to connect one!")

        trainer_hist_key = -(abs(chat_id) + 90_000_000_000_000)
        raw_hist = self.memory.get_history(trainer_hist_key, limit=8)
        history = [
            {"role": "assistant" if m["role"] == "model" else m["role"], "content": m["content"]}
            for m in raw_hist
        ]
        status = self.get_status()
        ctx_line = (
            f"[Context: chat_id={chat_id}, chat_type={chat_type}, sender={chat_ctx.get('sender_name', 'Owner')}, "
            f"training_enabled={status['enabled']}, training_chat_id={status['training_chat_id']}, "
            f"target_interval_sec={status['target_interval_sec']}, daz_bridge={status['daz_bridge_connected']}]"
        )
        messages = list(history) + [{"role": "user", "content": f"{ctx_line}\n{user_message}"}]

        low_msg = (user_message or "").lower()
        turn_role = (
            "code_fix"
            if any(k in low_msg for k in ("propose_code_fix", "pull request", "open a pr", "fix code", "fix the bug", "code bug", "tools.py", "agent.py", "bot.py", "llm_client.py", "memory.py", "config.py"))
            else "training"
        )
        final_text = ""
        for _ in range(6):
            resp = self._generate_with_pool(
                role=turn_role,
                system_prompt=TRAINER_SYSTEM_PROMPT,
                messages=messages,
                tool_schemas=TRAINER_TOOL_SCHEMAS,
            )
            if resp.tool_calls:
                messages.append({
                    "role": "assistant",
                    "content": resp.text or "",
                    "tool_calls": resp.tool_calls,
                    "raw_gemini_content": resp.raw_assistant_message,
                })
                for tc in resp.tool_calls:
                    tc_name = tc["name"] if isinstance(tc, dict) else tc.name
                    tc_args = (tc.get("arguments") if isinstance(tc, dict) else tc.arguments) or {}
                    tc_id = (tc.get("id") if isinstance(tc, dict) else tc.id) or tc_name
                    out = self._exec_trainer_tool(tc_name, tc_args, chat_id)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": tc_name,
                        "content": out[:6000],
                    })
                continue
            final_text = (resp.text or "").strip()
            break

        if not final_text:
            final_text = "Done!"

        self.memory.add_message(trainer_hist_key, "user", user_message)
        self.memory.add_message(trainer_hist_key, "assistant", final_text)
        return TrainerResponse(text=final_text, attachments=[])

    def _decide_next_delay(self) -> int:
        """Pick the next wait time centered around target_interval_sec (default ~15s)."""
        target = self.get_target_interval()
        jitter = max(3, min(60, target // 10))
        min_d = max(8, target - jitter)
        max_d = max(min_d + 4, target + jitter)

        provider = self._get_trainer_provider()
        if provider and self._last_eval and target > 20:
            try:
                last_score = self._last_eval.get("score", 7)
                prompt = (
                    f"Target training cadence is ~{target} seconds (allowed range: {min_d}-{max_d}s).\n"
                    f"Daz's last score was {last_score}/10.\n"
                    f"Pick the exact integer number of seconds to wait before the next test. "
                    f"Reply with ONLY the integer."
                )
                resp = self._generate_with_pool(
                    role="training",
                    system_prompt="Return ONLY an integer number of seconds.",
                    messages=[{"role": "user", "content": prompt}],
                    tool_schemas=[],
                )
                m = re.search(r"\b(\d{1,5})\b", resp.text or "")
                if m:
                    chosen = int(m.group(1))
                    return max(min_d, min(max_d, chosen))
            except Exception as exc:
                logger.warning("AI delay decision fallback: %s", exc)

        return random.randint(min_d, max_d)

    async def worker_loop(self) -> None:
        logger.info("TrainerBot worker loop started.")
        while True:
            try:
                if not self.is_enabled() or not self.get_training_chat_id():
                    self._next_run_at = 0.0
                    await asyncio.sleep(3)
                    continue

                if self._wake_requested:
                    self._wake_requested = False
                    delay = 1
                else:
                    delay = await asyncio.to_thread(self._decide_next_delay)
                self._next_run_at = time.time() + delay
                logger.info("AI Trainer scheduled next episode in %ss", delay)

                while time.time() < self._next_run_at:
                    if not self.is_enabled() or self._wake_requested:
                        break
                    await asyncio.sleep(min(1.5, max(0.5, self._next_run_at - time.time())))

                if self._wake_requested:
                    continue

                if self.is_enabled() and self.get_training_chat_id():
                    ep_res = await asyncio.to_thread(self.run_episode_sync, None, None, None, True)
                    logger.info("Trainer episode finished: %s", ep_res.get("status"))
            except Exception as exc:
                logger.warning("TrainerBot loop error: %s", exc)
                await asyncio.sleep(5)
