"""Isolated, ephemeral per-task sandbox for Daz (runs inside Daz-Trainer on Altare).

Every call to `run_ephemeral_task()` creates a brand-new temporary workspace, runs with
a scrubbed environment (no host tokens, DB URLs, or API keys), enforces timeout and
process-group cleanup, captures structured output + created file metadata, and ALWAYS
deletes the workspace before returning.
"""

from __future__ import annotations

import base64
import hmac
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

DEFAULT_TIMEOUT_S = 30
MAX_TIMEOUT_S = 120
MAX_OUTPUT_BYTES = 16 * 1024
MAX_RETURN_FILE_BYTES = 256 * 1024
MAX_INPUT_FILES = 32
MAX_INPUT_FILE_BYTES = 1 * 1024 * 1024


def _sandbox_enabled() -> bool:
    raw = os.getenv("SANDBOX_ENABLED", "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _expected_secret() -> str:
    return (
        os.getenv("SANDBOX_SECRET", "").strip()
        or os.getenv("DAZ_SECRET", "").strip()
    )


def verify_sandbox_auth(headers: Any) -> tuple[bool, int, str]:
    """Fail-closed auth check for POST /sandbox/run."""
    if not _sandbox_enabled():
        return False, 403, "Sandbox is disabled (SANDBOX_ENABLED=false)."
    secret = _expected_secret()
    if not secret:
        return (
            False,
            403,
            "Sandbox auth secret is not configured. Set SANDBOX_SECRET (or DAZ_SECRET) on Altare and Render.",
        )
    auth_hdr = str(headers.get("Authorization") or "").strip()
    token = ""
    if auth_hdr.lower().startswith("bearer "):
        token = auth_hdr[7:].strip()
    if not token:
        token = str(headers.get("X-Sandbox-Secret") or "").strip()
    if not token or not hmac.compare_digest(token, secret):
        return False, 401, "Unauthorized: invalid or missing sandbox secret."
    return True, 200, ""


def get_sandbox_health() -> dict[str, Any]:
    try:
        tmp_free_mb = round(shutil.disk_usage(tempfile.gettempdir()).free / (1024 * 1024), 1)
    except Exception:
        tmp_free_mb = -1
    runtimes = {
        name: bool(shutil.which(name))
        for name in ("python3", "bash", "sh", "node", "git", "curl")
    }
    return {
        "enabled": _sandbox_enabled(),
        "auth_configured": bool(_expected_secret()),
        "ephemeral": True,
        "python_version": sys.version.split()[0],
        "runtimes": runtimes,
        "tmp_free_mb": tmp_free_mb,
        "default_timeout_s": DEFAULT_TIMEOUT_S,
        "max_timeout_s": MAX_TIMEOUT_S,
    }


def _safe_rel_path(raw: str) -> str:
    p = (raw or "").strip().replace("\\", "/").lstrip("/")
    if not p or "\x00" in p:
        raise ValueError("Empty or invalid file path.")
    norm = os.path.normpath(p).replace("\\", "/")
    if norm in (".", "..") or norm.startswith("../") or "/../" in norm:
        raise ValueError(f"Path escapes sandbox: {raw}")
    return norm


def _scrubbed_env(workdir: str) -> dict[str, str]:
    """Minimal env with zero host secrets (tokens, DB URLs, API keys never leak)."""
    return {
        "PATH": os.environ.get("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"),
        "HOME": workdir,
        "TMPDIR": workdir,
        "TEMP": workdir,
        "TMP": workdir,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def _truncate_text(raw: bytes | str | None, limit: int = MAX_OUTPUT_BYTES) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        data = raw.encode("utf-8", errors="replace")
    else:
        data = raw
    if len(data) <= limit:
        return data.decode("utf-8", errors="replace")
    head = data[:limit].decode("utf-8", errors="replace")
    return f"{head}\n... [truncated {len(data) - limit} bytes]"


def _apply_posix_limits() -> None:
    try:
        import resource
        # Prevent core dumps and cap single-file writes to 64 MB
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024 * 1024, 64 * 1024 * 1024))
    except Exception:
        pass


def run_ephemeral_task(
    *,
    command: str = "",
    code: str = "",
    files: list[dict[str, Any]] | None = None,
    return_files: list[str] | None = None,
    timeout: int | float = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
    command = str(command or "").strip()
    code = str(code or "")
    if not command and not code.strip():
        return {"ok": False, "error": "Provide either `command` or `code` to execute."}

    try:
        timeout_s = max(1, min(MAX_TIMEOUT_S, int(timeout)))
    except Exception:
        timeout_s = DEFAULT_TIMEOUT_S

    run_id = uuid.uuid4().hex[:12]
    workdir = tempfile.mkdtemp(prefix=f"daz_sbx_{run_id}_")
    start = time.monotonic()
    timed_out = False
    exit_code = -1
    stdout_txt = ""
    stderr_txt = ""
    created_files: list[dict[str, Any]] = []
    returned_files: list[dict[str, Any]] = []

    try:
        # 1. Materialize optional input files safely inside workdir
        if isinstance(files, list):
            for entry in files[:MAX_INPUT_FILES]:
                if not isinstance(entry, dict):
                    continue
                rel = _safe_rel_path(str(entry.get("path") or ""))
                target = Path(workdir) / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                enc = str(entry.get("encoding") or "text").strip().lower()
                raw_content = entry.get("content", "")
                if enc == "base64":
                    payload = base64.b64decode(str(raw_content).encode("ascii"), validate=False)
                else:
                    payload = str(raw_content).encode("utf-8")
                if len(payload) > MAX_INPUT_FILE_BYTES:
                    return {
                        "ok": False,
                        "run_id": run_id,
                        "error": f"Input file '{rel}' exceeds {MAX_INPUT_FILE_BYTES} bytes.",
                    }
                target.write_bytes(payload)

        # 2. Decide command vs python code
        if code.strip() and not command:
            script_path = Path(workdir) / "_daz_task.py"
            script_path.write_text(code, encoding="utf-8")
            cmd_args: list[str] = [sys.executable, str(script_path)]
        else:
            shell_bin = shutil.which("bash") or shutil.which("sh") or "/bin/sh"
            flag = "-lc" if shell_bin.endswith("bash") else "-c"
            cmd_args = [shell_bin, flag, command]

        # 3. Execute inside isolated temp dir with scrubbed env + process group
        proc = subprocess.Popen(
            cmd_args,
            cwd=workdir,
            env=_scrubbed_env(workdir),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            preexec_fn=_apply_posix_limits if os.name == "posix" else None,
        )
        try:
            out_b, err_b = proc.communicate(timeout=timeout_s)
            exit_code = int(proc.returncode or 0)
            stdout_txt = _truncate_text(out_b)
            stderr_txt = _truncate_text(err_b)
        except subprocess.TimeoutExpired:
            timed_out = True
            exit_code = -9
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                out_b, err_b = proc.communicate(timeout=3)
            except Exception:
                out_b, err_b = b"", b""
            stdout_txt = _truncate_text(out_b)
            stderr_txt = (_truncate_text(err_b) + f"\nTimed out after {timeout_s}s.").strip()

        # 4. Inventory files left in workspace before wiping it
        root = Path(workdir)
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            rel = str(p.relative_to(root)).replace("\\", "/")
            if rel == "_daz_task.py":
                continue
            try:
                created_files.append({"path": rel, "size_bytes": p.stat().st_size})
            except Exception:
                pass
            if len(created_files) >= 50:
                break

        # 5. Optionally return specific small output files before wiping
        if isinstance(return_files, list) and return_files:
            total_ret = 0
            for rf in return_files[:10]:
                try:
                    rel = _safe_rel_path(str(rf))
                    fp = root / rel
                    if not fp.is_file():
                        continue
                    data = fp.read_bytes()
                    if total_ret + len(data) > MAX_RETURN_FILE_BYTES:
                        continue
                    total_ret += len(data)
                    try:
                        returned_files.append({
                            "path": rel,
                            "encoding": "text",
                            "content": data.decode("utf-8"),
                        })
                    except UnicodeDecodeError:
                        returned_files.append({
                            "path": rel,
                            "encoding": "base64",
                            "content": base64.b64encode(data).decode("ascii"),
                        })
                except Exception:
                    continue

        duration_ms = int((time.monotonic() - start) * 1000)
        return {
            "ok": (not timed_out) and exit_code == 0,
            "run_id": run_id,
            "ephemeral": True,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "duration_ms": duration_ms,
            "stdout": stdout_txt,
            "stderr": stderr_txt,
            "created_files": created_files,
            "returned_files": returned_files,
        }
    except Exception as exc:
        duration_ms = int((time.monotonic() - start) * 1000)
        return {
            "ok": False,
            "run_id": run_id,
            "ephemeral": True,
            "exit_code": -1,
            "timed_out": False,
            "duration_ms": duration_ms,
            "stdout": stdout_txt,
            "stderr": "",
            "created_files": [],
            "returned_files": [],
            "error": str(exc),
        }
    finally:
        # Always wipe the temporary sandbox directory after the task completes
        shutil.rmtree(workdir, ignore_errors=True)
