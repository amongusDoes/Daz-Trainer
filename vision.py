"""Lazy-loaded SmolVLM-256M vision helper for custom emoji tagging & image analysis (no API keys required).

Automatically stores temp files, pip packages, and Hugging Face weights under ./.smolvlm_cache
so hosts with a tiny /tmp (e.g. 100 MB on altare.gg) never hit [Errno 28] No space left on device.
"""

import io
import json
import logging
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger("DazTrainer.Vision")

SMOLVLM_MODEL_ID = os.getenv("SMOLVLM_MODEL", "HuggingFaceTB/SmolVLM-256M-Instruct").strip()

_BASE_DIR = Path(__file__).resolve().parent
_CACHE_ROOT = Path(os.getenv("SMOLVLM_CACHE_DIR", str(_BASE_DIR / ".smolvlm_cache"))).resolve()
_TMP_DIR = _CACHE_ROOT / "tmp"
_LIBS_DIR = _CACHE_ROOT / "libs"
_HF_DIR = _CACHE_ROOT / "hf"

_LOAD_LOCK = threading.Lock()
_INFER_LOCK = threading.Lock()
_PROCESSOR: Any = None
_MODEL: Any = None
_DEVICE: str = "cpu"


def _prepare_cache_env() -> None:
    """Point temp, Hugging Face, and PyTorch caches at the spacious app disk instead of /tmp."""
    for d in (_CACHE_ROOT, _TMP_DIR, _LIBS_DIR, _HF_DIR):
        d.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(_TMP_DIR)
    os.environ["TEMP"] = str(_TMP_DIR)
    os.environ["TMP"] = str(_TMP_DIR)
    os.environ["HF_HOME"] = str(_HF_DIR)
    os.environ["TRANSFORMERS_CACHE"] = str(_HF_DIR / "hub")
    os.environ["TORCH_HOME"] = str(_CACHE_ROOT / "torch")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    if str(_LIBS_DIR) not in sys.path:
        sys.path.insert(0, str(_LIBS_DIR))


def _ensure_vision_deps() -> tuple[Any, Any, Any]:
    """Import torch & transformers, installing CPU-only wheels into ./.smolvlm_cache/libs if absent."""
    _prepare_cache_env()
    def _import_model_cls():
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForImageTextToText as _M
        except ImportError:
            from transformers import AutoModelForVision2Seq as _M
        return _M, AutoProcessor

    try:
        import torch
        _M, AutoProcessor = _import_model_cls()
        return torch, _M, AutoProcessor
    except ImportError:
        logger.info("Installing CPU-only torch + transformers into %s (avoiding small /tmp)...", _LIBS_DIR)
        env = os.environ.copy()
        env["TMPDIR"] = str(_TMP_DIR)
        env["TEMP"] = str(_TMP_DIR)
        env["TMP"] = str(_TMP_DIR)
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--target",
            str(_LIBS_DIR),
            "--extra-index-url",
            "https://download.pytorch.org/whl/cpu",
            "torch>=2.2.0",
            "transformers>=4.49.0",
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "")[-800:]
            raise RuntimeError(f"Auto-install of SmolVLM deps failed: {tail}")
        import importlib
        importlib.invalidate_caches()
        if str(_LIBS_DIR) not in sys.path:
            sys.path.insert(0, str(_LIBS_DIR))
        import torch
        _M, AutoProcessor = _import_model_cls()
        return torch, _M, AutoProcessor


def is_model_loaded() -> bool:
    return _MODEL is not None and _PROCESSOR is not None


def _load_smolvlm() -> tuple[Any, Any, str]:
    """Lazy-load SmolVLM-256M on first request so bot startup stays instant."""
    global _PROCESSOR, _MODEL, _DEVICE
    if _MODEL is not None and _PROCESSOR is not None:
        return _PROCESSOR, _MODEL, _DEVICE

    with _LOAD_LOCK:
        if _MODEL is not None and _PROCESSOR is not None:
            return _PROCESSOR, _MODEL, _DEVICE
        torch, AutoModelForVision2Seq, AutoProcessor = _ensure_vision_deps()
        try:
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
        except Exception:
            pass

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        logger.info("Loading SmolVLM model %s on %s (cache=%s)...", SMOLVLM_MODEL_ID, device, _HF_DIR)
        processor = AutoProcessor.from_pretrained(SMOLVLM_MODEL_ID, cache_dir=str(_HF_DIR))
        model = AutoModelForVision2Seq.from_pretrained(
            SMOLVLM_MODEL_ID,
            torch_dtype=dtype,
            _attn_implementation="eager",
            cache_dir=str(_HF_DIR),
        ).to(device)
        model.eval()
        _PROCESSOR, _MODEL, _DEVICE = processor, model, device
        logger.info("SmolVLM model %s ready on %s.", SMOLVLM_MODEL_ID, device)
        return _PROCESSOR, _MODEL, _DEVICE


def _prepare_emoji_image(image_bytes: bytes, target_size: int = 384):
    """Composite transparent emoji icons onto a contrasting solid background, pad, and upscale."""
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as raw_img:
        rgba = raw_img.convert("RGBA")
        # Measure brightness of opaque pixels so light icons sit on dark bg and dark icons on white bg.
        sample = rgba.copy()
        sample.thumbnail((64, 64))
        lum_vals = [
            (r + g + b) / 3.0
            for r, g, b, a in sample.getdata()
            if a > 32
        ]
        avg_lum = (sum(lum_vals) / len(lum_vals)) if lum_vals else 128.0
        bg_color = (24, 24, 28, 255) if avg_lum >= 128 else (255, 255, 255, 255)

        composited = Image.new("RGBA", rgba.size, bg_color)
        composited.alpha_composite(rgba)
        rgb = composited.convert("RGB")

        # Upscale tiny icons with clean margin so SmolVLM sees crisp edges.
        inner = int(target_size * 0.8)
        if max(rgb.size) > 0:
            scale = inner / max(rgb.size)
            new_w = max(1, int(round(rgb.width * scale)))
            new_h = max(1, int(round(rgb.height * scale)))
            rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)

        padded = Image.new("RGB", (target_size, target_size), bg_color[:3])
        padded.paste(rgb, ((target_size - rgb.width) // 2, (target_size - rgb.height) // 2))
        return padded


def describe_emoji_with_smolvlm(
    image_bytes: bytes,
    fallback_emoji: str = "",
    pack_name: str = "",
    max_new_tokens: int = 24,
) -> str:
    """Run SmolVLM-256M inference on a single sticker/emoji thumbnail."""
    if not image_bytes:
        raise ValueError("Empty image bytes provided to SmolVLM.")
    try:
        from PIL import Image  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Pillow is required for SmolVLM image loading.") from exc

    processor, model, device = _load_smolvlm()
    image = _prepare_emoji_image(image_bytes, target_size=384)

    prompt_text = (
        "Name the single object, icon, or symbol shown in this image using 1 to 3 words only. "
        "No sentences, no punctuation, no emojis."
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    try:
        processor.image_processor.do_image_splitting = False
        processor.image_processor.size = {"longest_edge": 512}
    except Exception:
        pass
    inputs = processor(text=prompt, images=[image], return_tensors="pt").to(device)

    import torch
    with _INFER_LOCK:
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max(8, min(int(max_new_tokens or 40), 96)),
                do_sample=False,
            )

    prompt_len = inputs["input_ids"].shape[1]
    out_ids = generated_ids[:, prompt_len:]
    return processor.batch_decode(out_ids, skip_special_tokens=True)[0].strip()


def tag_emoji_with_smolvlm(
    image_bytes: bytes,
    fallback_emoji: str = "",
    pack_name: str = "",
    max_new_tokens: int = 40,
) -> dict[str, str]:
    """Run SmolVLM-256M and normalize its output to a clean one-word tag + short meaning."""
    raw = describe_emoji_with_smolvlm(
        image_bytes,
        fallback_emoji=fallback_emoji,
        pack_name=pack_name,
        max_new_tokens=max_new_tokens,
    )
    cleaned_raw = (raw or "").strip()
    m_obj = re.search(r"\{.*?\}", cleaned_raw, flags=re.DOTALL)
    if m_obj:
        try:
            data = json.loads(m_obj.group(0))
            raw_tag = str(data.get("tag") or "")
            raw_meaning = str(data.get("meaning") or "").strip()
            tok = (
                re.sub(r"[^a-z0-9_-]", "", raw_tag.strip().lower().split()[0])
                if raw_tag.strip()
                else ""
            )
            if tok:
                return {
                    "tag": tok[:24],
                    "meaning": (raw_meaning or f"smolvlm: {tok}")[:200],
                    "model": SMOLVLM_MODEL_ID,
                }
        except ValueError:
            pass

    _STOP = {
        "the", "a", "an", "this", "that", "it", "its", "is", "are", "was", "am", "im",
        "in", "on", "of", "to", "for", "with", "and", "or", "at", "by", "from", "but",
        "image", "picture", "photo", "photograph", "icon", "sticker", "emoji", "symbol",
        "graphic", "logo", "illustration", "drawing", "shows", "show", "depicts",
        "depict", "contains", "contain", "there", "here", "looks", "like", "shown",
        "simple", "single", "small", "big", "black", "white", "color", "colored",
        "sorry", "not", "sure", "cannot", "cant", "human", "ai", "model", "text",
    }
    words = [
        re.sub(r"[^a-z0-9_-]", "", w.lower())
        for w in re.split(r"[\s,.;:!?/\\]+", cleaned_raw)
    ]
    meaningful = [w for w in words if len(w) >= 2 and w not in _STOP]
    tok = meaningful[0] if meaningful else next((w for w in words if len(w) >= 2), "")
    if tok:
        short_desc = " ".join(meaningful[:3]) if meaningful else tok
        return {
            "tag": tok[:24],
            "meaning": short_desc[:120],
            "model": SMOLVLM_MODEL_ID,
        }
    return {
        "tag": "custom",
        "meaning": f"emoji: {fallback_emoji}" if fallback_emoji else "custom",
        "model": SMOLVLM_MODEL_ID,
    }


def analyze_image_with_smolvlm(
    image_bytes: bytes,
    prompt: str = "Describe this image clearly and concisely.",
    max_new_tokens: int = 80,
) -> dict[str, str]:
    """Run general SmolVLM-256M image analysis on any photo/screenshot."""
    if not image_bytes:
        raise ValueError("Empty image bytes provided to SmolVLM.")
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required for SmolVLM image loading.") from exc

    processor, model, device = _load_smolvlm()

    with Image.open(io.BytesIO(image_bytes)) as raw_img:
        image = raw_img.convert("RGB")
        image.thumbnail((384, 384))

    user_prompt = (prompt or "Describe this image clearly and concisely.").strip()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_prompt},
            ],
        }
    ]
    chat_prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    try:
        processor.image_processor.do_image_splitting = False
        processor.image_processor.size = {"longest_edge": 512}
    except Exception:
        pass
    inputs = processor(text=chat_prompt, images=[image], return_tensors="pt").to(device)

    import torch
    with _INFER_LOCK:
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max(16, min(int(max_new_tokens or 80), 128)),
                do_sample=False,
            )

    prompt_len = inputs["input_ids"].shape[1]
    out_ids = generated_ids[:, prompt_len:]
    analysis = processor.batch_decode(out_ids, skip_special_tokens=True)[0].strip()
    return {
        "analysis": analysis,
        "model": SMOLVLM_MODEL_ID,
    }
