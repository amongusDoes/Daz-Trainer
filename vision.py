"""Lazy-loaded SmolVLM-256M vision helper for custom emoji tagging (no API keys required)."""

import io
import json
import logging
import os
import re
import threading
from typing import Any

logger = logging.getLogger("DazTrainer.Vision")

SMOLVLM_MODEL_ID = os.getenv("SMOLVLM_MODEL", "HuggingFaceTB/SmolVLM-256M-Instruct").strip()

_LOAD_LOCK = threading.Lock()
_INFER_LOCK = threading.Lock()
_PROCESSOR: Any = None
_MODEL: Any = None
_DEVICE: str = "cpu"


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
        try:
            import torch
            from transformers import AutoModelForVision2Seq, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "SmolVLM dependencies are missing. Install torch, transformers, and Pillow."
            ) from exc

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        logger.info("Loading SmolVLM model %s on %s...", SMOLVLM_MODEL_ID, device)
        processor = AutoProcessor.from_pretrained(SMOLVLM_MODEL_ID)
        model = AutoModelForVision2Seq.from_pretrained(
            SMOLVLM_MODEL_ID,
            torch_dtype=dtype,
            _attn_implementation="eager",
        ).to(device)
        model.eval()
        _PROCESSOR, _MODEL, _DEVICE = processor, model, device
        logger.info("SmolVLM model %s ready on %s.", SMOLVLM_MODEL_ID, device)
        return _PROCESSOR, _MODEL, _DEVICE


def describe_emoji_with_smolvlm(
    image_bytes: bytes,
    fallback_emoji: str = "",
    pack_name: str = "",
    max_new_tokens: int = 40,
) -> str:
    """Run SmolVLM-256M inference on a single sticker/emoji thumbnail."""
    if not image_bytes:
        raise ValueError("Empty image bytes provided to SmolVLM.")
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required for SmolVLM image loading.") from exc

    processor, model, device = _load_smolvlm()

    with Image.open(io.BytesIO(image_bytes)) as raw_img:
        image = raw_img.convert("RGB")
        # Keep sticker inputs compact (max 512px) for lower CPU RAM usage & faster inference.
        image.thumbnail((512, 512))

    prompt_text = (
        "Look at this custom emoji sticker and reply ONLY with valid JSON: "
        '{"tag": "<one lowercase English word>", "meaning": "<3-5 word description>"}. '
        f"Pack: {pack_name or 'unknown'}. Base emoji: {fallback_emoji or 'unknown'}."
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

    first_word = cleaned_raw.strip().lower().split()[0] if cleaned_raw.strip() else ""
    tok = re.sub(r"[^a-z0-9_-]", "", first_word)
    if tok:
        return {
            "tag": tok[:24],
            "meaning": f"smolvlm: {cleaned_raw[:120]}",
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
    max_new_tokens: int = 160,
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
        image.thumbnail((768, 768))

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
    inputs = processor(text=chat_prompt, images=[image], return_tensors="pt").to(device)

    import torch
    with _INFER_LOCK:
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max(16, min(int(max_new_tokens or 160), 256)),
                do_sample=False,
            )

    prompt_len = inputs["input_ids"].shape[1]
    out_ids = generated_ids[:, prompt_len:]
    analysis = processor.batch_decode(out_ids, skip_special_tokens=True)[0].strip()
    return {
        "analysis": analysis,
        "model": SMOLVLM_MODEL_ID,
    }
