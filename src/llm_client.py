from __future__ import annotations
import base64
import itertools
import json
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Type, TypeVar, Union
import httpx
from pydantic import BaseModel, ValidationError

from .config import FALLBACK_MODELS, GEMINI_API_KEYS, GEMINI_BASE_URL, GEMINI_MODEL, HTTP_PROXY

T = TypeVar("T", bound=BaseModel)


@dataclass
class VideoAttachment:
    path: Path
    fps: float = 2.0


def _extract_json_str(text: str) -> str:
    text = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\}|\[.*\])\s*```", text, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        return text[first_brace : last_brace + 1]
    return text


class GeminiClient:
    """
    Official Google Gemini Multimodal Client with:
    - Dual/Multi API Key round-robin pool (doubles Free-Tier RPM/TPM!)
    - Explicit HTTP Proxy support (e.g. Clash http://127.0.0.1:7897)
    - Native video/mp4 + audio + custom `videoMetadata.fps` + `MEDIA_RESOLUTION_HIGH`
    - Server-side `responseJsonSchema` constrained decoding + automatic model fallback on 429/503
    """

    def __init__(
        self,
        base_url: str = GEMINI_BASE_URL,
        api_keys: Optional[List[str]] = None,
        default_model: str = GEMINI_MODEL,
        fallback_models: Optional[List[str]] = None,
        proxy: Optional[str] = HTTP_PROXY,
        timeout: int = 240,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_keys = api_keys or GEMINI_API_KEYS
        if not self.api_keys:
            raise ValueError("No GEMINI_API_KEYS configured!")
        self.default_model = default_model
        self.fallback_models = fallback_models or FALLBACK_MODELS
        self._key_lock = threading.Lock()
        self._key_cycle = itertools.cycle(self.api_keys)
        self._http = httpx.Client(
            proxy=proxy,
            timeout=httpx.Timeout(connect=25.0, write=90.0, read=float(timeout), pool=30.0),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )

    def _next_key(self) -> str:
        with self._key_lock:
            return next(self._key_cycle)

    def _encode_media_part(self, item: Union[VideoAttachment, Path, str, bytes]) -> dict:
        if isinstance(item, VideoAttachment):
            raw = item.path.read_bytes()
            return {
                "inlineData": {
                    "mimeType": "video/mp4",
                    "data": base64.b64encode(raw).decode("ascii"),
                },
                "videoMetadata": {"fps": float(item.fps)},
            }
        if isinstance(item, (Path, str)):
            p = Path(item)
            raw = p.read_bytes()
            ext = p.suffix.lower()
            if ext == ".mp4":
                return {
                    "inlineData": {
                        "mimeType": "video/mp4",
                        "data": base64.b64encode(raw).decode("ascii"),
                    }
                }
            mime = "image/png" if ext == ".png" else "image/jpeg"
        else:
            raw = item
            mime = "image/jpeg"
        return {
            "inlineData": {
                "mimeType": mime,
                "data": base64.b64encode(raw).decode("ascii"),
            }
        }

    def generate_raw(
        self,
        prompt: str,
        media: Optional[List[Union[VideoAttachment, Path, str, bytes]]] = None,
        model: Optional[str] = None,
        json_schema: Optional[dict] = None,
        high_resolution: bool = True,
        max_attempts: int = 8,
    ) -> tuple[str, dict, str]:
        # Build ordered candidate models starting from requested model
        primary = model or self.default_model
        model_chain = [primary] + [m for m in self.fallback_models if m != primary]

        parts: List[dict] = []
        if media:
            for item in media:
                parts.append(self._encode_media_part(item))
        parts.append({"text": prompt})

        gen_cfg: dict = {}
        if json_schema is not None:
            gen_cfg["responseMimeType"] = "application/json"
            gen_cfg["responseJsonSchema"] = json_schema
        if high_resolution and media:
            gen_cfg["mediaResolution"] = "MEDIA_RESOLUTION_HIGH"

        payload_obj: dict = {"contents": [{"role": "user", "parts": parts}]}
        if gen_cfg:
            payload_obj["generationConfig"] = gen_cfg
        payload_bytes = json.dumps(payload_obj, ensure_ascii=False).encode("utf-8")

        last_err: Optional[Exception] = None
        for attempt in range(1, max_attempts + 1):
            # Schedule: [primary(k1), primary(k2), fallback1(k1), fallback1(k2), primary(k1), fallback2(k2), ...]
            schedule = [
                model_chain[0],
                model_chain[0],
                model_chain[min(1, len(model_chain) - 1)],
                model_chain[min(1, len(model_chain) - 1)],
                model_chain[0],
                model_chain[min(1, len(model_chain) - 1)],
                model_chain[-1],
                model_chain[-1],
            ]
            cur_model = schedule[min(attempt - 1, len(schedule) - 1)]

            cur_key = self._next_key()
            url = f"{self.base_url}/v1beta/models/{cur_model}:generateContent"
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": cur_key,
                "User-Agent": "ShortDramaNativeIR/2.1",
            }

            try:
                resp = self._http.post(url, content=payload_bytes, headers=headers)
                if resp.status_code == 200:
                    body = resp.json()
                    candidates = body.get("candidates") or []
                    if not candidates:
                        raise RuntimeError(f"Empty candidates: {str(body)[:300]}")
                    resp_parts = candidates[0].get("content", {}).get("parts", [])
                    answer_text = "".join(
                        p.get("text", "") for p in resp_parts if not p.get("thought")
                    ).strip()
                    usage = body.get("usageMetadata", {})
                    if not answer_text:
                        raise RuntimeError("Empty model text.")
                    return answer_text, usage, cur_model

                err_txt = resp.text[:350]
                last_err = RuntimeError(f"HTTP {resp.status_code} ({cur_model}): {err_txt}")
                if "not allowed by policy" in err_txt:
                    break
            except Exception as e:
                last_err = e
                if "CERTIFICATE_VERIFY_FAILED" in str(e) and attempt >= 1:
                    # Sandbox MITM interception when proxy is active; fail fast so caller knows
                    break

            if attempt < max_attempts:
                # Smart backoff: longer wait on 429 RPM limit, short wait on 503 spike when switching key/model
                is_429 = "HTTP 429" in str(last_err)
                sleep_s = min(8.0 + attempt * 3.0, 28.0) if is_429 else min(2.0 * attempt, 12.0)
                print(
                    f"    [Retry {attempt}/{max_attempts}] {last_err} -> 轮换密钥/模型等待 {sleep_s:.1f}s...",
                    flush=True,
                )
                time.sleep(sleep_s)

        raise RuntimeError(f"Official Gemini API failed after {max_attempts} attempts: {last_err}")

    def generate_structured(
        self,
        prompt: str,
        schema_cls: Type[T],
        media: Optional[List[Union[VideoAttachment, Path, str, bytes]]] = None,
        model: Optional[str] = None,
        high_resolution: bool = True,
        validation_retries: int = 2,
    ) -> tuple[T, dict, str]:
        schema_dict = schema_cls.model_json_schema()
        total_usage = {"promptTokenCount": 0, "candidatesTokenCount": 0, "totalTokenCount": 0}
        last_raw = ""
        last_val_err = ""
        used_model = model or self.default_model

        for v_try in range(validation_retries + 1):
            cur_prompt = prompt
            cur_media = media
            if v_try > 0:
                cur_media = None
                cur_prompt = (
                    f"修正以下 JSON 使其严格符合 Schema（错误：{last_val_err}）：\n{last_raw[:15000]}"
                )

            raw_text, usage, used_model = self.generate_raw(
                prompt=cur_prompt,
                media=cur_media,
                model=model,
                json_schema=schema_dict,
                high_resolution=high_resolution,
            )
            for k in total_usage:
                total_usage[k] += int(usage.get(k, 0) or 0)

            last_raw = raw_text
            json_str = _extract_json_str(raw_text)
            try:
                parsed = schema_cls.model_validate_json(json_str)
                return parsed, total_usage, used_model
            except (ValidationError, ValueError) as err:
                last_val_err = str(err)[:1200]

        raise RuntimeError(f"Structured output validation failed for {schema_cls.__name__}: {last_val_err}")
