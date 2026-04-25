import json
import mimetypes
import os
import subprocess
import time
from base64 import b64encode
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from PIL import Image


def _normalize_base_url(url: str) -> str:
    return url.rstrip("/")


def _extract_text_from_chat_completion(payload: Dict[str, Any]) -> str:
    choices = payload.get("choices", [])
    if not choices:
        return ""
    message = choices[0].get("message", {})
    content = message.get("content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        chunks: List[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            text = item.get("text")
            if isinstance(text, str):
                chunks.append(text)
        return "\n".join(chunks).strip()
    return str(content).strip()


def _extract_text_from_anthropic_message(payload: Dict[str, Any]) -> str:
    content = payload.get("content", [])
    if not isinstance(content, list):
        return ""
    chunks: List[str] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        if item.get("type") != "text":
            continue
        text = item.get("text")
        if isinstance(text, str):
            chunks.append(text)
    return "\n".join(chunks).strip()


class OpenAICompatClient:
    """Tiny OpenAI-compatible REST client with optional curl transport."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_seconds: float = 120.0,
        max_retries: int = 3,
        retry_backoff_seconds: float = 1.0,
    ) -> None:
        resolved_key = api_key or os.environ.get("VBA_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not resolved_key:
            raise ValueError("Missing API key. Set VBA_API_KEY (or OPENAI_API_KEY) to use API backends.")

        resolved_base = (
            base_url
            or os.environ.get("VBA_API_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        )
        self.api_key = resolved_key
        self.base_url = _normalize_base_url(resolved_base)
        env_timeout = os.environ.get("VBA_API_TIMEOUT_SECONDS")
        if env_timeout:
            try:
                timeout_seconds = float(env_timeout)
            except ValueError:
                pass
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(1, int(max_retries))
        self.retry_backoff_seconds = max(0.1, float(retry_backoff_seconds))

        self.use_curl_transport = os.environ.get("VBA_API_USE_CURL", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }

    def _headers(self, extra_headers: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept-Encoding": "identity",
            "Connection": "close",
        }
        if extra_headers:
            headers.update(extra_headers)
        return headers

    @staticmethod
    def _uses_anthropic_compat_surface() -> bool:
        surface = os.environ.get("VBA_API_COMPAT_SURFACE", "").strip().lower()
        return surface in {"antigravity", "anthropic", "messages"}

    def _compat_root_url(self) -> str:
        if self.base_url.endswith("/v1"):
            return self.base_url[:-3]
        return self.base_url

    def _compat_openai_base_url(self) -> str:
        if self.base_url.endswith("/v1"):
            return self.base_url
        return f"{self.base_url}/v1"

    def _compat_chat_surface(self, model: str) -> str:
        override = os.environ.get("VBA_API_COMPAT_SURFACE", "").strip().lower()
        if override in {"openai", "chat", "chat_completions"}:
            return "openai"
        if override in {"antigravity", "anthropic", "messages"}:
            return "antigravity"

        model_name = model.strip().lower()
        if model_name.startswith("claude"):
            return "antigravity"
        return "openai"

    @staticmethod
    def _prepare_image_bytes(
        *,
        image_path: str,
        image_max_side: int,
        image_jpeg_quality: int,
    ) -> Tuple[bytes, str]:
        image_file = Path(image_path)
        mime_type = mimetypes.guess_type(str(image_file))[0] or "image/jpeg"
        image_bytes = image_file.read_bytes()
        try:
            image = Image.open(image_file).convert("RGB")
            if max(image.size) > image_max_side:
                image.thumbnail((image_max_side, image_max_side), Image.Resampling.LANCZOS)
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=image_jpeg_quality, optimize=True)
            image_bytes = buffer.getvalue()
            mime_type = "image/jpeg"
        except Exception:
            pass
        return image_bytes, mime_type

    def chat_completion(
        self,
        *,
        model: str,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
        image_path: Optional[str] = None,
        image_max_side: int = 1024,
        image_jpeg_quality: int = 85,
    ) -> str:
        surface = "openai"
        request_url = f"{self.base_url}/chat/completions"
        request_headers = self._headers()
        response_extractor = _extract_text_from_chat_completion

        if self._uses_anthropic_compat_surface():
            surface = self._compat_chat_surface(model)
            if surface == "openai":
                request_url = f"{self._compat_openai_base_url()}/chat/completions"
            else:
                request_url = f"{self._compat_root_url()}/antigravity/v1/messages"
                request_headers = self._headers(
                    {
                        "x-api-key": self.api_key,
                        "anthropic-version": "2023-06-01",
                    }
                )
                response_extractor = _extract_text_from_anthropic_message

        if surface == "antigravity":
            anthropic_content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
            if image_path:
                image_bytes, mime_type = self._prepare_image_bytes(
                    image_path=image_path,
                    image_max_side=image_max_side,
                    image_jpeg_quality=image_jpeg_quality,
                )
                anthropic_content.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": mime_type,
                            "data": b64encode(image_bytes).decode("ascii"),
                        },
                    }
                )
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": anthropic_content}],
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        else:
            content: Any = prompt
            if image_path:
                image_bytes, mime_type = self._prepare_image_bytes(
                    image_path=image_path,
                    image_max_side=image_max_side,
                    image_jpeg_quality=image_jpeg_quality,
                )
                image_b64 = b64encode(image_bytes).decode("ascii")
                data_url = f"data:{mime_type};base64,{image_b64}"
                content = [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ]

            payload = {
                "model": model,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": max_tokens,
                "temperature": temperature,
            }

        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                if self.use_curl_transport:
                    data = self._curl_json_post(
                        url=request_url,
                        payload=payload,
                        headers=request_headers,
                    )
                else:
                    response = requests.post(
                        request_url,
                        headers=request_headers,
                        json=payload,
                        timeout=self.timeout_seconds,
                    )
                    response.raise_for_status()
                    data = response.json()
                return response_extractor(data)
            except (requests.RequestException, ValueError, RuntimeError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(self.retry_backoff_seconds * attempt)
        assert last_error is not None
        raise last_error

    def transcribe_audio(self, *, audio_path: str, model: str) -> str:
        file_path = Path(audio_path)
        mime_type = mimetypes.guess_type(str(file_path))[0] or "audio/wav"
        headers = {"Authorization": f"Bearer {self.api_key}"}

        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                if self.use_curl_transport:
                    payload = self._curl_multipart_post(
                        url=f"{self.base_url}/audio/transcriptions",
                        model=model,
                        file_path=file_path,
                        mime_type=mime_type,
                    )
                else:
                    with file_path.open("rb") as handle:
                        files = {"file": (file_path.name, handle, mime_type)}
                        data = {"model": model}
                        response = requests.post(
                            f"{self.base_url}/audio/transcriptions",
                            headers=headers,
                            files=files,
                            data=data,
                            timeout=self.timeout_seconds,
                        )
                    response.raise_for_status()
                    payload = response.json()
                text = payload.get("text", "")
                if isinstance(text, str):
                    return text.strip()
                return json.dumps(payload, ensure_ascii=False)
            except (requests.RequestException, ValueError, RuntimeError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(self.retry_backoff_seconds * attempt)
        assert last_error is not None
        raise last_error

    def _curl_json_post(
        self,
        *,
        url: str,
        payload: Dict[str, Any],
        headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        cmd = [
            "curl",
            "-sS",
            "--ignore-content-length",
            "--retry",
            "2",
            "--retry-delay",
            "2",
            "--connect-timeout",
            "15",
            "--max-time",
            str(int(self.timeout_seconds)),
            "-X",
            "POST",
            url,
            "--data-binary",
            "@-",
            "-w",
            "\n%{http_code}",
        ]
        for key, value in (headers or self._headers()).items():
            cmd.extend(["-H", f"{key}: {value}"])
        result = subprocess.run(
            cmd,
            input=json.dumps(payload, ensure_ascii=False),
            text=True,
            capture_output=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(f"curl chat request failed: {result.stderr.strip()}")
        body, status = self._split_curl_output(result.stdout)
        if status < 200 or status >= 300:
            raise RuntimeError(f"chat request http={status}: {body[:500]}")
        return json.loads(body)

    def _curl_multipart_post(
        self,
        *,
        url: str,
        model: str,
        file_path: Path,
        mime_type: str,
    ) -> Dict[str, Any]:
        cmd = [
            "curl",
            "-sS",
            "--ignore-content-length",
            "--retry",
            "2",
            "--retry-delay",
            "2",
            "--connect-timeout",
            "15",
            "--max-time",
            str(int(self.timeout_seconds)),
            "-X",
            "POST",
            url,
            "-H",
            f"Authorization: Bearer {self.api_key}",
            "-F",
            f"model={model}",
            "-F",
            f"file=@{file_path};type={mime_type}",
            "-w",
            "\n%{http_code}",
        ]
        result = subprocess.run(
            cmd,
            text=True,
            capture_output=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(f"curl transcription request failed: {result.stderr.strip()}")
        body, status = self._split_curl_output(result.stdout)
        if status < 200 or status >= 300:
            raise RuntimeError(f"transcription request http={status}: {body[:500]}")
        return json.loads(body)

    @staticmethod
    def _split_curl_output(raw: str) -> Tuple[str, int]:
        text = raw.rstrip("\n")
        if "\n" not in text:
            raise RuntimeError("curl output missing status code trailer")
        body, status_text = text.rsplit("\n", 1)
        try:
            status = int(status_text.strip())
        except ValueError as exc:
            raise RuntimeError(f"invalid curl status trailer: {status_text!r}") from exc
        return body, status
