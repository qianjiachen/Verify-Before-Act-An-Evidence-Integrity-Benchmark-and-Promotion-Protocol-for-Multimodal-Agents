import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


def _is_disabled(value: str) -> bool:
    return value.strip().lower() in {"", "none", "skip", "disabled"}


class LocalASRTranscriber:
    """Lazy local ASR wrapper for API-backed ALM decisioning."""

    def __init__(
        self,
        model_name_or_path: str,
        *,
        language: Optional[str] = None,
        device: str = "auto",
        chunk_length_seconds: float = 30.0,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.language = language.strip() if language else None
        self.device = (device or "auto").strip()
        self.chunk_length_seconds = max(1.0, float(chunk_length_seconds))
        self._pipeline = None

    @classmethod
    def from_env(cls) -> Optional["LocalASRTranscriber"]:
        model_name_or_path = os.environ.get("VBA_LOCAL_ASR_MODEL", "").strip()
        if _is_disabled(model_name_or_path):
            return None

        chunk_length = os.environ.get("VBA_LOCAL_ASR_CHUNK_LENGTH_SECONDS", "30")
        try:
            chunk_length_seconds = float(chunk_length)
        except ValueError:
            chunk_length_seconds = 30.0

        return cls(
            model_name_or_path,
            language=os.environ.get("VBA_LOCAL_ASR_LANGUAGE"),
            device=os.environ.get("VBA_LOCAL_ASR_DEVICE", "auto"),
            chunk_length_seconds=chunk_length_seconds,
        )

    @property
    def prompt_label(self) -> str:
        return f"local ASR ({self.model_name_or_path})"

    def transcribe(self, audio_path: str) -> str:
        asr_pipeline = self._ensure_pipeline()
        call_kwargs = {"return_timestamps": False}
        generate_kwargs = self._build_generate_kwargs(asr_pipeline)
        audio_input = self._load_audio_input(Path(audio_path), asr_pipeline.feature_extractor.sampling_rate)
        if generate_kwargs is not None:
            result = asr_pipeline(
                audio_input,
                generate_kwargs=generate_kwargs,
                **call_kwargs,
            )
        else:
            result = asr_pipeline(audio_input, **call_kwargs)

        if isinstance(result, dict):
            text = result.get("text", "")
            if isinstance(text, str):
                return text.strip()
        return str(result).strip()

    def _ensure_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline

        import torch
        from transformers import pipeline

        pipeline_device, dtype = self._resolve_device_and_dtype()
        self._pipeline = pipeline(
            "automatic-speech-recognition",
            model=self.model_name_or_path,
            device=pipeline_device,
            torch_dtype=dtype,
            chunk_length_s=self.chunk_length_seconds,
        )
        return self._pipeline

    def _load_audio_input(self, audio_path: Path, target_sampling_rate: int):
        import librosa
        import soundfile as sf

        audio, sampling_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
        if isinstance(audio, np.ndarray) and audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sampling_rate != target_sampling_rate:
            audio = librosa.resample(audio, orig_sr=sampling_rate, target_sr=target_sampling_rate)
            sampling_rate = target_sampling_rate
        if not isinstance(audio, np.ndarray):
            audio = np.asarray(audio, dtype="float32")
        return {"raw": audio.astype("float32"), "sampling_rate": int(sampling_rate)}

    def _build_generate_kwargs(self, asr_pipeline):
        is_multilingual = bool(getattr(asr_pipeline.model.config, "is_multilingual", False))
        if not is_multilingual:
            return None

        generate_kwargs = {"task": "transcribe"}
        if self.language:
            generate_kwargs["language"] = self.language
        return generate_kwargs

    def _resolve_device_and_dtype(self) -> Tuple[int, "object"]:
        import torch

        requested = self.device.strip().lower()
        if requested in {"", "auto"}:
            if torch.cuda.is_available():
                return 0, torch.float16
            return -1, torch.float32
        if requested == "cpu":
            return -1, torch.float32
        if requested in {"cuda", "gpu"}:
            if not torch.cuda.is_available():
                raise RuntimeError("VBA_LOCAL_ASR_DEVICE requested CUDA but CUDA is unavailable.")
            return 0, torch.float16
        if requested.startswith("cuda:"):
            if not torch.cuda.is_available():
                raise RuntimeError("VBA_LOCAL_ASR_DEVICE requested CUDA but CUDA is unavailable.")
            index = int(requested.split(":", 1)[1])
            if index < 0 or index >= torch.cuda.device_count():
                raise ValueError(
                    f"VBA_LOCAL_ASR_DEVICE={self.device!r} is out of range for "
                    f"{torch.cuda.device_count()} visible CUDA devices."
                )
            return index, torch.float16
        if requested.isdigit():
            if not torch.cuda.is_available():
                raise RuntimeError("VBA_LOCAL_ASR_DEVICE requested CUDA but CUDA is unavailable.")
            index = int(requested)
            if index < 0 or index >= torch.cuda.device_count():
                raise ValueError(
                    f"VBA_LOCAL_ASR_DEVICE={self.device!r} is out of range for "
                    f"{torch.cuda.device_count()} visible CUDA devices."
                )
            return index, torch.float16
        raise ValueError(
            "Unsupported VBA_LOCAL_ASR_DEVICE value. Use auto, cpu, cuda, cuda:N, or N."
        )
