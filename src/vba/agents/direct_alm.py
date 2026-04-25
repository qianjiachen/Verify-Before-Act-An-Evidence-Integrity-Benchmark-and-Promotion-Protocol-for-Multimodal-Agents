import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

import librosa
import numpy as np
import torch
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2AudioForConditionalGeneration

from vba.agents.local_asr import LocalASRTranscriber
from vba.agents.openai_compat import OpenAICompatClient


class DirectALMJudge:
    """Direct audio judge wrapper with local Qwen2-Audio and API-backed text models."""

    def __init__(
        self,
        model_path: str,
        load_in_4bit: bool = True,
        device_map: str = "auto",
        max_new_tokens: int = 128,
    ) -> None:
        self.model_path = model_path
        self.max_new_tokens = max_new_tokens
        self.backend = "local"
        self.api_client: Optional[OpenAICompatClient] = None
        self.api_model: Optional[str] = None
        self.local_asr: Optional[LocalASRTranscriber] = None
        self.api_transcribe_model = os.environ.get("VBA_API_TRANSCRIBE_MODEL", "whisper-1")
        self.allow_no_transcript = (
            os.environ.get("VBA_API_ALLOW_NO_TRANSCRIPT", "").strip().lower()
            in {"1", "true", "yes"}
        )

        force_api = os.environ.get("VBA_FORCE_API", "").strip().lower() in {"1", "true", "yes"}
        if model_path.startswith("api:") or force_api:
            self.backend = "api"
            if model_path.startswith("api:"):
                self.api_model = model_path.split("api:", 1)[1]
            else:
                self.api_model = os.environ.get("VBA_API_ALM_MODEL", "")
            if not self.api_model:
                self.api_model = os.environ.get("VBA_API_ALM_MODEL", "")
            if not self.api_model:
                raise ValueError(
                    "ALM API backend selected but model id is empty. "
                    "Use model_path='api:<model_id>' or set VBA_API_ALM_MODEL."
                )
            timeout = float(os.environ.get("VBA_API_TIMEOUT_SECONDS", "120"))
            self.api_client = OpenAICompatClient(timeout_seconds=timeout)
            self.local_asr = LocalASRTranscriber.from_env()
            self.model = None
            self.processor = None
            return

        quantization_config = None
        if load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
            model_path,
            device_map=device_map,
            torch_dtype=torch.bfloat16,
            quantization_config=quantization_config,
        )
        self.processor = AutoProcessor.from_pretrained(model_path)

    def _transcribe_for_api(self, audio_path: str) -> Tuple[str, str]:
        assert self.api_client is not None

        local_error: Optional[Exception] = None
        if self.local_asr is not None:
            try:
                transcript = self.local_asr.transcribe(audio_path)
                return transcript, self.local_asr.prompt_label
            except Exception as exc:
                local_error = exc

        transcribe_model = (self.api_transcribe_model or "").strip().lower()
        if transcribe_model not in {"none", "skip", "disabled"}:
            try:
                transcript = self.api_client.transcribe_audio(
                    audio_path=audio_path,
                    model=self.api_transcribe_model,
                )
                return transcript, "API transcription"
            except Exception as exc:
                if local_error is None:
                    local_error = exc
                else:
                    local_error = RuntimeError(
                        f"local ASR failed ({local_error}); API transcription failed ({exc})"
                    )

        if local_error is not None and not self.allow_no_transcript:
            raise RuntimeError(f"audio transcription failed: {local_error}") from local_error
        if local_error is not None:
            return f"[TRANSCRIPT_UNAVAILABLE: {local_error}]", "transcription unavailable"
        return "", "transcription skipped"

    def _load_audio(self, audio_path: str) -> np.ndarray:
        sampling_rate = self.processor.feature_extractor.sampling_rate
        try:
            audio, _ = librosa.load(
                Path(audio_path),
                sr=sampling_rate,
            )
            return audio
        except Exception:
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                candidate = Path(sys.executable).with_name("ffmpeg")
                if candidate.exists():
                    ffmpeg = str(candidate)
            if not ffmpeg:
                raise
            command = [
                ffmpeg,
                "-nostdin",
                "-i",
                str(audio_path),
                "-f",
                "s16le",
                "-acodec",
                "pcm_s16le",
                "-ac",
                "1",
                "-ar",
                str(sampling_rate),
                "-",
            ]
            completed = subprocess.run(
                command,
                check=True,
                capture_output=True,
            )
            audio = np.frombuffer(completed.stdout, dtype=np.int16).astype(np.float32)
            if audio.size == 0:
                raise RuntimeError(f"ffmpeg produced no audio samples for {audio_path}")
            return audio / 32768.0

    def generate_judgment(self, prompt: str, audio_path: str) -> str:
        if self.backend == "api":
            assert self.api_client is not None
            assert self.api_model is not None
            transcript, transcript_source = self._transcribe_for_api(audio_path)
            merged_prompt = f"{prompt}\n\nAudio transcript ({transcript_source}):\n{transcript}\n"
            return self.api_client.chat_completion(
                model=self.api_model,
                prompt=merged_prompt,
                max_tokens=self.max_new_tokens,
                temperature=0.0,
                image_path=None,
            )

        assert self.processor is not None
        audio = self._load_audio(audio_path)
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio_url": audio_path},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=False,
        )
        inputs = self.processor(
            text=text,
            audios=[audio],
            sampling_rate=self.processor.feature_extractor.sampling_rate,
            return_tensors="pt",
            padding=True,
        )
        inputs = {key: value.to("cuda:0") for key, value in inputs.items()}
        prompt_length = inputs["input_ids"].size(1)
        generated_ids = self.model.generate(**inputs, max_length=prompt_length + self.max_new_tokens)
        generated_ids = generated_ids[:, prompt_length:]
        return self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()
