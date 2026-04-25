import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms.functional import InterpolationMode
from transformers import (
    AutoModel,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
    Qwen2VLForConditionalGeneration,
)

from vba.agents.openai_compat import OpenAICompatClient


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DirectVLMJudge:
    """Direct visual judge wrapper with local Qwen2-VL, InternVL2, and API support."""

    def __init__(
        self,
        model_path: str,
        load_in_4bit: bool = True,
        device_map: str = "auto",
        max_new_tokens: int = 128,
        max_image_side: int = 1024,
    ) -> None:
        self.model_path = model_path
        self.max_new_tokens = max_new_tokens
        self.max_image_side = max_image_side
        self.backend = "local"
        self.api_client: Optional[OpenAICompatClient] = None
        self.api_model: Optional[str] = None

        force_api = os.environ.get("VBA_FORCE_API", "").strip().lower() in {"1", "true", "yes"}
        if model_path.startswith("api:") or force_api:
            self.backend = "api"
            if model_path.startswith("api:"):
                self.api_model = model_path.split("api:", 1)[1]
            else:
                self.api_model = os.environ.get("VBA_API_VLM_MODEL", "")
            if not self.api_model:
                self.api_model = os.environ.get("VBA_API_VLM_MODEL", "")
            if not self.api_model:
                raise ValueError(
                    "VLM API backend selected but model id is empty. "
                    "Use model_path='api:<model_id>' or set VBA_API_VLM_MODEL."
                )
            timeout = float(os.environ.get("VBA_API_TIMEOUT_SECONDS", "120"))
            self.api_client = OpenAICompatClient(timeout_seconds=timeout)
            self.model_type = "api_chat_completion"
            self.model = None
            self.processor = None
            self.tokenizer = None
            self._internvl_transform = None
            self._internvl_max_tiles = 1
            return

        self.model_type = self._detect_model_type(Path(model_path))
        self.device_map = device_map

        if self.model_type == "qwen2_vl":
            quantization_config = None
            if load_in_4bit:
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )

            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map=device_map,
                trust_remote_code=True,
                quantization_config=quantization_config,
            )
            self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
            self.tokenizer = None
            self._internvl_transform = None
            self._internvl_max_tiles = 1
            return

        if self.model_type == "internvl_chat":
            model_kwargs: Dict[str, Any] = {
                "torch_dtype": torch.bfloat16,
                "device_map": device_map,
                "trust_remote_code": True,
                "low_cpu_mem_usage": True,
            }
            if load_in_4bit:
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )

            self.model = AutoModel.from_pretrained(model_path, **model_kwargs).eval()
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                use_fast=False,
            )
            self.processor = None
            self._internvl_transform = self._build_internvl_transform(input_size=448)
            self._internvl_max_tiles = max(1, min(12, int(math.ceil(self.max_image_side / 448))))
            return

        raise ValueError(
            f"Unsupported VLM model_type='{self.model_type}' for model_path='{model_path}'. "
            "Supported local model types are qwen2_vl and internvl_chat. "
            "Use api:<model_id> for OpenAI-compatible API backends."
        )

    def generate_judgment(
        self,
        prompt: str,
        image_path: Optional[str] = None,
    ) -> str:
        if self.backend == "api":
            assert self.api_client is not None
            assert self.api_model is not None
            return self.api_client.chat_completion(
                model=self.api_model,
                prompt=prompt,
                max_tokens=self.max_new_tokens,
                temperature=0.0,
                image_path=image_path,
                image_max_side=self.max_image_side,
            )
        if self.model_type == "qwen2_vl":
            return self._generate_qwen2_vl(prompt=prompt, image_path=image_path)
        if self.model_type == "internvl_chat":
            return self._generate_internvl(prompt=prompt, image_path=image_path)
        raise RuntimeError(f"Unhandled model_type: {self.model_type}")

    def _generate_qwen2_vl(self, prompt: str, image_path: Optional[str]) -> str:
        content: List[Dict[str, Any]] = []
        if image_path:
            content.append({"type": "image", "image": image_path})
        content.append({"type": "text", "text": prompt})

        assert self.processor is not None
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        image_inputs = None
        if image_path:
            image = Image.open(Path(image_path)).convert("RGB")
            if max(image.size) > self.max_image_side:
                image.thumbnail((self.max_image_side, self.max_image_side), Image.Resampling.LANCZOS)
            image_inputs = [image]

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            padding=True,
            return_tensors="pt",
        )

        inputs = {key: value.to("cuda:0") for key, value in inputs.items()}
        generated_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        decoded = self.processor.batch_decode(
            generated_ids[:, inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return decoded[0].strip()

    def _generate_internvl(self, prompt: str, image_path: Optional[str]) -> str:
        assert self.tokenizer is not None
        pixel_values = None
        if image_path:
            pixel_values = self._internvl_load_image(
                image_file=image_path,
                max_num=self._internvl_max_tiles,
            )
            model_device = self._model_device()
            pixel_values = pixel_values.to(dtype=torch.bfloat16, device=model_device)

        generation_config = {"max_new_tokens": self.max_new_tokens, "do_sample": False}
        response = self.model.chat(  # type: ignore[attr-defined]
            self.tokenizer,
            pixel_values,
            prompt,
            generation_config,
            history=None,
            return_history=False,
        )
        return str(response).strip()

    @staticmethod
    def _detect_model_type(model_dir: Path) -> str:
        config_path = model_dir / "config.json"
        if not config_path.exists():
            return ""
        with config_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        return str(config.get("model_type", ""))

    @staticmethod
    def _build_internvl_transform(input_size: int) -> T.Compose:
        return T.Compose(
            [
                T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
                T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    @staticmethod
    def _closest_aspect_ratio(
        aspect_ratio: float,
        target_ratios: List[Tuple[int, int]],
        width: int,
        height: int,
        image_size: int,
    ) -> Tuple[int, int]:
        best_ratio_diff = float("inf")
        best_ratio = (1, 1)
        area = width * height
        for ratio in target_ratios:
            target_aspect_ratio = ratio[0] / ratio[1]
            ratio_diff = abs(aspect_ratio - target_aspect_ratio)
            if ratio_diff < best_ratio_diff:
                best_ratio_diff = ratio_diff
                best_ratio = ratio
            elif ratio_diff == best_ratio_diff:
                if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                    best_ratio = ratio
        return best_ratio

    def _internvl_dynamic_preprocess(
        self,
        image: Image.Image,
        image_size: int = 448,
        min_num: int = 1,
        max_num: int = 12,
        use_thumbnail: bool = True,
    ) -> List[Image.Image]:
        orig_width, orig_height = image.size
        aspect_ratio = orig_width / orig_height
        target_ratios = sorted(
            {
                (i, j)
                for n in range(min_num, max_num + 1)
                for i in range(1, n + 1)
                for j in range(1, n + 1)
                if min_num <= i * j <= max_num
            },
            key=lambda item: item[0] * item[1],
        )
        target_aspect_ratio = self._closest_aspect_ratio(
            aspect_ratio=aspect_ratio,
            target_ratios=target_ratios,
            width=orig_width,
            height=orig_height,
            image_size=image_size,
        )
        target_width = image_size * target_aspect_ratio[0]
        target_height = image_size * target_aspect_ratio[1]
        blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
        resized_img = image.resize((target_width, target_height), resample=Image.Resampling.BICUBIC)

        processed_images: List[Image.Image] = []
        cols = target_width // image_size
        for index in range(blocks):
            box = (
                (index % cols) * image_size,
                (index // cols) * image_size,
                ((index % cols) + 1) * image_size,
                ((index // cols) + 1) * image_size,
            )
            processed_images.append(resized_img.crop(box))

        if use_thumbnail and len(processed_images) != 1:
            processed_images.append(image.resize((image_size, image_size), resample=Image.Resampling.BICUBIC))
        return processed_images

    def _internvl_load_image(self, image_file: str, max_num: int = 12) -> torch.Tensor:
        image = Image.open(Path(image_file)).convert("RGB")
        processed_images = self._internvl_dynamic_preprocess(
            image=image,
            image_size=448,
            use_thumbnail=True,
            max_num=max_num,
        )
        assert self._internvl_transform is not None
        pixel_values = [self._internvl_transform(img) for img in processed_images]
        return torch.stack(pixel_values)

    def _model_device(self) -> torch.device:
        if hasattr(self.model, "device"):
            return self.model.device  # type: ignore[return-value]
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cuda:0")
