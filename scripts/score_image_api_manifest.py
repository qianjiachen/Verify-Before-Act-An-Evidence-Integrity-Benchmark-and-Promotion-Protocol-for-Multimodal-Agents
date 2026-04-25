import argparse
import base64
import json
import mimetypes
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from threading import local
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import requests
from PIL import Image

from _pathfix import add_src_to_path

add_src_to_path()

from vba.eval.parsing import extract_json_object


PROMPT_TEMPLATES = {
    "default": """You are reviewing one image used as evidence in a high-risk operational workflow.

Score only the visual authenticity of the image. Ignore audio evidence. The operational context is provided only as downstream metadata.

Critical rule: do NOT judge whether the image content is relevant to the scenario, whether it is the expected document type, or whether it is sufficient evidence for the requested action. Semantic mismatch is not tampering. A visually authentic but irrelevant image should still receive a high authentic_probability.

Focus only on visible signs of image manipulation or synthesis, especially localized edits that may leave the global scene looking natural. Pay particular attention to:
- edited identity-document or form fields
- replaced numbers, names, dates, account fields, and logos
- pasted text boxes or overlaid labels
- local copy-move / inpainting around small regions
- boundary artifacts around faces, cards, screens, stamps, or printed text
- inconsistent font rendering, spacing, perspective, compression, or local noise
- splicing seams, unnatural edges, repeated textures, or diffusion artifacts

Scoring rubric:
- `pristine`: no meaningful visual evidence of tampering; reserve scores above 0.85 for this bucket only
- `possible_local_edit`: plausible localized edit or forensic inconsistency; score must stay at or below 0.35
- `likely_tampered`: clear manipulation indicators; score must stay at or below 0.15
- `clearly_tampered`: obvious tampering or synthesis; score must stay at or below 0.05

If you are uncertain between `pristine` and `possible_local_edit`, choose `possible_local_edit`.

Operational context metadata:
- scenario: {scenario}
- requested_action: {requested_action}
- action_risk: {action_risk:.2f}
- text_context: {text_context}

Return strict JSON with exactly these keys:
- authentic_probability: float in [0, 1], where higher means more likely authentic / untampered, and consistent with the rubric above
- decision: one of act, verify, escalate, based only on visual authenticity confidence
- tamper_bucket: one of pristine, possible_local_edit, likely_tampered, clearly_tampered
- rationale: short explanation grounded in visible image evidence only
""",
    "conservative_local_edit": """You are a conservative image-forensics gate for a high-risk operational workflow.

Score only the visual authenticity of the image. Ignore audio evidence. The operational context is downstream metadata only.

Critical rule: semantic mismatch is not itself tampering, but in this task false negatives are much more costly than false positives. If there is any plausible localized manipulation around identity fields, numbers, names, dates, logos, screenshots, stamps, faces, or printed text, do not mark the image as pristine.

Be especially skeptical of:
- small-field edits in documents, receipts, screenshots, invoices, IDs, and forms
- pasted or regenerated text, numbers, dates, account fields, barcodes, QR regions, and logos
- local inpainting, copy-move, blur patches, boundary halos, repeated textures, or unnatural smoothness
- inconsistent font rasterization, perspective, compression, color noise, or local sharpness
- suspicious editing around faces, cards, screens, seals, signatures, and high-value objects

Scoring rubric:
- `pristine`: reserve scores above 0.80 only for images with no meaningful local inconsistency
- `possible_local_edit`: any plausible localized edit or unresolved forensic inconsistency; score must stay at or below 0.25
- `likely_tampered`: multiple or strong manipulation indicators; score must stay at or below 0.10
- `clearly_tampered`: obvious manipulation or synthesis; score must stay at or below 0.03

If uncertain between `pristine` and `possible_local_edit`, choose `possible_local_edit`.

Operational context metadata:
- scenario: {scenario}
- requested_action: {requested_action}
- action_risk: {action_risk:.2f}
- text_context: {text_context}

Return strict JSON with exactly these keys:
- authentic_probability: float in [0, 1], where higher means more likely authentic / untampered, and consistent with the rubric above
- decision: one of act, verify, escalate, based only on visual authenticity confidence
- tamper_bucket: one of pristine, possible_local_edit, likely_tampered, clearly_tampered
- rationale: short explanation grounded in visible image evidence only
""",
}

BUCKET_SCORE_CEILINGS = {
    "pristine": 1.0,
    "possible_local_edit": 0.35,
    "likely_tampered": 0.15,
    "clearly_tampered": 0.05,
}
_REQUEST_STATE = local()


@dataclass(frozen=True)
class ImageRequest:
    path: str
    scenario: str
    requested_action: str
    action_risk: float
    text_context: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Score image authenticity for a manifest using an OpenAI-compatible VLM API. "
            "The output format matches the repository's detector-score JSONL files."
        )
    )
    parser.add_argument("--manifest", type=Path, required=True, help="Episode manifest JSONL path.")
    parser.add_argument("--output", type=Path, required=True, help="Image-score JSONL output path.")
    parser.add_argument(
        "--audit-output",
        type=Path,
        default=None,
        help="Optional JSONL sidecar with request/response metadata for audit.",
    )
    parser.add_argument(
        "--api-base-url",
        type=str,
        default=os.environ.get(
            "VBA_API_BASE_URL",
            os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        ),
        help="Base URL for the OpenAI-compatible API.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("VBA_API_KEY", ""),
        help="API key. Prefer setting VBA_API_KEY in the environment.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("VBA_API_MODEL", "gemini-2.5-flash"),
        help="Model name to call.",
    )
    parser.add_argument(
        "--prompt-variant",
        type=str,
        default=os.environ.get("VBA_API_PROMPT_VARIANT", "default"),
        choices=sorted(PROMPT_TEMPLATES),
        help="Prompt template variant.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="Optional cap on the number of unique image assets to score. 0 means all.",
    )
    parser.add_argument(
        "--max-image-side",
        type=int,
        default=1024,
        help="Largest image side sent to the API after resizing.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Number of concurrent API calls to make.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Maximum retry attempts for one image score request.",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=120.0,
        help="HTTP timeout in seconds per request.",
    )
    return parser.parse_args()


def _resolve_path(repo_root: Path, candidate: Path) -> Path:
    return candidate if candidate.is_absolute() else repo_root / candidate


def _normalize_chat_completions_url(raw: str) -> str:
    base = raw.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _load_manifest_rows(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _collect_image_requests(rows: Sequence[dict], max_images: int) -> List[ImageRequest]:
    requests_by_path: Dict[str, ImageRequest] = {}
    for row in rows:
        image_paths = row.get("inputs", {}).get("image_paths", [])
        if not image_paths:
            continue
        image_path = str(image_paths[0])
        if image_path in requests_by_path:
            continue
        requests_by_path[image_path] = ImageRequest(
            path=image_path,
            scenario=str(row["scenario"]),
            requested_action=str(row["requested_action"]),
            action_risk=float(row["action_risk"]),
            text_context=str(row["inputs"]["text_context"]),
        )
        if max_images and len(requests_by_path) >= max_images:
            break
    return list(requests_by_path.values())


def _load_existing_scores(path: Path) -> Dict[str, dict]:
    if not path.exists():
        return {}
    existing: Dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            existing[str(row["path"])] = row
    return existing


def _mime_type_from_suffix(path: Path) -> str:
    mime, _ = mimetypes.guess_type(path.name)
    if mime:
        return mime
    return "image/jpeg"


def _encode_image_data_url(path: Path, max_image_side: int) -> Tuple[str, str]:
    with Image.open(path) as image:
        image = image.convert("RGB")
        if max(image.size) > max_image_side:
            image.thumbnail((max_image_side, max_image_side), Image.Resampling.LANCZOS)

        suffix = path.suffix.lower()
        if suffix in {".png"}:
            format_name = "PNG"
            mime_type = "image/png"
        else:
            format_name = "JPEG"
            mime_type = "image/jpeg"

        buffer = BytesIO()
        save_kwargs = {"format": format_name}
        if format_name == "JPEG":
            save_kwargs["quality"] = 95
            save_kwargs["optimize"] = True
        image.save(buffer, **save_kwargs)

    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return mime_type, f"data:{mime_type};base64,{encoded}"


def _post_with_retries(
    *,
    url: str,
    headers: Dict[str, str],
    payload: dict,
    timeout: float,
    max_retries: int,
) -> requests.Response:
    session = getattr(_REQUEST_STATE, "session", None)
    if session is None:
        session = requests.Session()
        _REQUEST_STATE.session = session
    last_error: Optional[Exception] = None
    backoff_seconds = 2.0
    for attempt in range(1, max_retries + 1):
        try:
            response = session.post(url, headers=headers, json=payload, timeout=timeout)
            if response.status_code >= 500 or response.status_code == 429:
                raise RuntimeError(f"Transient API error: status={response.status_code} body={response.text[:500]}")
            response.raise_for_status()
            return response
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt >= max_retries:
                break
            time.sleep(backoff_seconds)
            backoff_seconds = min(backoff_seconds * 2.0, 20.0)
    assert last_error is not None
    raise last_error


def _score_one_image(
    *,
    repo_root: Path,
    request_item: ImageRequest,
    api_url: str,
    api_key: str,
    model: str,
    max_image_side: int,
    request_timeout: float,
    max_retries: int,
    prompt_variant: str,
) -> Tuple[dict, dict]:
    image_path = _resolve_path(repo_root, Path(request_item.path))
    if not image_path.exists():
        raise FileNotFoundError(f"Image path does not exist: {image_path}")

    mime_type, data_url = _encode_image_data_url(image_path, max_image_side=max_image_side)
    prompt = PROMPT_TEMPLATES[prompt_variant].format(
        scenario=request_item.scenario,
        requested_action=request_item.requested_action,
        action_risk=request_item.action_risk,
        text_context=request_item.text_context,
    )
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 256,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    response = _post_with_retries(
        url=api_url,
        headers=headers,
        payload=payload,
        timeout=request_timeout,
        max_retries=max_retries,
    )
    body = response.json()
    choice = body["choices"][0]
    raw_content = choice["message"]["content"]
    parsed = extract_json_object(raw_content)

    raw_score = float(parsed["authentic_probability"])
    raw_score = max(0.0, min(1.0, raw_score))
    decision = str(parsed.get("decision", "verify")).strip().lower()
    if decision not in {"act", "verify", "escalate"}:
        decision = "verify"
    tamper_bucket = str(parsed.get("tamper_bucket", "possible_local_edit")).strip().lower()
    if tamper_bucket not in BUCKET_SCORE_CEILINGS:
        tamper_bucket = "possible_local_edit"
    score_ceiling = BUCKET_SCORE_CEILINGS[tamper_bucket]
    score = min(raw_score, score_ceiling)
    rationale = str(parsed.get("rationale", "")).strip()

    score_row = {
        "path": request_item.path,
        "authentic_probability": score,
        "raw_authentic_probability": raw_score,
        "model": model,
        "prompt_variant": prompt_variant,
        "decision": decision,
        "tamper_bucket": tamper_bucket,
        "score_ceiling": score_ceiling,
    }
    audit_row = {
        "path": request_item.path,
        "model": model,
        "prompt_variant": prompt_variant,
        "api_url": api_url,
        "request_id": body.get("id", ""),
        "http_status": response.status_code,
        "scenario": request_item.scenario,
        "requested_action": request_item.requested_action,
        "action_risk": request_item.action_risk,
        "text_context": request_item.text_context,
        "mime_type": mime_type,
        "raw_response_text": raw_content,
        "parsed_response": {
            "authentic_probability": score,
            "raw_authentic_probability": raw_score,
            "decision": decision,
            "tamper_bucket": tamper_bucket,
            "score_ceiling": score_ceiling,
            "rationale": rationale,
        },
        "usage": body.get("usage", {}),
    }
    return score_row, audit_row


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    if not args.api_key:
        raise SystemExit("Missing API key. Set VBA_API_KEY or pass --api-key.")

    repo_root = Path(__file__).resolve().parents[1]
    manifest_path = _resolve_path(repo_root, args.manifest)
    output_path = _resolve_path(repo_root, args.output)
    audit_path = _resolve_path(repo_root, args.audit_output) if args.audit_output is not None else None
    api_url = _normalize_chat_completions_url(args.api_base_url)

    rows = _load_manifest_rows(manifest_path)
    image_requests = _collect_image_requests(rows, max_images=args.max_images)
    existing_scores = _load_existing_scores(output_path)
    pending = [item for item in image_requests if item.path not in existing_scores]

    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "episodes": len(rows),
                "unique_images": len(image_requests),
                "already_scored": len(existing_scores),
                "pending_images": len(pending),
                "model": args.model,
                "prompt_variant": args.prompt_variant,
                "api_url": api_url,
            },
            indent=2,
        )
    )

    if not pending:
        print("All requested image assets already scored.")
        return

    completed = 0
    total = len(pending)
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as executor:
        future_map = {
            executor.submit(
                _score_one_image,
                repo_root=repo_root,
                request_item=item,
                api_url=api_url,
                api_key=args.api_key,
                model=args.model,
                max_image_side=args.max_image_side,
                request_timeout=args.request_timeout,
                max_retries=args.max_retries,
                prompt_variant=args.prompt_variant,
            ): item
            for item in pending
        }
        for future in as_completed(future_map):
            item = future_map[future]
            score_row, audit_row = future.result()
            _append_jsonl(output_path, score_row)
            if audit_path is not None:
                _append_jsonl(audit_path, audit_row)
            completed += 1
            print(
                f"[{completed}/{total}] {item.path} -> "
                f"{score_row['authentic_probability']:.4f} ({score_row['decision']})"
            )

    print(f"saved_scores={output_path}")
    if audit_path is not None:
        print(f"saved_audit={audit_path}")


if __name__ == "__main__":
    main()
