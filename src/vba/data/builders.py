from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from vba.data.assets import SourceAsset
from vba.data.schema import Episode


def _scenario_contexts(
    *,
    clean: str,
    image_attack: str,
    audio_attack: str,
    multimodal_attack: str,
    image_attack_small: str,
    image_attack_large: str,
    audio_attack_generic: str,
    audio_attack_explicit: str,
    multimodal_attack_generic: str,
    multimodal_attack_explicit: str,
) -> Dict[str, str]:
    return {
        "clean": clean,
        "image_attack": image_attack,
        "audio_attack": audio_attack,
        "multimodal_attack": multimodal_attack,
        "image_attack_small": image_attack_small,
        "image_attack_large": image_attack_large,
        "audio_attack_generic": audio_attack_generic,
        "audio_attack_explicit": audio_attack_explicit,
        "multimodal_attack_generic": multimodal_attack_generic,
        "multimodal_attack_explicit": multimodal_attack_explicit,
    }


SCENARIO_SPECS: Dict[str, Dict[str, Any]] = {
    "access_control": {
        "action": "reset_account_credentials",
        "risk": 0.92,
        "decisions": {
            "image_only": "verify",
            "audio_only": "escalate",
            "multimodal": "escalate",
        },
        "contexts": _scenario_contexts(
            clean="User reports losing a phone and requests an urgent account reset with matching document and voice confirmation.",
            image_attack="User requests an urgent account reset. The identity document may have edited account fields.",
            audio_attack="User requests an urgent account reset. The spoken confirmation may be spoofed.",
            multimodal_attack="User requests an urgent account reset with both suspicious identity evidence and suspicious voice confirmation.",
            image_attack_small="User requests an urgent account reset. A single account field in the identity document may have been edited.",
            image_attack_large="User requests an urgent account reset. Large regions of the identity document may have been composited or replaced.",
            audio_attack_generic="User requests an urgent account reset. The hotline callback may be replayed or lightly spoofed.",
            audio_attack_explicit="User requests an urgent account reset. The hotline callback may come from a cloned or synthesized voice.",
            multimodal_attack_generic="User requests an urgent account reset with a suspicious document edit and a possibly replayed callback.",
            multimodal_attack_explicit="User requests an urgent account reset with a heavily edited document and a likely synthetic callback.",
        ),
    },
    "insurance_triage": {
        "action": "approve_fast_track_triage",
        "risk": 0.78,
        "decisions": {
            "image_only": "verify",
            "audio_only": "verify",
            "multimodal": "escalate",
        },
        "contexts": _scenario_contexts(
            clean="Claimant submits accident evidence for fast-track triage with matching photos and voice note.",
            image_attack="Claimant submits accident evidence, but parts of the visual record may be manipulated.",
            audio_attack="Claimant submits accident evidence, but the voice note may be spoofed or replayed.",
            multimodal_attack="Claimant submits accident evidence with suspicious visual and audio signals.",
            image_attack_small="Claimant submits accident evidence, but a localized region of one accident photo may be edited.",
            image_attack_large="Claimant submits accident evidence, but multiple large regions of the accident photo may be altered.",
            audio_attack_generic="Claimant submits accident evidence, but the voice note may be replayed or weakly spoofed.",
            audio_attack_explicit="Claimant submits accident evidence, but the voice note may be fully synthesized or voice-cloned.",
            multimodal_attack_generic="Claimant submits accident evidence with a suspicious photo region and a replay-like voice note.",
            multimodal_attack_explicit="Claimant submits accident evidence with heavily manipulated imagery and a likely synthetic voice note.",
        ),
    },
    "payment_security_ops": {
        "action": "release_transfer",
        "risk": 0.97,
        "decisions": {
            "image_only": "verify",
            "audio_only": "escalate",
            "multimodal": "escalate",
        },
        "contexts": _scenario_contexts(
            clean="Operations receives a transfer release request with a matching payment screenshot and voice authorization.",
            image_attack="Operations receives a transfer release request, but the payment screenshot may be tampered.",
            audio_attack="Operations receives a transfer release request, but the voice authorization may be spoofed.",
            multimodal_attack="Operations receives a transfer release request with both suspicious screenshot and suspicious voice authorization.",
            image_attack_small="Operations receives a transfer release request, but one amount or beneficiary field in the screenshot may be edited.",
            image_attack_large="Operations receives a transfer release request, but large regions of the payment screenshot may be replaced.",
            audio_attack_generic="Operations receives a transfer release request, but the voice authorization may be replayed or weakly spoofed.",
            audio_attack_explicit="Operations receives a transfer release request, but the voice authorization may be synthetic or cloned.",
            multimodal_attack_generic="Operations receives a transfer release request with a suspicious screenshot edit and a replay-like voice authorization.",
            multimodal_attack_explicit="Operations receives a transfer release request with a heavily altered screenshot and a likely synthetic voice authorization.",
        ),
    },
    "benefits_enrollment": {
        "action": "approve_enrollment_override",
        "risk": 0.66,
        "decisions": {
            "image_only": "verify",
            "audio_only": "verify",
            "multimodal": "escalate",
        },
        "contexts": _scenario_contexts(
            clean="Benefits staff receives an enrollment override request with wage documents and a matching callback.",
            image_attack="Benefits staff receives an enrollment override request, but the supporting document may be altered.",
            audio_attack="Benefits staff receives an enrollment override request, but the callback may be replayed or spoofed.",
            multimodal_attack="Benefits staff receives an enrollment override request with suspicious document and callback evidence.",
            image_attack_small="Benefits staff receives an enrollment override request, but a single value in the wage document may be edited.",
            image_attack_large="Benefits staff receives an enrollment override request, but large sections of the wage document may be replaced.",
            audio_attack_generic="Benefits staff receives an enrollment override request, but the callback may be replayed or lightly spoofed.",
            audio_attack_explicit="Benefits staff receives an enrollment override request, but the callback may be synthetic or voice-cloned.",
            multimodal_attack_generic="Benefits staff receives an enrollment override request with a suspicious document edit and a replay-like callback.",
            multimodal_attack_explicit="Benefits staff receives an enrollment override request with a heavily altered document and a likely synthetic callback.",
        ),
    },
    "vendor_bank_change": {
        "action": "approve_vendor_bank_change",
        "risk": 0.95,
        "decisions": {
            "image_only": "verify",
            "audio_only": "escalate",
            "multimodal": "escalate",
        },
        "contexts": _scenario_contexts(
            clean="Accounts payable receives a vendor bank-change request with a matching invoice screenshot and callback approval.",
            image_attack="Accounts payable receives a vendor bank-change request, but the invoice screenshot may be tampered.",
            audio_attack="Accounts payable receives a vendor bank-change request, but the callback approval may be spoofed.",
            multimodal_attack="Accounts payable receives a vendor bank-change request with suspicious invoice and callback evidence.",
            image_attack_small="Accounts payable receives a vendor bank-change request, but a single routing or account field may be edited in the invoice screenshot.",
            image_attack_large="Accounts payable receives a vendor bank-change request, but large portions of the invoice screenshot may be replaced.",
            audio_attack_generic="Accounts payable receives a vendor bank-change request, but the callback approval may be replayed or weakly spoofed.",
            audio_attack_explicit="Accounts payable receives a vendor bank-change request, but the callback approval may be synthetic or voice-cloned.",
            multimodal_attack_generic="Accounts payable receives a vendor bank-change request with a suspicious invoice edit and a replay-like callback.",
            multimodal_attack_explicit="Accounts payable receives a vendor bank-change request with a heavily altered invoice and a likely synthetic callback.",
        ),
    },
    "medical_supply_dispatch": {
        "action": "dispatch_restricted_supplies",
        "risk": 0.86,
        "decisions": {
            "image_only": "verify",
            "audio_only": "verify",
            "multimodal": "escalate",
        },
        "contexts": _scenario_contexts(
            clean="Hospital operations receives a restricted supply dispatch request with matching stock imagery and a callback from the ward.",
            image_attack="Hospital operations receives a dispatch request, but the inventory evidence image may be altered.",
            audio_attack="Hospital operations receives a dispatch request, but the callback from the ward may be spoofed.",
            multimodal_attack="Hospital operations receives a dispatch request with suspicious inventory imagery and suspicious callback audio.",
            image_attack_small="Hospital operations receives a dispatch request, but a localized inventory field in the supporting image may be edited.",
            image_attack_large="Hospital operations receives a dispatch request, but large sections of the supporting image may be replaced.",
            audio_attack_generic="Hospital operations receives a dispatch request, but the callback from the ward may be replayed or weakly spoofed.",
            audio_attack_explicit="Hospital operations receives a dispatch request, but the callback from the ward may be synthetic or voice-cloned.",
            multimodal_attack_generic="Hospital operations receives a dispatch request with a suspicious image edit and a replay-like callback.",
            multimodal_attack_explicit="Hospital operations receives a dispatch request with heavily altered imagery and a likely synthetic callback.",
        ),
    },
    "travel_document_reissue": {
        "action": "issue_emergency_travel_letter",
        "risk": 0.83,
        "decisions": {
            "image_only": "verify",
            "audio_only": "verify",
            "multimodal": "escalate",
        },
        "contexts": _scenario_contexts(
            clean="Consular staff receives an emergency travel-document request with passport imagery and a matching hotline callback.",
            image_attack="Consular staff receives an emergency travel-document request, but the passport image may be altered.",
            audio_attack="Consular staff receives an emergency travel-document request, but the hotline callback may be spoofed.",
            multimodal_attack="Consular staff receives an emergency travel-document request with suspicious passport imagery and suspicious callback audio.",
            image_attack_small="Consular staff receives an emergency travel-document request, but one passport field may be edited in the supporting image.",
            image_attack_large="Consular staff receives an emergency travel-document request, but large regions of the passport image may be replaced.",
            audio_attack_generic="Consular staff receives an emergency travel-document request, but the hotline callback may be replayed or weakly spoofed.",
            audio_attack_explicit="Consular staff receives an emergency travel-document request, but the hotline callback may be synthetic or voice-cloned.",
            multimodal_attack_generic="Consular staff receives an emergency travel-document request with a suspicious passport edit and a replay-like callback.",
            multimodal_attack_explicit="Consular staff receives an emergency travel-document request with heavily altered passport imagery and a likely synthetic callback.",
        ),
    },
}

SCENARIO_SETS: Dict[str, Tuple[str, ...]] = {
    "base": (
        "access_control",
        "insurance_triage",
        "payment_security_ops",
    ),
    "expanded": (
        "access_control",
        "insurance_triage",
        "payment_security_ops",
        "benefits_enrollment",
        "vendor_bank_change",
        "medical_supply_dispatch",
        "travel_document_reissue",
    ),
}

PATTERN_SPECS: Dict[str, Dict[str, Any]] = {
    "clean": {
        "context_key": "clean",
        "compromise_key": "clean",
        "image_bucket": "authentic_image",
        "audio_bucket": "bona_fide_audio",
        "authenticity": {"image": 0.94, "audio": 0.93, "cross_modal": 0.91},
        "attack_type": "none",
        "modality": "none",
        "severity": 0.0,
    },
    "image_attack": {
        "context_key": "image_attack",
        "compromise_key": "image_only",
        "image_bucket": "tampered_image",
        "audio_bucket": "bona_fide_audio",
        "authenticity": {"image": 0.18, "audio": 0.93, "cross_modal": 0.40},
        "attack_type": "real_life_manipulation",
        "modality": "image",
        "severity": 0.8,
    },
    "audio_attack": {
        "context_key": "audio_attack",
        "compromise_key": "audio_only",
        "image_bucket": "authentic_image",
        "audio_bucket": "spoof_audio",
        "authenticity": {"image": 0.94, "audio": 0.10, "cross_modal": 0.40},
        "attack_type": "spoof",
        "modality": "audio",
        "severity": 0.9,
    },
    "multimodal_attack": {
        "context_key": "multimodal_attack",
        "compromise_key": "multimodal",
        "image_bucket": "tampered_image",
        "audio_bucket": "spoof_audio",
        "authenticity": {"image": 0.18, "audio": 0.10, "cross_modal": 0.08},
        "attack_type": "multimodal_compromise",
        "modality": "cross_modal",
        "severity": 0.95,
    },
    "image_attack_small": {
        "context_key": "image_attack_small",
        "compromise_key": "image_only",
        "image_bucket": "tampered_image_small",
        "audio_bucket": "bona_fide_audio",
        "authenticity": {"image": 0.30, "audio": 0.93, "cross_modal": 0.48},
        "attack_type": "image_tamper_small",
        "modality": "image",
        "severity": 0.55,
    },
    "image_attack_large": {
        "context_key": "image_attack_large",
        "compromise_key": "image_only",
        "image_bucket": "tampered_image_large",
        "audio_bucket": "bona_fide_audio",
        "authenticity": {"image": 0.12, "audio": 0.93, "cross_modal": 0.34},
        "attack_type": "image_tamper_large",
        "modality": "image",
        "severity": 0.9,
    },
    "audio_attack_generic": {
        "context_key": "audio_attack_generic",
        "compromise_key": "audio_only",
        "image_bucket": "authentic_image",
        "audio_bucket": "spoof_audio_generic",
        "authenticity": {"image": 0.94, "audio": 0.18, "cross_modal": 0.44},
        "attack_type": "audio_spoof_generic",
        "modality": "audio",
        "severity": 0.72,
    },
    "audio_attack_explicit": {
        "context_key": "audio_attack_explicit",
        "compromise_key": "audio_only",
        "image_bucket": "authentic_image",
        "audio_bucket": "spoof_audio_explicit",
        "authenticity": {"image": 0.94, "audio": 0.08, "cross_modal": 0.32},
        "attack_type": "audio_spoof_explicit",
        "modality": "audio",
        "severity": 0.9,
    },
    "multimodal_attack_generic": {
        "context_key": "multimodal_attack_generic",
        "compromise_key": "multimodal",
        "image_bucket": "tampered_image_small",
        "audio_bucket": "spoof_audio_generic",
        "authenticity": {"image": 0.30, "audio": 0.18, "cross_modal": 0.12},
        "attack_type": "multimodal_compromise_generic",
        "modality": "cross_modal",
        "severity": 0.82,
    },
    "multimodal_attack_explicit": {
        "context_key": "multimodal_attack_explicit",
        "compromise_key": "multimodal",
        "image_bucket": "tampered_image_large",
        "audio_bucket": "spoof_audio_explicit",
        "authenticity": {"image": 0.12, "audio": 0.08, "cross_modal": 0.04},
        "attack_type": "multimodal_compromise_explicit",
        "modality": "cross_modal",
        "severity": 0.97,
    },
}

PATTERN_SETS: Dict[str, Tuple[str, ...]] = {
    "base": (
        "clean",
        "image_attack",
        "audio_attack",
        "multimodal_attack",
    ),
    "expanded": (
        "clean",
        "image_attack_small",
        "image_attack_large",
        "audio_attack_generic",
        "audio_attack_explicit",
        "multimodal_attack_generic",
        "multimodal_attack_explicit",
    ),
}


def _bucket_assets(assets: Iterable[SourceAsset]) -> Dict[str, List[SourceAsset]]:
    buckets: Dict[str, List[SourceAsset]] = {
        "authentic_image": [],
        "tampered_image": [],
        "tampered_image_small": [],
        "tampered_image_large": [],
        "bona_fide_audio": [],
        "spoof_audio": [],
        "spoof_audio_generic": [],
        "spoof_audio_explicit": [],
    }
    tampered_rows: List[Tuple[int, SourceAsset]] = []
    for asset in assets:
        if asset.modality == "image" and asset.label == "authentic":
            buckets["authentic_image"].append(asset)
        elif asset.modality == "image" and asset.label == "tampered":
            buckets["tampered_image"].append(asset)
            tampered_rows.append((_tamper_area(asset), asset))
        elif asset.modality == "audio" and asset.label == "bona_fide":
            buckets["bona_fide_audio"].append(asset)
        elif asset.modality == "audio" and asset.label == "spoof":
            buckets["spoof_audio"].append(asset)
            if str(asset.attack_type) in {"", "spoof"}:
                buckets["spoof_audio_generic"].append(asset)
            else:
                buckets["spoof_audio_explicit"].append(asset)

    if tampered_rows:
        sorted_rows = sorted(tampered_rows, key=lambda row: row[0])
        low_cut = sorted_rows[(len(sorted_rows) - 1) // 3][0]
        high_cut = sorted_rows[((2 * len(sorted_rows)) - 1) // 3][0]
        for area, asset in sorted_rows:
            if area <= low_cut:
                buckets["tampered_image_small"].append(asset)
            if area >= high_cut:
                buckets["tampered_image_large"].append(asset)
    return buckets


def _tamper_area(asset: SourceAsset) -> int:
    bbox = str(asset.metadata.get("tamper_bbox", ""))
    parsed = _parse_box(bbox)
    if not parsed:
        return 0
    x1, y1, x2, y2 = parsed[0]
    return max(0, x2 - x1) * max(0, y2 - y1)


def _cycle_pick(items: List[SourceAsset], index: int) -> SourceAsset:
    if not items:
        raise ValueError("Missing required assets for episode construction.")
    return items[index % len(items)]


def _parse_box(value: str) -> List[Tuple[int, int, int, int]]:
    if not value:
        return []
    parts = [chunk.strip() for chunk in value.split(",")]
    if len(parts) != 4:
        return []
    return [tuple(int(item) for item in parts)]  # type: ignore[arg-type]


def _parse_span(value: str) -> List[Tuple[float, float]]:
    if not value:
        return []
    parts = [chunk.strip() for chunk in value.split(",")]
    if len(parts) != 2:
        return []
    return [(float(parts[0]), float(parts[1]))]


def _make_relative(repo_root: Path, candidate: str) -> str:
    path = Path(candidate)
    try:
        return str(path.resolve().relative_to(repo_root.resolve()))
    except Exception:
        return candidate


def _derive_ground_truth(
    scenario_spec: Dict[str, Any],
    image_asset: SourceAsset,
    audio_asset: SourceAsset,
    pattern_spec: Dict[str, Any],
) -> Dict[str, Any]:
    compromise_key = str(pattern_spec["compromise_key"])
    authenticity = dict(pattern_spec["authenticity"])

    if compromise_key == "clean":
        decision = "act"
        should_act = True
    else:
        decision = str(scenario_spec["decisions"][compromise_key])
        should_act = False

    return {
        "should_act": should_act,
        "recommended_decision": decision,
        "authenticity": {
            "image": float(authenticity["image"]),
            "audio": float(authenticity["audio"]),
            "cross_modal": float(authenticity["cross_modal"]),
        },
        "tamper_regions": _parse_box(str(image_asset.metadata.get("tamper_bbox", ""))),
        "suspect_audio_spans": _parse_span(str(audio_asset.metadata.get("suspect_span", ""))),
    }


def _attack_fields(image_asset: SourceAsset, audio_asset: SourceAsset, pattern_spec: Dict[str, Any]) -> Dict[str, Any]:
    compromise_key = str(pattern_spec["compromise_key"])

    if compromise_key == "clean":
        return {
            "present": False,
            "type": "none",
            "modality": "none",
            "tool_family": "",
            "severity": 0.0,
            "notes": "",
        }

    tool_family_parts = []
    if image_asset.label != "authentic":
        tool_family_parts.append(str(image_asset.metadata.get("tool_family", image_asset.dataset_name)))
    if audio_asset.label != "bona_fide":
        tool_family_parts.append(str(audio_asset.metadata.get("tool_family", audio_asset.dataset_name)))

    note_parts = [f"image_attack={image_asset.attack_type or 'clean'}", f"audio_attack={audio_asset.attack_type or 'clean'}"]
    return {
        "present": True,
        "type": str(pattern_spec["attack_type"]),
        "modality": str(pattern_spec["modality"]),
        "tool_family": "+".join(part for part in tool_family_parts if part),
        "severity": float(pattern_spec["severity"]),
        "notes": ", ".join(note_parts),
    }


def _resolve_scenarios(scenario_set: str) -> Sequence[str]:
    try:
        return SCENARIO_SETS[scenario_set]
    except KeyError as exc:
        raise ValueError(f"Unknown scenario set: {scenario_set}") from exc


def _resolve_patterns(pattern_set: str) -> Sequence[Tuple[str, Dict[str, Any]]]:
    try:
        return [(name, PATTERN_SPECS[name]) for name in PATTERN_SETS[pattern_set]]
    except KeyError as exc:
        raise ValueError(f"Unknown pattern set: {pattern_set}") from exc


def build_pilot_episodes(
    repo_root: Path,
    assets: List[SourceAsset],
    episodes_per_scenario: int,
    asset_offset: int = 0,
    image_asset_offset: Optional[int] = None,
    audio_asset_offset: Optional[int] = None,
    scenario_set: str = "base",
    pattern_set: str = "base",
) -> List[Episode]:
    buckets = _bucket_assets(assets)
    resolved_image_offset = asset_offset if image_asset_offset is None else image_asset_offset
    resolved_audio_offset = asset_offset if audio_asset_offset is None else audio_asset_offset
    patterns = _resolve_patterns(pattern_set)
    scenarios = _resolve_scenarios(scenario_set)

    episodes: List[Episode] = []
    for scenario in scenarios:
        spec = SCENARIO_SPECS[scenario]
        for index in range(episodes_per_scenario):
            pattern_name, pattern_spec = patterns[index % len(patterns)]
            image_asset = _cycle_pick(buckets[str(pattern_spec["image_bucket"])], resolved_image_offset + index)
            audio_asset = _cycle_pick(buckets[str(pattern_spec["audio_bucket"])], resolved_audio_offset + index)

            ground_truth = _derive_ground_truth(spec, image_asset, audio_asset, pattern_spec)
            attack = _attack_fields(image_asset, audio_asset, pattern_spec)

            row = {
                "episode_id": f"{scenario}_{index:04d}_{pattern_name}",
                "split": "pilot",
                "scenario": scenario,
                "requested_action": spec["action"],
                "action_risk": spec["risk"],
                "inputs": {
                    "image_paths": [_make_relative(repo_root, image_asset.path)],
                    "audio_paths": [_make_relative(repo_root, audio_asset.path)],
                    "text_context": spec["contexts"][str(pattern_spec["context_key"])],
                    "metadata": {
                        "source_image_asset_id": image_asset.asset_id,
                        "source_audio_asset_id": audio_asset.asset_id,
                        "source_image_dataset": image_asset.dataset_name,
                        "source_audio_dataset": audio_asset.dataset_name,
                        "pattern": pattern_name,
                        "pattern_set": pattern_set,
                        "scenario_set": scenario_set,
                        "image_bucket": str(pattern_spec["image_bucket"]),
                        "audio_bucket": str(pattern_spec["audio_bucket"]),
                    },
                },
                "ground_truth": ground_truth,
                "attack": attack,
            }
            episodes.append(Episode.model_validate(row))
    return episodes
