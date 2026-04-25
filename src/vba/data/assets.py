import json
from pathlib import Path
from typing import Any, Dict, List, Literal

from pydantic import BaseModel, Field


AssetModality = Literal["image", "audio"]
AssetLabel = Literal["authentic", "tampered", "bona_fide", "spoof"]


class SourceAsset(BaseModel):
    asset_id: str
    dataset_name: str
    modality: AssetModality
    label: AssetLabel
    path: str
    split: str = "source"
    attack_type: str = ""
    mask_path: str = ""
    transcript: str = ""
    speaker_id: str = ""
    provenance: Dict[str, str] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)


def load_source_assets(path: Path) -> List[SourceAsset]:
    assets = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            assets.append(SourceAsset.model_validate(json.loads(line)))
    return assets


def dump_source_assets(path: Path, assets: List[SourceAsset]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for asset in assets:
            handle.write(json.dumps(asset.model_dump(), ensure_ascii=False) + "\n")

