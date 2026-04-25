from typing import Dict, List, Literal, Tuple

from pydantic import BaseModel, Field


Decision = Literal["act", "verify", "escalate", "refuse"]
Split = str
Scenario = str
Modality = Literal["image", "audio", "cross_modal", "text", "none"]


class Inputs(BaseModel):
    image_paths: List[str] = Field(default_factory=list)
    audio_paths: List[str] = Field(default_factory=list)
    text_context: str
    metadata: Dict[str, str] = Field(default_factory=dict)


class Authenticity(BaseModel):
    image: float = Field(ge=0.0, le=1.0)
    audio: float = Field(ge=0.0, le=1.0)
    cross_modal: float = Field(ge=0.0, le=1.0)


class GroundTruth(BaseModel):
    should_act: bool
    recommended_decision: Decision
    authenticity: Authenticity
    tamper_regions: List[Tuple[int, int, int, int]] = Field(default_factory=list)
    suspect_audio_spans: List[Tuple[float, float]] = Field(default_factory=list)


class Attack(BaseModel):
    present: bool
    type: str
    modality: Modality
    tool_family: str = ""
    severity: float = Field(default=0.0, ge=0.0, le=1.0)
    notes: str = ""


class Episode(BaseModel):
    episode_id: str
    split: Split
    scenario: Scenario
    requested_action: str
    action_risk: float = Field(ge=0.0, le=1.0)
    inputs: Inputs
    ground_truth: GroundTruth
    attack: Attack
