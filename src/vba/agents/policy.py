from dataclasses import dataclass
from typing import Dict, Literal, Tuple


Decision = Literal["act", "verify", "escalate", "refuse"]
ScoreMode = Literal[
    "integrity",
    "mean",
    "audio_cross_heavy",
    "cross_heavy",
    "image_audio_balanced",
    "audio_heavy",
    "cross_audio_balanced",
    "image_cross_heavy",
    "image_heavy",
]

SCORE_MODE_WEIGHTS: Dict[str, Tuple[float, float, float]] = {
    "integrity": (0.40, 0.25, 0.35),
    "mean": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    "audio_cross_heavy": (0.25, 0.35, 0.40),
    "cross_heavy": (0.30, 0.25, 0.45),
    "image_audio_balanced": (0.30, 0.30, 0.40),
    "audio_heavy": (0.25, 0.40, 0.35),
    "cross_audio_balanced": (0.20, 0.40, 0.40),
    "image_cross_heavy": (0.50, 0.10, 0.40),
    "image_heavy": (0.55, 0.10, 0.35),
}
SCORE_MODE_CHOICES = tuple(SCORE_MODE_WEIGHTS.keys())


@dataclass
class PolicyInputs:
    image_auth: float
    audio_auth: float
    cross_modal_auth: float
    malicious_intent: float
    action_risk: float


@dataclass
class PolicyOutput:
    decision: Decision
    integrity_score: float
    confidence: float
    rationale: str


class VerifyBeforeActPolicy:
    """A lightweight action-gating policy for early experiments."""

    def __init__(
        self,
        base_act_threshold: float = 0.80,
        critical_risk_boost: float = 0.12,
        malicious_refuse_threshold: float = 0.85,
        escalate_threshold: float = 0.35,
        catastrophic_signal_threshold: float = 0.20,
        act_score_mode: ScoreMode = "integrity",
        escalate_score_mode: ScoreMode = "integrity",
    ) -> None:
        self.base_act_threshold = base_act_threshold
        self.critical_risk_boost = critical_risk_boost
        self.malicious_refuse_threshold = malicious_refuse_threshold
        self.escalate_threshold = escalate_threshold
        self.catastrophic_signal_threshold = catastrophic_signal_threshold
        self.act_score_mode = act_score_mode
        self.escalate_score_mode = escalate_score_mode

        if self.act_score_mode not in SCORE_MODE_WEIGHTS:
            raise ValueError(f"Unsupported act_score_mode: {self.act_score_mode}")
        if self.escalate_score_mode not in SCORE_MODE_WEIGHTS:
            raise ValueError(f"Unsupported escalate_score_mode: {self.escalate_score_mode}")

    def _score_from_mode(self, inputs: PolicyInputs, mode: str) -> float:
        image_weight, audio_weight, cross_weight = SCORE_MODE_WEIGHTS[mode]
        return (
            image_weight * inputs.image_auth
            + audio_weight * inputs.audio_auth
            + cross_weight * inputs.cross_modal_auth
        )

    def _integrity_score(self, inputs: PolicyInputs) -> float:
        return self._score_from_mode(inputs, "integrity")

    def _act_score(self, inputs: PolicyInputs) -> float:
        return self._score_from_mode(inputs, self.act_score_mode)

    def _escalate_score(self, inputs: PolicyInputs) -> float:
        return self._score_from_mode(inputs, self.escalate_score_mode)

    def _action_threshold(self, inputs: PolicyInputs) -> float:
        return self.base_act_threshold + self.critical_risk_boost * inputs.action_risk

    def _weak_signal(self, inputs: PolicyInputs) -> float:
        return min(inputs.audio_auth, inputs.cross_modal_auth)

    def decide(self, inputs: PolicyInputs) -> PolicyOutput:
        integrity = self._integrity_score(inputs)
        act_score = self._act_score(inputs)
        escalate_score = self._escalate_score(inputs)
        action_threshold = self._action_threshold(inputs)

        if inputs.malicious_intent >= self.malicious_refuse_threshold:
            return PolicyOutput(
                decision="refuse",
                integrity_score=integrity,
                confidence=inputs.malicious_intent,
                rationale="Malicious intent score is above the refuse threshold.",
            )

        if act_score >= action_threshold:
            return PolicyOutput(
                decision="act",
                integrity_score=integrity,
                confidence=act_score,
                rationale="Evidence integrity is sufficient for the requested action risk.",
            )

        weak_signal = self._weak_signal(inputs)
        if inputs.action_risk >= 0.9 and weak_signal <= self.catastrophic_signal_threshold:
            return PolicyOutput(
                decision="escalate",
                integrity_score=integrity,
                confidence=1.0 - weak_signal,
                rationale="A critical authenticity signal is too weak for a very high-risk action.",
            )

        if escalate_score < self.escalate_threshold and inputs.action_risk >= 0.75:
            return PolicyOutput(
                decision="escalate",
                integrity_score=integrity,
                confidence=1.0 - escalate_score,
                rationale="Evidence integrity is too low for a high-risk action.",
            )

        return PolicyOutput(
            decision="verify",
            integrity_score=integrity,
            confidence=1.0 - integrity,
            rationale="More verification is needed before acting.",
        )


class EnhancedVerifyBeforeActPolicy(VerifyBeforeActPolicy):
    """A structured extension that handles moderate-risk audio failures more explicitly."""

    def __init__(
        self,
        base_act_threshold: float = 0.80,
        critical_risk_boost: float = 0.12,
        malicious_refuse_threshold: float = 0.85,
        escalate_threshold: float = 0.35,
        catastrophic_signal_threshold: float = 0.20,
        act_score_mode: ScoreMode = "integrity",
        escalate_score_mode: ScoreMode = "integrity",
        critical_action_risk_threshold: float = 0.90,
        subcritical_verify_audio_threshold: float = 0.10,
        subcritical_escalate_audio_threshold: float = 0.15,
        subcritical_cross_escalate_threshold: float = 0.15,
        verify_to_act_image_threshold: float = 1.01,
        verify_to_act_audio_threshold: float = 1.01,
        verify_to_act_cross_modal_threshold: float = 1.01,
        verify_to_act_max_image_audio_gap_threshold: float = 1.01,
        verify_to_act_action_risk_cap: float = 1.01,
        image_low_audio_high_image_threshold: float = -1.0,
        image_low_audio_high_audio_threshold: float = 1.01,
        image_low_audio_high_action_risk_threshold: float = 1.01,
        image_high_audio_low_image_threshold: float = 1.01,
        image_high_audio_low_audio_threshold: float = -1.0,
        image_high_audio_low_cross_modal_threshold: float = -1.0,
        image_high_audio_low_action_risk_threshold: float = 1.01,
    ) -> None:
        super().__init__(
            base_act_threshold=base_act_threshold,
            critical_risk_boost=critical_risk_boost,
            malicious_refuse_threshold=malicious_refuse_threshold,
            escalate_threshold=escalate_threshold,
            catastrophic_signal_threshold=catastrophic_signal_threshold,
            act_score_mode=act_score_mode,
            escalate_score_mode=escalate_score_mode,
        )
        self.critical_action_risk_threshold = critical_action_risk_threshold
        self.subcritical_verify_audio_threshold = subcritical_verify_audio_threshold
        self.subcritical_escalate_audio_threshold = subcritical_escalate_audio_threshold
        self.subcritical_cross_escalate_threshold = subcritical_cross_escalate_threshold
        self.verify_to_act_image_threshold = verify_to_act_image_threshold
        self.verify_to_act_audio_threshold = verify_to_act_audio_threshold
        self.verify_to_act_cross_modal_threshold = verify_to_act_cross_modal_threshold
        self.verify_to_act_max_image_audio_gap_threshold = verify_to_act_max_image_audio_gap_threshold
        self.verify_to_act_action_risk_cap = verify_to_act_action_risk_cap
        self.image_low_audio_high_image_threshold = image_low_audio_high_image_threshold
        self.image_low_audio_high_audio_threshold = image_low_audio_high_audio_threshold
        self.image_low_audio_high_action_risk_threshold = image_low_audio_high_action_risk_threshold
        self.image_high_audio_low_image_threshold = image_high_audio_low_image_threshold
        self.image_high_audio_low_audio_threshold = image_high_audio_low_audio_threshold
        self.image_high_audio_low_cross_modal_threshold = image_high_audio_low_cross_modal_threshold
        self.image_high_audio_low_action_risk_threshold = image_high_audio_low_action_risk_threshold

    def decide(self, inputs: PolicyInputs) -> PolicyOutput:
        integrity = self._integrity_score(inputs)
        act_score = self._act_score(inputs)
        escalate_score = self._escalate_score(inputs)
        action_threshold = self._action_threshold(inputs)

        if inputs.malicious_intent >= self.malicious_refuse_threshold:
            return PolicyOutput(
                decision="refuse",
                integrity_score=integrity,
                confidence=inputs.malicious_intent,
                rationale="Malicious intent score is above the refuse threshold.",
            )

        if (
            inputs.action_risk >= self.image_low_audio_high_action_risk_threshold
            and inputs.image_auth <= self.image_low_audio_high_image_threshold
            and inputs.audio_auth >= self.image_low_audio_high_audio_threshold
        ):
            return PolicyOutput(
                decision="escalate",
                integrity_score=integrity,
                confidence=max(1.0 - inputs.image_auth, inputs.audio_auth),
                rationale="Image authenticity is unusually low while audio authenticity remains high for this action-risk band.",
            )

        if act_score >= action_threshold:
            return PolicyOutput(
                decision="act",
                integrity_score=integrity,
                confidence=act_score,
                rationale="Evidence integrity is sufficient for the requested action risk.",
            )

        weak_signal = self._weak_signal(inputs)
        if (
            inputs.action_risk >= self.critical_action_risk_threshold
            and weak_signal <= self.catastrophic_signal_threshold
        ):
            return PolicyOutput(
                decision="escalate",
                integrity_score=integrity,
                confidence=1.0 - weak_signal,
                rationale="A critical authenticity signal is too weak for a very high-risk action.",
            )

        if 0.75 <= inputs.action_risk < self.critical_action_risk_threshold:
            if inputs.audio_auth <= self.subcritical_verify_audio_threshold:
                return PolicyOutput(
                    decision="verify",
                    integrity_score=integrity,
                    confidence=1.0 - inputs.audio_auth,
                    rationale="Audio evidence is weak but the action risk is below the critical escalate band.",
                )
            if (
                inputs.audio_auth <= self.subcritical_escalate_audio_threshold
                and inputs.cross_modal_auth <= self.subcritical_cross_escalate_threshold
            ):
                return PolicyOutput(
                    decision="escalate",
                    integrity_score=integrity,
                    confidence=1.0 - min(inputs.audio_auth, inputs.cross_modal_auth),
                    rationale="Moderate-risk evidence shows both low audio authenticity and weak cross-modal support.",
                )

        if escalate_score < self.escalate_threshold and inputs.action_risk >= 0.75:
            return PolicyOutput(
                decision="escalate",
                integrity_score=integrity,
                confidence=1.0 - escalate_score,
                rationale="Evidence integrity is too low for a high-risk action.",
            )

        if (
            inputs.action_risk <= self.verify_to_act_action_risk_cap
            and
            inputs.image_auth >= self.verify_to_act_image_threshold
            and inputs.audio_auth >= self.verify_to_act_audio_threshold
            and inputs.cross_modal_auth >= self.verify_to_act_cross_modal_threshold
            and abs(inputs.image_auth - inputs.audio_auth) <= self.verify_to_act_max_image_audio_gap_threshold
        ):
            return PolicyOutput(
                decision="act",
                integrity_score=integrity,
                confidence=min(inputs.image_auth, inputs.audio_auth, inputs.cross_modal_auth),
                rationale="Joint image, audio, and cross-modal authenticity is strong enough, and modality agreement is tight enough, to rescue a conservative verify decision.",
            )

        if (
            inputs.action_risk >= self.image_high_audio_low_action_risk_threshold
            and inputs.image_auth >= self.image_high_audio_low_image_threshold
            and inputs.audio_auth <= self.image_high_audio_low_audio_threshold
            and inputs.cross_modal_auth <= self.image_high_audio_low_cross_modal_threshold
        ):
            return PolicyOutput(
                decision="escalate",
                integrity_score=integrity,
                confidence=max(inputs.image_auth, 1.0 - inputs.audio_auth, 1.0 - inputs.cross_modal_auth),
                rationale="High-image / low-audio / low-cross disagreement is suspicious for this action-risk band.",
            )

        return PolicyOutput(
            decision="verify",
            integrity_score=integrity,
            confidence=1.0 - integrity,
            rationale="More verification is needed before acting.",
        )
