"""Fusion engine: heuristics + ML classifier -> calibrated risk score and band.

Defensive-only: consumes pre-extracted connection features. No network I/O.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .heuristics import HeuristicLayer, HeuristicResult
from .ml_model import C2MLModel


FEATURE_ORDER: Tuple[str, ...] = (
    "beacon_interval_regularity",
    "bytes_out_per_conn",
    "bytes_in_out_ratio",
    "conn_count_per_hour",
    "unique_dst_ports",
    "jitter_ratio",
    "dst_entropy",
    "tls_ja3_rarity",
    "is_known_bad_indicator",
)


@dataclass
class Explanation:
    fired_rules: List[str]
    heuristic_score: float
    heuristic_severity: str
    ml_probability: float
    fused_score: float
    band: str
    hard_override: bool
    rule_details: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Prediction:
    risk: float
    band: str
    explanation: Explanation

    def to_dict(self) -> Dict[str, Any]:
        return {"risk": self.risk, "band": self.band, "explanation": self.explanation.to_dict()}


class C2DetectionEngine:
    """Combine a heuristic layer with a calibrated ML classifier.

    Fusion rule:
      fused = max(heuristic_score, ml_prob) * 0.5 + (heuristic_score + ml_prob) / 2 * 0.5
      (i.e. weighted average favouring agreement, but a strong single signal still surfaces)
    Hard override: is_known_bad_indicator == 1 forces band = HIGH regardless of model.
    """

    LOW_THRESHOLD = 0.35
    HIGH_THRESHOLD = 0.70

    def __init__(
        self,
        ml_model: Optional[C2MLModel] = None,
        heuristics: Optional[HeuristicLayer] = None,
        ml_weight: float = 0.55,
        heuristic_weight: float = 0.45,
    ) -> None:
        self.ml_model = ml_model if ml_model is not None else C2MLModel()
        self.heuristics = heuristics if heuristics is not None else HeuristicLayer()
        total = ml_weight + heuristic_weight
        if total <= 0:
            raise ValueError("weights must sum to > 0")
        self.ml_weight = ml_weight / total
        self.heuristic_weight = heuristic_weight / total

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _vectorize(features: Mapping[str, Any]) -> np.ndarray:
        row = []
        for name in FEATURE_ORDER:
            if name not in features:
                raise KeyError(f"missing feature: {name}")
            row.append(float(features[name]))
        return np.asarray(row, dtype=float).reshape(1, -1)

    def _band(self, score: float) -> str:
        if score >= self.HIGH_THRESHOLD:
            return "high"
        if score >= self.LOW_THRESHOLD:
            return "medium"
        return "low"

    # ------------------------------------------------------------------ fit
    def fit(self, X: Sequence[Mapping[str, Any]], y: Sequence[int]) -> Dict[str, float]:
        matrix = np.vstack([self._vectorize(f) for f in X])
        return self.ml_model.fit(matrix, np.asarray(y, dtype=int), feature_names=FEATURE_ORDER)

    def is_trained(self) -> bool:
        return self.ml_model.is_trained()

    # ------------------------------------------------------------------ predict
    def predict(self, features: Mapping[str, Any]) -> Prediction:
        hres: HeuristicResult = self.heuristics.evaluate(features)

        if self.ml_model.is_trained():
            vec = self._vectorize(features)
            ml_prob = float(self.ml_model.predict_proba(vec)[0, 1])
        else:
            ml_prob = hres.score  # graceful degradation

        fused = self.heuristic_weight * hres.score + self.ml_weight * ml_prob
        # boost when both agree strongly
        agreement_bonus = min(hres.score, ml_prob) * 0.15
        fused = min(1.0, fused + agreement_bonus)

        band = self._band(fused)
        notes: List[str] = []
        hard_override = False
        if hres.hard_match:
            band = "high"
            hard_override = True
            fused = max(fused, 0.95)
            notes.append("hard heuristic override: known-bad indicator matched")

        explanation = Explanation(
            fired_rules=list(hres.fired_rules),
            heuristic_score=hres.score,
            heuristic_severity=hres.severity,
            ml_probability=ml_prob,
            fused_score=fused,
            band=band,
            hard_override=hard_override,
            rule_details=dict(hres.rule_details),
            notes=notes,
        )
        return Prediction(risk=fused, band=band, explanation=explanation)

    def predict_batch(self, rows: Sequence[Mapping[str, Any]]) -> List[Prediction]:
        return [self.predict(r) for r in rows]
