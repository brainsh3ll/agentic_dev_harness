"""Heuristic rule layer for C2 detection.

Operates purely on pre-extracted connection features. No network I/O.
Each rule returns a (fired: bool, weight: float, reason: str) tuple via
the HeuristicResult container produced by `evaluate`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Mapping

# Feature keys expected from upstream extractor.
FEATURE_KEYS = (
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

# Tunable thresholds (defensive, conservative).
TH_PERIODICITY = 0.85
TH_JITTER_LOW = 0.15
TH_JA3_RARE = 0.9
TH_ASYMMETRY_LOW = 0.2     # inbound/outbound ratio: very asymmetric outbound-heavy
TH_ENTROPY_DGA = 4.0       # Shannon entropy of dst label
TH_CONN_PER_HOUR = 6.0     # repeated callbacks

# Per-rule contribution to heuristic score (0..1 after clamp).
W_KNOWN_BAD = 1.0
W_BEACON = 0.45
W_JA3_ASYM = 0.35
W_DGA = 0.30


@dataclass
class RuleHit:
    name: str
    weight: float
    reason: str
    hard: bool = False


@dataclass
class HeuristicResult:
    score: float                       # 0..1 aggregated heuristic score
    hard_override: bool                # if True, fusion layer must escalate band
    hits: List[RuleHit] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": self.score,
            "hard_override": self.hard_override,
            "hits": [asdict(h) for h in self.hits],
        }


def _get(features: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    v = features.get(key, default)
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _rule_known_bad(f: Mapping[str, Any]) -> RuleHit | None:
    if int(_get(f, "is_known_bad_indicator", 0)) == 1:
        return RuleHit(
            name="known_bad_indicator",
            weight=W_KNOWN_BAD,
            reason="Destination present on threat-intel blocklist.",
            hard=True,
        )
    return None


def _rule_periodic_beacon(f: Mapping[str, Any]) -> RuleHit | None:
    reg = _get(f, "beacon_interval_regularity")
    jit = _get(f, "jitter_ratio", 1.0)
    cph = _get(f, "conn_count_per_hour")
    if reg >= TH_PERIODICITY and jit <= TH_JITTER_LOW and cph >= TH_CONN_PER_HOUR:
        return RuleHit(
            name="periodic_low_jitter_beacon",
            weight=W_BEACON,
            reason=(
                f"High periodicity ({reg:.2f}) with low jitter ({jit:.2f}) "
                f"and {cph:.1f} conns/hr suggests scripted callbacks."
            ),
        )
    return None


def _rule_rare_ja3_asymmetric(f: Mapping[str, Any]) -> RuleHit | None:
    ja3r = _get(f, "tls_ja3_rarity")
    ratio = _get(f, "bytes_in_out_ratio", 1.0)
    if ja3r >= TH_JA3_RARE and ratio <= TH_ASYMMETRY_LOW:
        return RuleHit(
            name="rare_ja3_asymmetric_bytes",
            weight=W_JA3_ASYM,
            reason=(
                f"Rare JA3 fingerprint (rarity={ja3r:.2f}) combined with "
                f"outbound-heavy byte ratio ({ratio:.2f})."
            ),
        )
    return None


def _rule_dga_entropy(f: Mapping[str, Any]) -> RuleHit | None:
    ent = _get(f, "dst_entropy")
    if ent >= TH_ENTROPY_DGA:
        return RuleHit(
            name="high_dst_entropy_dga",
            weight=W_DGA,
            reason=f"Destination string entropy {ent:.2f} consistent with DGA.",
        )
    return None


_RULES = (
    _rule_known_bad,
    _rule_periodic_beacon,
    _rule_rare_ja3_asymmetric,
    _rule_dga_entropy,
)


def evaluate(features: Mapping[str, Any]) -> HeuristicResult:
    """Run all heuristics over a single feature record."""
    if not isinstance(features, Mapping):
        raise TypeError("features must be a mapping of feature_name -> value")

    hits: List[RuleHit] = []
    hard = False
    agg = 0.0
    for rule in _RULES:
        hit = rule(features)
        if hit is None:
            continue
        hits.append(hit)
        if hit.hard:
            hard = True
        agg += hit.weight

    # Saturate to [0, 1].
    score = 1.0 if agg >= 1.0 else (0.0 if agg < 0.0 else agg)
    return HeuristicResult(score=score, hard_override=hard, hits=hits)


def batch_evaluate(rows: List[Mapping[str, Any]]) -> List[HeuristicResult]:
    return [evaluate(r) for r in rows]


__all__ = [
    "FEATURE_KEYS",
    "RuleHit",
    "HeuristicResult",
    "evaluate",
    "batch_evaluate",
]
