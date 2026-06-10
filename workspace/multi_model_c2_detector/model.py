"""Calibrated supervised classifier for C2 beaconing detection.

Operates purely on pre-extracted connection features. No I/O, no network.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, precision_recall_curve
from sklearn.model_selection import train_test_split

FEATURE_NAMES: Tuple[str, ...] = (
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
class TrainReport:
    roc_auc: float
    recall_at_precision_0_9: float
    n_train: int
    n_test: int
    meets_auc: bool
    meets_recall: bool
    notes: List[str] = field(default_factory=list)


def features_to_vector(features: Dict[str, float]) -> np.ndarray:
    """Convert a feature dict to an ordered numeric vector."""
    vec = np.zeros(len(FEATURE_NAMES), dtype=float)
    for i, name in enumerate(FEATURE_NAMES):
        v = features.get(name, 0.0)
        try:
            vec[i] = float(v)
        except (TypeError, ValueError):
            vec[i] = 0.0
    return vec


def features_to_matrix(rows: Sequence[Dict[str, float]]) -> np.ndarray:
    return np.vstack([features_to_vector(r) for r in rows]) if rows else np.zeros((0, len(FEATURE_NAMES)))


def _recall_at_precision(y_true: np.ndarray, y_score: np.ndarray, target_precision: float) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.0
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    mask = precision >= target_precision
    if not np.any(mask):
        return 0.0
    return float(np.max(recall[mask]))


def synthesize_training_data(n_samples: int = 4000, seed: int = 1337) -> Tuple[np.ndarray, np.ndarray]:
    """Generate synthetic labeled feature vectors (no traffic, no payloads).

    The synthesis only produces *aggregate feature statistics* of hypothetical
    benign and malicious connection records. It does not emulate or replay
    any actual C2 protocol.
    """
    rng = np.random.default_rng(seed)
    n_pos = n_samples // 2
    n_neg = n_samples - n_pos

    # Benign: irregular timing, balanced bytes, common JA3, low entropy domains.
    benign = np.column_stack([
        np.clip(rng.beta(2, 5, n_neg), 0, 1),                  # beacon_interval_regularity
        rng.lognormal(6.0, 1.2, n_neg),                         # bytes_out_per_conn
        np.clip(rng.normal(2.5, 1.5, n_neg), 0.05, 50.0),       # bytes_in_out_ratio (inbound heavy ok)
        np.clip(rng.normal(4, 3, n_neg), 0, 60),                # conn_count_per_hour
        rng.integers(1, 4, n_neg).astype(float),                # unique_dst_ports
        np.clip(rng.beta(5, 2, n_neg), 0, 1),                   # jitter_ratio (high jitter)
        np.clip(rng.normal(3.0, 0.8, n_neg), 0.5, 6.5),         # dst_entropy
        np.clip(rng.beta(2, 8, n_neg), 0, 1),                   # tls_ja3_rarity (common)
        np.zeros(n_neg),                                        # known bad
    ])

    # Add a few benign periodic services (NTP-like): regular but otherwise clean.
    n_periodic_benign = max(1, n_neg // 20)
    idx = rng.choice(n_neg, size=n_periodic_benign, replace=False)
    benign[idx, 0] = np.clip(rng.normal(0.95, 0.02, n_periodic_benign), 0.85, 1.0)
    benign[idx, 5] = np.clip(rng.normal(0.05, 0.02, n_periodic_benign), 0.0, 0.15)
    benign[idx, 2] = np.clip(rng.normal(1.0, 0.2, n_periodic_benign), 0.5, 2.0)
    benign[idx, 6] = np.clip(rng.normal(2.5, 0.3, n_periodic_benign), 1.5, 3.5)
    benign[idx, 7] = np.clip(rng.beta(2, 15, n_periodic_benign), 0, 0.2)

    # Malicious: periodic, low jitter, asymmetric bytes (out >> in), rare JA3, high entropy.
    malicious = np.column_stack([
        np.clip(rng.beta(8, 2, n_pos), 0, 1),                   # high periodicity
        rng.lognormal(4.5, 1.0, n_pos),                         # smaller outbound per conn
        np.clip(rng.beta(2, 8, n_pos) * 1.0, 0.01, 1.0),        # ratio < 1 (asymmetric)
        np.clip(rng.normal(20, 8, n_pos), 1, 200),              # frequent
        rng.integers(1, 6, n_pos).astype(float),
        np.clip(rng.beta(2, 8, n_pos), 0, 1),                   # low jitter
        np.clip(rng.normal(4.8, 0.7, n_pos), 2.5, 7.0),         # higher entropy
        np.clip(rng.beta(8, 2, n_pos), 0, 1),                   # rare JA3
        rng.binomial(1, 0.25, n_pos).astype(float),             # some known bad
    ])

    X = np.vstack([benign, malicious])
    y = np.concatenate([np.zeros(n_neg, dtype=int), np.ones(n_pos, dtype=int)])
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


class C2Classifier:
    """Calibrated gradient-boosted classifier producing P(C2)."""

    def __init__(self, random_state: int = 1337):
        self.random_state = random_state
        self.model: Optional[CalibratedClassifierCV] = None
        self.report: Optional[TrainReport] = None

    def fit(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        test_size: float = 0.25,
    ) -> TrainReport:
        if X is None or y is None:
            X, y = synthesize_training_data(seed=self.random_state)

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )

        base = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.08,
            random_state=self.random_state,
        )
        calibrated = CalibratedClassifierCV(base, method="isotonic", cv=4)
        calibrated.fit(X_tr, y_tr)
        self.model = calibrated

        proba = calibrated.predict_proba(X_te)[:, 1]
        auc = float(roc_auc_score(y_te, proba))
        rec = _recall_at_precision(y_te, proba, 0.9)

        report = TrainReport(
            roc_auc=auc,
            recall_at_precision_0_9=rec,
            n_train=len(y_tr),
            n_test=len(y_te),
            meets_auc=auc >= 0.85,
            meets_recall=rec >= 0.6,
        )
        if not report.meets_auc:
            report.notes.append(f"ROC-AUC {auc:.3f} below 0.85 target")
        if not report.meets_recall:
            report.notes.append(f"Recall@P>=0.9 = {rec:.3f} below 0.6 target")
        self.report = report
        return report

    def _ensure_fitted(self) -> None:
        if self.model is None:
            self.fit()

    def predict_proba(self, features: Dict[str, float]) -> float:
        self._ensure_fitted()
        vec = features_to_vector(features).reshape(1, -1)
        assert self.model is not None
        return float(self.model.predict_proba(vec)[0, 1])

    def predict_proba_batch(self, rows: Sequence[Dict[str, float]]) -> np.ndarray:
        self._ensure_fitted()
        X = features_to_matrix(rows)
        assert self.model is not None
        if len(X) == 0:
            return np.zeros(0)
        return self.model.predict_proba(X)[:, 1]
