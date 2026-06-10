"""Tests for the multi-model C2 detection engine.

These tests exercise the public surface of the package:
- heuristic rule layer
- ML classifier (calibrated probabilities, AUC threshold)
- fusion engine (bands, explanations, hard-override behavior)

No network I/O; all data is synthetic feature vectors.
"""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score, precision_recall_curve

from c2_detector.heuristics import HeuristicRuleSet, FEATURE_KEYS
from c2_detector.ml_model import C2Classifier
from c2_detector.engine import C2DetectionEngine, Explanation
from c2_detector.synthetic import make_synthetic_dataset


RNG_SEED = 1337


def _benign_periodic_service():
    # NTP-like: very periodic, but tiny bytes, symmetric, common JA3, no DGA, not flagged.
    return {
        "beacon_interval_regularity": 0.97,
        "bytes_out_per_conn": 90.0,
        "bytes_in_out_ratio": 1.0,
        "conn_count_per_hour": 60.0,
        "unique_dst_ports": 1,
        "jitter_ratio": 0.05,
        "dst_entropy": 2.1,
        "tls_ja3_rarity": 0.05,
        "is_known_bad_indicator": 0,
    }


def _classic_c2_beacon():
    return {
        "beacon_interval_regularity": 0.95,
        "bytes_out_per_conn": 2200.0,
        "bytes_in_out_ratio": 0.08,
        "conn_count_per_hour": 30.0,
        "unique_dst_ports": 1,
        "jitter_ratio": 0.04,
        "dst_entropy": 4.6,
        "tls_ja3_rarity": 0.92,
        "is_known_bad_indicator": 0,
    }


def _known_bad_low_signal():
    # Low ML signal but blocklisted indicator must escalate.
    return {
        "beacon_interval_regularity": 0.1,
        "bytes_out_per_conn": 500.0,
        "bytes_in_out_ratio": 1.2,
        "conn_count_per_hour": 2.0,
        "unique_dst_ports": 2,
        "jitter_ratio": 0.6,
        "dst_entropy": 2.8,
        "tls_ja3_rarity": 0.2,
        "is_known_bad_indicator": 1,
    }


@pytest.fixture(scope="module")
def trained_engine():
    X_train, y_train, X_test, y_test = make_synthetic_dataset(
        n_train=2000, n_test=600, seed=RNG_SEED
    )
    clf = C2Classifier(random_state=RNG_SEED).fit(X_train, y_train)
    engine = C2DetectionEngine(classifier=clf, rules=HeuristicRuleSet())
    return engine, X_test, y_test


def test_feature_keys_match_schema():
    expected = {
        "beacon_interval_regularity",
        "bytes_out_per_conn",
        "bytes_in_out_ratio",
        "conn_count_per_hour",
        "unique_dst_ports",
        "jitter_ratio",
        "dst_entropy",
        "tls_ja3_rarity",
        "is_known_bad_indicator",
    }
    assert set(FEATURE_KEYS) == expected


def test_classifier_outputs_calibrated_probabilities(trained_engine):
    engine, X_test, _ = trained_engine
    proba = engine.classifier.predict_proba(X_test)
    assert proba.shape == (len(X_test), 2)
    row_sums = proba.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-6)
    assert np.all(proba >= 0.0) and np.all(proba <= 1.0)


def test_classifier_meets_roc_auc_threshold(trained_engine):
    engine, X_test, y_test = trained_engine
    proba_pos = engine.classifier.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba_pos)
    assert auc >= 0.85, f"ROC-AUC {auc:.3f} below 0.85 threshold"


def test_recall_at_precision_threshold(trained_engine):
    engine, X_test, y_test = trained_engine
    proba_pos = engine.classifier.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(y_test, proba_pos)
    # Max recall achieved at any operating point with precision >= 0.9
    mask = precision >= 0.9
    achievable_recall = recall[mask].max() if mask.any() else 0.0
    assert achievable_recall >= 0.6, (
        f"Recall@P>=0.9 was {achievable_recall:.2f}, need >= 0.60"
    )


def test_known_bad_indicator_forces_high_band(trained_engine):
    engine, _, _ = trained_engine
    result = engine.predict(_known_bad_low_signal())
    assert isinstance(result.explanation, Explanation)
    assert result.band == "high"
    assert result.explanation.hard_override is True
    assert "known_bad_indicator" in result.explanation.rules_fired


def test_benign_periodic_service_not_high(trained_engine):
    engine, _, _ = trained_engine
    result = engine.predict(_benign_periodic_service())
    assert result.band != "high", (
        f"Benign NTP-like service escalated to HIGH (score={result.risk_score:.3f}, "
        f"rules={result.explanation.rules_fired})"
    )


def test_classic_c2_beacon_is_high_or_medium(trained_engine):
    engine, _, _ = trained_engine
    result = engine.predict(_classic_c2_beacon())
    assert result.band in {"high", "medium"}
    assert result.explanation.ml_probability >= 0.5
    assert len(result.explanation.rules_fired) >= 1


def test_every_prediction_returns_explanation(trained_engine):
    engine, X_test, _ = trained_engine
    # Convert a slice of array rows back into feature dicts.
    for row in X_test[:25]:
        feats = dict(zip(FEATURE_KEYS, row.tolist()))
        result = engine.predict(feats)
        assert result.explanation is not None
        assert 0.0 <= result.risk_score <= 1.0
        assert result.band in {"low", "medium", "high"}
        assert 0.0 <= result.explanation.ml_probability <= 1.0
        assert isinstance(result.explanation.rules_fired, list)
        assert isinstance(result.explanation.heuristic_score, float)


def test_explanation_is_serializable(trained_engine):
    engine, _, _ = trained_engine
    result = engine.predict(_classic_c2_beacon())
    d = result.to_dict()
    assert "risk_score" in d and "band" in d and "explanation" in d
    assert "rules_fired" in d["explanation"]
    assert "ml_probability" in d["explanation"]


def test_batch_predict_consistency(trained_engine):
    engine, _, _ = trained_engine
    samples = [_benign_periodic_service(), _classic_c2_beacon(), _known_bad_low_signal()]
    batch = engine.predict_batch(samples)
    assert len(batch) == 3
    bands = [r.band for r in batch]
    assert bands[0] != "high"
    assert bands[2] == "high"
