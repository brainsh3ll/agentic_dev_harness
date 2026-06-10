"""Synthetic labeled feature generator for the multi-model C2 detector.

Produces pre-extracted CONNECTION FEATURES only. No packets are crafted,
emulated, or transmitted. Used purely to train and evaluate the defensive
classifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


FEATURE_NAMES: List[str] = [
    "beacon_interval_regularity",
    "bytes_out_per_conn",
    "bytes_in_out_ratio",
    "conn_count_per_hour",
    "unique_dst_ports",
    "jitter_ratio",
    "dst_entropy",
    "tls_ja3_rarity",
    "is_known_bad_indicator",
]


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    feature_names: List[str]

    def split(self, test_frac: float = 0.25, seed: int = 7) -> Tuple["Dataset", "Dataset"]:
        rng = np.random.default_rng(seed)
        idx = np.arange(len(self.y))
        rng.shuffle(idx)
        cut = int(len(idx) * (1.0 - test_frac))
        tr, te = idx[:cut], idx[cut:]
        return (
            Dataset(self.X[tr], self.y[tr], self.feature_names),
            Dataset(self.X[te], self.y[te], self.feature_names),
        )


def _sample_benign(n: int, rng: np.random.Generator) -> np.ndarray:
    # Mix of benign sub-populations: web browsing, periodic services (NTP-like),
    # bulk download, chatty messaging.
    rows = []
    for _ in range(n):
        kind = rng.choice(["web", "periodic_service", "bulk", "chat"], p=[0.45, 0.2, 0.15, 0.2])
        if kind == "web":
            row = [
                rng.uniform(0.0, 0.35),               # low periodicity
                rng.uniform(200, 4000),               # bytes out
                rng.uniform(2.0, 30.0),               # inbound heavy
                rng.uniform(1, 20),                   # conn/hr
                rng.integers(1, 4),                   # ports
                rng.uniform(0.3, 1.0),                # jitter high
                rng.uniform(2.0, 3.5),                # entropy (normal domains)
                rng.uniform(0.0, 0.3),                # common JA3
                0,
            ]
        elif kind == "periodic_service":
            # Benign periodic (NTP-like): periodic AND low jitter, but symmetric/
            # tiny payloads, no other signals. Must NOT be HIGH band.
            row = [
                rng.uniform(0.85, 1.0),               # very periodic
                rng.uniform(40, 120),                 # tiny payload
                rng.uniform(0.8, 1.4),                # roughly symmetric
                rng.uniform(40, 90),                  # frequent
                1,                                    # single port
                rng.uniform(0.0, 0.15),               # low jitter
                rng.uniform(2.0, 3.0),                # normal entropy
                rng.uniform(0.0, 0.2),                # common JA3
                0,
            ]
        elif kind == "bulk":
            row = [
                rng.uniform(0.0, 0.2),
                rng.uniform(5_000, 50_000),
                rng.uniform(5.0, 50.0),
                rng.uniform(1, 5),
                rng.integers(1, 3),
                rng.uniform(0.4, 1.0),
                rng.uniform(2.0, 3.2),
                rng.uniform(0.0, 0.3),
                0,
            ]
        else:  # chat
            row = [
                rng.uniform(0.2, 0.6),
                rng.uniform(100, 800),
                rng.uniform(0.7, 3.0),
                rng.uniform(10, 60),
                rng.integers(1, 3),
                rng.uniform(0.3, 0.9),
                rng.uniform(2.2, 3.4),
                rng.uniform(0.0, 0.35),
                0,
            ]
        rows.append(row)
    return np.asarray(rows, dtype=float)


def _sample_c2(n: int, rng: np.random.Generator) -> np.ndarray:
    rows = []
    for _ in range(n):
        kind = rng.choice(["beacon", "dga", "rare_ja3", "blocklist"], p=[0.4, 0.25, 0.2, 0.15])
        if kind == "beacon":
            row = [
                rng.uniform(0.85, 1.0),
                rng.uniform(150, 1500),
                rng.uniform(0.1, 0.9),                # asymmetric outbound
                rng.uniform(10, 120),
                rng.integers(1, 3),
                rng.uniform(0.0, 0.15),               # low jitter
                rng.uniform(2.8, 4.2),
                rng.uniform(0.4, 1.0),
                int(rng.random() < 0.1),
            ]
        elif kind == "dga":
            row = [
                rng.uniform(0.4, 0.95),
                rng.uniform(100, 2000),
                rng.uniform(0.1, 1.2),
                rng.uniform(5, 80),
                rng.integers(1, 4),
                rng.uniform(0.0, 0.5),
                rng.uniform(3.8, 4.8),                # high entropy
                rng.uniform(0.2, 1.0),
                int(rng.random() < 0.1),
            ]
        elif kind == "rare_ja3":
            row = [
                rng.uniform(0.3, 0.9),
                rng.uniform(200, 3000),
                rng.uniform(0.05, 0.7),               # asymmetric
                rng.uniform(5, 60),
                rng.integers(1, 3),
                rng.uniform(0.1, 0.6),
                rng.uniform(2.5, 4.0),
                rng.uniform(0.75, 1.0),               # very rare JA3
                int(rng.random() < 0.1),
            ]
        else:  # blocklist
            row = [
                rng.uniform(0.0, 1.0),
                rng.uniform(100, 5000),
                rng.uniform(0.05, 5.0),
                rng.uniform(1, 100),
                rng.integers(1, 6),
                rng.uniform(0.0, 1.0),
                rng.uniform(2.0, 4.8),
                rng.uniform(0.0, 1.0),
                1,
            ]
        rows.append(row)
    return np.asarray(rows, dtype=float)


def make_synthetic_dataset(n_samples: int = 6000, malicious_frac: float = 0.35, seed: int = 17) -> Dataset:
    rng = np.random.default_rng(seed)
    n_mal = int(n_samples * malicious_frac)
    n_ben = n_samples - n_mal
    Xb = _sample_benign(n_ben, rng)
    Xm = _sample_c2(n_mal, rng)
    X = np.vstack([Xb, Xm])
    y = np.concatenate([np.zeros(n_ben, dtype=int), np.ones(n_mal, dtype=int)])
    # shuffle
    idx = np.arange(len(y))
    rng.shuffle(idx)
    return Dataset(X[idx], y[idx], FEATURE_NAMES)


def features_from_dict(d: dict) -> np.ndarray:
    """Convert a feature dict (matching the spec schema) to a 1xN ndarray."""
    row = [float(d.get(name, 0.0)) for name in FEATURE_NAMES]
    return np.asarray(row, dtype=float).reshape(1, -1)
