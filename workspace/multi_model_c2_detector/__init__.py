"""multi_model_c2_detector

Defensive C2 beaconing detection engine. Operates on pre-extracted connection
features only. Combines a heuristic rule layer with a calibrated scikit-learn
classifier and fuses the signals into a single risk score and band.

No network I/O, no traffic generation, no evasion logic.
"""

from .features import FEATURE_NAMES, FeatureRecord, validate_features, to_vector
from .heuristics import HeuristicLayer, HeuristicResult
from .ml_model import C2Classifier
from .engine import C2DetectionEngine, Explanation, Prediction, RiskBand
from .synthetic import generate_synthetic_dataset

__version__ = "0.1.0"

__all__ = [
    "FEATURE_NAMES",
    "FeatureRecord",
    "validate_features",
    "to_vector",
    "HeuristicLayer",
    "HeuristicResult",
    "C2Classifier",
    "C2DetectionEngine",
    "Explanation",
    "Prediction",
    "RiskBand",
    "generate_synthetic_dataset",
    "__version__",
]
