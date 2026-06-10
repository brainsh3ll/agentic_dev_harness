"""
eval/harness.py

Independent evaluation of the GENERATED capability against the spec's
quantitative requirements. This is the dev environment grading its own output:
the build's acceptance tests check behavior; this harness checks the ML quality
bar (ROC-AUC, recall at high precision) on a held-out split, and enforces a CI
gate. Run after devenv/build.py has populated the workspace.

Run:  python -m eval.harness
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT / "workspace"

# Verify the generated capability exists before attempting imports.
if not (WORKSPACE / "c2_detector").exists():
    print("Error: generated capability not found at", WORKSPACE / "c2_detector")
    print("Run: python -m devenv.build")
    sys.exit(1)

sys.path.insert(0, str(WORKSPACE))   # import the generated capability
sys.path.insert(0, str(ROOT))

SPEC = json.loads((ROOT / "spec" / "build_spec.json").read_text())


def _recall_at_precision(y, p, target_p):
    # precision_recall_curve returns precision/recall of equal length (n_thresholds+1).
    prec, rec, _ = precision_recall_curve(y, p)
    mask = prec >= target_p
    return float(rec[mask].max()) if mask.any() else 0.0


def evaluate():
    try:
        from c2_detector.ml_model import C2Classifier
        from c2_detector.synth_data import make_dataset
    except ImportError as e:
        print(f"Error importing generated capability: {e}")
        print(f"Workspace path: {WORKSPACE}")
        print(f"Package path: {WORKSPACE / 'c2_detector'}")
        if (WORKSPACE / "c2_detector").exists():
            import os
            print(f"Package contents: {os.listdir(WORKSPACE / 'c2_detector')}")
        raise

    X, y = make_dataset(n=6000, seed=11)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=3, stratify=y)

    clf = C2Classifier().fit(Xtr, ytr)
    p = clf.proba_batch(Xte)

    auc = roc_auc_score(yte, p)
    rec_at_p90 = _recall_at_precision(yte, p, 0.9)

    req_auc = SPEC["ml_requirements"]["min_roc_auc"]
    req_rec = SPEC["ml_requirements"]["min_recall_at_precision_0_9"]

    print("=== Generated capability: ML quality eval (held-out 30%) ===")
    print(f"ROC-AUC                    : {auc:.3f}   (spec >= {req_auc})")
    print(f"Recall @ precision>=0.90   : {rec_at_p90:.3f}   (spec >= {req_rec})")

    # End-to-end engine smoke check on named examples
    from c2_detector.engine import C2DetectionEngine
    from c2_detector.synth_data import example_records
    eng = C2DetectionEngine().train(n=4000, seed=7)
    print("\n=== End-to-end engine on named cases ===")
    for name, rec in example_records().items():
        d = eng.predict(rec)
        print(f"  {name:<16} band={d.band:<7} risk={d.risk_score:<5} ml={d.ml_probability:<5} "
              f"hard={d.hard_rule_fired}")

    metrics = {"roc_auc": auc, "recall_at_p90": rec_at_p90,
               "auc_pass": auc >= req_auc, "recall_pass": rec_at_p90 >= req_rec}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "eval_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    m = evaluate()
    assert m["auc_pass"], f"FAIL: ROC-AUC below spec"
    assert m["recall_pass"], f"FAIL: recall@p0.9 below spec"
    print("\nCI gate: PASS")
