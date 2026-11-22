"""Benchmark runner comparing baseline detectors D1 through D7."""
import json
from pathlib import Path
from modellens.data.shortcut_benchmark import generate_shortcut_benchmark
from modellens.models.linear import LogisticRegression
from modellens.explainability.shap_explainer import LinearSHAPExplainer
from modellens.robustness.anomaly import MahalanobisAnomalyScorer
from modellens.reliability.features import ReliabilityFeatureExtractor
from modellens.reliability.detector import SecondaryReliabilityClassifier
from modellens.reliability.baselines import (
    score_detector_d1, score_detector_d2, score_detector_d3,
    score_detector_d4, score_detector_d5, score_detector_d6, score_detector_d7
)
from modellens.evaluation.error_detection_metrics import evaluate_error_detector

def run_reliability_benchmark():
    print("Running Reliability Detection Benchmark (D1 - D7)...")
    ds = generate_shortcut_benchmark(n_samples=400, random_seed=42)
    
    # 1. Base model
    base_model = LogisticRegression(n_iter=100).fit(ds.X_train, ds.y_train)
    explainer = LinearSHAPExplainer(base_model, ds.X_train)
    anomaly_scorer = MahalanobisAnomalyScorer().fit(ds.X_train)

    feature_extractor = ReliabilityFeatureExtractor(base_model, explainer, anomaly_scorer)
    
    # 2. Extract features for calib and test
    Z_calib = feature_extractor.extract_dataset(ds.X_calib)
    Z_test = feature_extractor.extract_dataset(ds.X_test)

    # Base predictions and errors
    preds_calib = base_model.predict(ds.X_calib)
    errs_calib = [1 if p != y else 0 for p, y in zip(preds_calib, ds.y_calib)]

    preds_test = base_model.predict(ds.X_test)
    probs_test = base_model.predict_proba(ds.X_test)
    errs_test = [1 if p != y else 0 for p, y in zip(preds_test, ds.y_test)]

    # 3. Fit meta-detector D7
    meta_clf = SecondaryReliabilityClassifier(n_iter=120).fit(Z_calib, errs_calib)

    # 4. Score all detectors
    instabilities_test = [row[3] for row in Z_test]
    anomalies_test = [row[4] for row in Z_test]

    scores = {
        "D1_confidence": score_detector_d1(probs_test),
        "D2_entropy": score_detector_d2(probs_test),
        "D3_anomaly": score_detector_d3(anomalies_test),
        "D4_instability": score_detector_d4(instabilities_test),
        "D5_conf_entropy": score_detector_d5(probs_test),
        "D6_conf_instability": score_detector_d6(probs_test, instabilities_test),
        "D7_combined_meta": score_detector_d7(meta_clf, Z_test)
    }

    report = {}
    for name, s_vec in scores.items():
        m = evaluate_error_detector(errs_test, s_vec)
        report[name] = {"auroc": m.auroc, "auprc": m.auprc, "brier": m.brier}
        print(f"[{name}] AUROC: {m.auroc:.3f} | AUPRC: {m.auprc:.3f}")

    out_file = Path("results/tables/reliability_detection.csv")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        f.write("detector,auroc,auprc,brier\n")
        for k, v in report.items():
            f.write(f"{k},{v['auroc']:.4f},{v['auprc']:.4f},{v['brier']:.4f}\n")
    print("Saved benchmark report to", out_file)

if __name__ == "__main__":
    run_reliability_benchmark()
