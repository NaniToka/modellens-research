"""Ablation runner isolating feature subset contributions A through E."""
import json
from pathlib import Path
from modellens.data.synthetic import SyntheticShortcutDataset
from modellens.models.linear import LogisticRegression
from modellens.explainability.shap_explainer import LinearSHAPExplainer
from modellens.robustness.anomaly import MahalanobisAnomalyScorer
from modellens.reliability.features import ReliabilityFeatureExtractor
from modellens.reliability.ablation import run_reliability_ablation


def run_ablation_benchmark():
    ds = SyntheticShortcutDataset(n_samples=350, train_spurious_corr=0.75, test_spurious_corr=-0.45, random_seed=42).load()
    clf = LogisticRegression(n_iter=100).fit(ds.X_train, ds.y_train)
    exp = LinearSHAPExplainer(clf, ds.X_train[:40])
    anom = MahalanobisAnomalyScorer().fit(ds.X_train)
    ext = ReliabilityFeatureExtractor(clf, exp, anom)

    Z_calib = ext.extract_dataset(ds.X_calib)
    Z_test = ext.extract_dataset(ds.X_test)
    err_calib = [1 if p != y else 0 for p, y in zip(clf.predict(ds.X_calib), ds.y_calib)]
    err_test = [1 if p != y else 0 for p, y in zip(clf.predict(ds.X_test), ds.y_test)]

    ablation_res = run_reliability_ablation(Z_calib, err_calib, Z_test, err_test)
    out = Path("results/metrics/ablation_live.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ablation_res, indent=2), encoding="utf-8")
    return ablation_res


if __name__ == "__main__":
    print(json.dumps(run_ablation_benchmark(), indent=2))
