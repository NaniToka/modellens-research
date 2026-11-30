"""Distribution shift runner combining DriftMonitor and RobustnessEvaluator."""
import json
from pathlib import Path
from modellens.data.synthetic import SyntheticShortcutDataset
from modellens.models.linear import LogisticRegression
from modellens.robustness.distribution_shift import CovariateShiftSimulator
from modellens.robustness.drift_monitor import DriftMonitor
from modellens.robustness.evaluator import RobustnessEvaluator


def run_distribution_shift_benchmark():
    ds = SyntheticShortcutDataset(
        n_samples=300, train_spurious_corr=0.75, test_spurious_corr=0.75, random_seed=42
    ).load()
    clf = LogisticRegression(n_iter=100).fit(ds.X_train, ds.y_train)
    X_cov = CovariateShiftSimulator(shift_magnitude=1.5).transform(ds.X_test)
    drift = DriftMonitor(ds.feature_names).evaluate(ds.X_train, X_cov)
    prof = RobustnessEvaluator(clf, noise_levels=[0.0, 0.1, 0.25, 0.5]).evaluate(ds.X_test, ds.y_test)

    summary = {
        "drift_status": drift["overall_status"],
        "mean_psi": round(drift["mean_psi"], 4),
        "critical_features": drift["critical_features"],
        "noise_accuracies": [round(a, 4) for a in prof.accuracies],
        "noise_eces": [round(e, 4) for e in prof.eces],
    }
    out = Path("results/metrics/distribution_shift_live.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_distribution_shift_benchmark(), indent=2))
