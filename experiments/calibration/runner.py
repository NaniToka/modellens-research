"""Calibration runner benchmarking Uncalibrated vs Platt vs Isotonic vs Temperature Scaling."""
import json
from pathlib import Path
from modellens.data.synthetic import SyntheticShortcutDataset
from modellens.models.neural.mlp import MLPClassifier
from modellens.calibration.metrics import expected_calibration_error, brier_score, negative_log_likelihood
from modellens.calibration.platt import PlattScaler
from modellens.calibration.isotonic import IsotonicCalibrator
from modellens.calibration.temperature import TemperatureScaler


def run_calibration_benchmark():
    ds = SyntheticShortcutDataset(n_samples=600, train_spurious_corr=0.75, test_spurious_corr=0.75, random_seed=42).load()
    mlp = MLPClassifier(hidden_dim=16, n_epochs=60, optimizer="adam").fit(ds.X_train, ds.y_train)

    calib_probs = [p[1] for p in mlp.predict_proba(ds.X_calib)]
    calib_logits = mlp.predict_logits(ds.X_calib)
    test_probs = [p[1] for p in mlp.predict_proba(ds.X_test)]
    test_logits = mlp.predict_logits(ds.X_test)

    platt = PlattScaler(lr=0.05, n_iter=200).fit(calib_logits, ds.y_calib)
    iso = IsotonicCalibrator().fit(calib_probs, ds.y_calib)
    temp = TemperatureScaler().fit(calib_logits, ds.y_calib)

    variants = {
        "uncalibrated": test_probs,
        "platt_scaling": platt.predict_proba(test_logits),
        "isotonic_regression": iso.predict_proba(test_probs),
        "temperature_scaling": temp.predict_proba(test_logits),
    }

    report = {}
    for name, probs in variants.items():
        report[name] = {
            "ece": round(expected_calibration_error(ds.y_test, probs), 4),
            "brier": round(brier_score(ds.y_test, probs), 4),
            "nll": round(negative_log_likelihood(ds.y_test, probs), 4),
        }

    out = Path("results/metrics/calibration_live.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_calibration_benchmark(), indent=2))
