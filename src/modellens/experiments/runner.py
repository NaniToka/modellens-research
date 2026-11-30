"""Master experiment runner coordinating benchmark suites, telemetry ledger, and executive reports."""
from pathlib import Path
from ..data.synthetic import SyntheticShortcutDataset
from ..models import create_model
from ..calibration.metrics import expected_calibration_error, brier_score
from ..uncertainty.conformal import SplitConformalClassifier
from ..telemetry.ledger import ExperimentLedger
from ..reporting.trust_score import TrustworthinessScorer
from ..reporting.model_card import ModelCardGenerator


class MasterExperimentRunner:
    """Executes end-to-end comparative benchmarks across ModelLens modules."""

    def __init__(self, output_dir: str = "results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ledger = ExperimentLedger(str(self.output_dir / "metrics" / "experiment_ledger.jsonl"))

    def run_all(self, log_telemetry: bool = False):
        print("=== ModelLens v2.0.0 Master Experiment Execution ===")
        ds_iid = SyntheticShortcutDataset(n_samples=400, train_spurious_corr=0.80, test_spurious_corr=0.80, random_seed=42).load()
        ds_rev = SyntheticShortcutDataset(n_samples=400, train_spurious_corr=0.80, test_spurious_corr=-0.80, random_seed=42).load()

        models = [
            ("Logistic Regression", "logistic_regression", {"n_iter": 120}),
            ("Random Forest", "random_forest", {"n_estimators": 10, "max_depth": 5}),
            ("Gradient Boosting", "gradient_boosting", {"n_estimators": 12, "max_depth": 3}),
            ("MLP Neural Net", "mlp", {"hidden_dim": 16, "n_epochs": 45, "optimizer": "adam"}),
        ]

        summary = []
        scorer = TrustworthinessScorer()
        for label, key, params in models:
            clf = create_model(key, hyperparameters=params, random_seed=42)
            clf.fit(ds_iid.X_train, ds_iid.y_train)
            probs_iid = [p[1] for p in clf.predict_proba(ds_iid.X_test)]
            preds_iid = clf.predict(ds_iid.X_test)
            acc_iid = sum(p == y for p, y in zip(preds_iid, ds_iid.y_test)) / len(ds_iid.y_test)

            preds_rev = clf.predict(ds_rev.X_test)
            acc_rev = sum(p == y for p, y in zip(preds_rev, ds_rev.y_test)) / len(ds_rev.y_test)

            ece = expected_calibration_error(ds_iid.y_test, probs_iid)
            brier = brier_score(ds_iid.y_test, probs_iid)
            cp = SplitConformalClassifier(clf, alpha=0.10).calibrate(ds_iid.X_calib, ds_iid.y_calib)
            cp_cov = cp.evaluate(ds_iid.X_test, ds_iid.y_test).empirical_coverage

            card = scorer.score(acc_iid, ece, 0.88, acc_rev / max(0.01, acc_iid), 0.785)
            row = {
                "model": label,
                "accuracy_iid": acc_iid,
                "accuracy_reversal": acc_rev,
                "ece": ece,
                "brier": brier,
                "conformal_coverage": cp_cov,
                "trust_score": card.overall_score,
                "grade": card.grade,
            }
            summary.append(row)
            if log_telemetry:
                self.ledger.log_run("master_benchmark", label, row)
            print(f"[{label}] IID Acc: {acc_iid:.3f} | Rev Acc: {acc_rev:.3f} | ECE: {ece:.3f} | ConfCov: {cp_cov:.3f} | Trust: {card.overall_score} ({card.grade})")

        print("Master experiment completed successfully.")
        return summary
