"""Master experiment runner coordinating all benchmark phases."""
from pathlib import Path
from ..data.synthetic import SyntheticShortcutDataset
from ..models.linear import LogisticRegression
from ..models.trees import RandomForestClassifier
from ..models.neural.mlp import MLPClassifier
from ..calibration.metrics import expected_calibration_error, brier_score

class MasterExperimentRunner:
    """Executes end-to-end comparative benchmarks across ModelLens modules."""
    def __init__(self, output_dir: str = "results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_all(self):
        print("=== ModelLens Master Experiment Execution ===")
        ds = SyntheticShortcutDataset(n_samples=500, random_seed=42).load()
        
        models = [
            ("Logistic Regression", LogisticRegression(n_iter=100)),
            ("Random Forest", RandomForestClassifier(n_estimators=10, max_depth=5)),
            ("MLP Neural Net", MLPClassifier(hidden_dim=16, n_epochs=50))
        ]

        summary = []
        for name, clf in models:
            clf.fit(ds.X_train, ds.y_train)
            probs = [p[1] for p in clf.predict_proba(ds.X_test)]
            preds = clf.predict(ds.X_test)
            
            acc = sum(p == y for p, y in zip(preds, ds.y_test)) / len(ds.y_test)
            ece = expected_calibration_error(ds.y_test, probs)
            brier = brier_score(ds.y_test, probs)
            summary.append({"model": name, "accuracy": acc, "ece": ece, "brier": brier})
            print(f"[{name}] Acc: {acc:.3f} | ECE: {ece:.3f} | Brier: {brier:.3f}")

        print("Master experiment completed successfully.")
        return summary
