"""Benchmark experiment runner for Shortcut Reversal Suite."""
import json
from pathlib import Path
from modellens.data.shortcut_benchmark import generate_shortcut_benchmark
from modellens.models.linear import LogisticRegression
from modellens.models.trees import RandomForestClassifier
from modellens.models.neural.mlp import MLPClassifier
from modellens.explainability.shap_explainer import LinearSHAPExplainer, KernelSHAPExplainer
from modellens.reliability.silent_failures import identify_silent_failures
from modellens.reliability.feature_reliance import track_feature_reliance

def run_shortcut_reversal_experiment():
    print("Running Shortcut Reversal Experiment Suite...")
    ds = generate_shortcut_benchmark(n_samples=500, n_stable=4, n_spurious=2, n_nuisance=4, rho_train=0.90, rho_test=-0.90, random_seed=42)
    
    models = {
        "logistic_regression": LogisticRegression(n_iter=150),
        "random_forest": RandomForestClassifier(n_estimators=10, max_depth=5),
        "mlp": MLPClassifier(hidden_dim=16, n_epochs=50)
    }

    results = {}
    for name, model in models.items():
        model.fit(ds.X_train, ds.y_train)
        
        # Test performance on inverted split
        probs = [p[1] for p in model.predict_proba(ds.X_test)]
        preds = model.predict(ds.X_test)
        
        acc = sum(p == y for p, y in zip(preds, ds.y_test)) / len(ds.y_test)
        silent_rep = identify_silent_failures(ds.y_test, preds, probs)
        
        results[name] = {
            "test_accuracy_under_reversal": acc,
            "silent_failure_rate": silent_rep.silent_failure_rate,
            "silent_error_count": silent_rep.silent_errors,
            "total_errors": silent_rep.total_errors
        }
        print(f"[{name}] Acc under reversal: {acc:.3f} | Silent Failure Rate: {silent_rep.silent_failure_rate:.3f}")

    out_path = Path("results/metrics/shortcut_reversal_metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print("Results saved to", out_path)

if __name__ == "__main__":
    run_shortcut_reversal_experiment()
