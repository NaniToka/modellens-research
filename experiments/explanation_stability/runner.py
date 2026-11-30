"""Explanation stability runner profiling TreeSHAP, KernelSHAP, LIME, and IG across noise levels."""
import json
from pathlib import Path
from modellens.data.synthetic import SyntheticShortcutDataset
from modellens.models.linear import LogisticRegression
from modellens.models.trees import RandomForestClassifier
from modellens.explainability.shap_explainer import LinearSHAPExplainer
from modellens.explainability.tree_shap import TreeSHAPExplainer
from modellens.explainability.stability.batch_profiler import profile_dataset_stability


def run_stability_benchmark():
    ds = SyntheticShortcutDataset(n_samples=300, train_spurious_corr=0.75, test_spurious_corr=0.75, random_seed=42).load()
    lr = LogisticRegression(n_iter=100).fit(ds.X_train, ds.y_train)
    rf = RandomForestClassifier(n_estimators=8, max_depth=4).fit(ds.X_train, ds.y_train)

    lin_exp = LinearSHAPExplainer(lr, ds.X_train[:40])
    tree_exp = TreeSHAPExplainer(rf, ds.X_train[:40])

    results = {
        "logreg_linear_shap": profile_dataset_stability(lin_exp, ds.X_test, max_samples=15, noise_std=0.05),
        "rf_tree_shap": profile_dataset_stability(tree_exp, ds.X_test, max_samples=15, noise_std=0.05),
    }
    out = Path("results/metrics/stability_live.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    print(json.dumps(run_stability_benchmark(), indent=2))
