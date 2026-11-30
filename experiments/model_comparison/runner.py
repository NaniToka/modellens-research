"""Model comparison benchmark across 6 architectures on IID and shifted distributions."""
import json
from pathlib import Path
from modellens.data.synthetic import SyntheticShortcutDataset
from modellens.models.linear import LogisticRegression
from modellens.models.trees import DecisionTreeClassifier, RandomForestClassifier
from modellens.models.boosting import GradientBoostingClassifier
from modellens.models.neural.mlp import MLPClassifier
from modellens.models.neural.ensembles import DeepEnsembleClassifier
from modellens.calibration.metrics import expected_calibration_error, brier_score


def run_model_comparison():
    ds_iid = SyntheticShortcutDataset(n_samples=600, train_spurious_corr=0.75, test_spurious_corr=0.75, random_seed=42).load()
    ds_shift = SyntheticShortcutDataset(n_samples=600, train_spurious_corr=0.75, test_spurious_corr=-0.75, random_seed=42).load()

    models = [
        ("Logistic Regression", LogisticRegression(n_iter=150)),
        ("Decision Tree", DecisionTreeClassifier(max_depth=5)),
        ("Random Forest", RandomForestClassifier(n_estimators=12, max_depth=5)),
        ("Gradient Boosting", GradientBoostingClassifier(n_estimators=15, max_depth=3)),
        ("MLP Neural Network", MLPClassifier(hidden_dim=16, n_epochs=60, optimizer="adam")),
        ("Deep Ensemble", DeepEnsembleClassifier(n_models=3, hidden_dim=16, n_epochs=50)),
    ]

    rows = []
    for name, clf in models:
        clf.fit(ds_iid.X_train, ds_iid.y_train)
        p_iid = [p[1] for p in clf.predict_proba(ds_iid.X_test)]
        pr_iid = clf.predict(ds_iid.X_test)
        acc_iid = sum(a == b for a, b in zip(pr_iid, ds_iid.y_test)) / len(ds_iid.y_test)
        ece_iid = expected_calibration_error(ds_iid.y_test, p_iid)

        p_sh = [p[1] for p in clf.predict_proba(ds_shift.X_test)]
        pr_sh = clf.predict(ds_shift.X_test)
        acc_sh = sum(a == b for a, b in zip(pr_sh, ds_shift.y_test)) / len(ds_shift.y_test)
        ece_sh = expected_calibration_error(ds_shift.y_test, p_sh)
        brier = brier_score(ds_iid.y_test, p_iid)

        rows.append({
            "model_family": name,
            "accuracy_iid": round(acc_iid, 4),
            "accuracy_shift": round(acc_sh, 4),
            "ece_iid": round(ece_iid, 4),
            "ece_shift": round(ece_sh, 4),
            "brier_score": round(brier, 4),
        })

    out = Path("results/metrics/model_comparison_live.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


if __name__ == "__main__":
    print(json.dumps(run_model_comparison(), indent=2))
