"""Multi-seed hyperparameter and distribution shift sweep runner."""
import json
from pathlib import Path
from modellens.data.synthetic import SyntheticShortcutDataset
from modellens.models import create_model
from modellens.evaluation.statistical_tests import wilcoxon_signed_rank_test
from modellens.evaluation.bootstrap import bootstrap_confidence_interval


def run_multi_seed_sweep(seeds=(42, 43, 44, 45, 46)):
    iid_accs = []
    shift_accs = []
    for seed in seeds:
        ds_iid = SyntheticShortcutDataset(n_samples=250, train_spurious_corr=0.80, test_spurious_corr=0.80, random_seed=seed).load()
        ds_rev = SyntheticShortcutDataset(n_samples=250, train_spurious_corr=0.80, test_spurious_corr=-0.80, random_seed=seed).load()
        clf = create_model("logistic_regression", hyperparameters={"n_iter": 100}, random_seed=seed).fit(ds_iid.X_train, ds_iid.y_train)
        acc_i = sum(p == y for p, y in zip(clf.predict(ds_iid.X_test), ds_iid.y_test)) / len(ds_iid.y_test)
        acc_s = sum(p == y for p, y in zip(clf.predict(ds_rev.X_test), ds_rev.y_test)) / len(ds_rev.y_test)
        iid_accs.append(acc_i)
        shift_accs.append(acc_s)

    w_stat, p_val = wilcoxon_signed_rank_test(iid_accs, shift_accs)
    mean_i, low_i, high_i = bootstrap_confidence_interval(iid_accs, n_bootstraps=200)
    mean_s, low_s, high_s = bootstrap_confidence_interval(shift_accs, n_bootstraps=200)

    out = {
        "seeds": list(seeds),
        "iid_mean": round(mean_i, 4),
        "iid_ci95": [round(low_i, 4), round(high_i, 4)],
        "shift_mean": round(mean_s, 4),
        "shift_ci95": [round(low_s, 4), round(high_s, 4)],
        "wilcoxon_p_value": round(p_val, 5),
    }
    Path("results/metrics").mkdir(parents=True, exist_ok=True)
    Path("results/metrics/multi_seed_sweep.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(run_multi_seed_sweep(), indent=2))
