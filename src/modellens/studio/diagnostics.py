"""Real diagnostic computation helpers powering ModelLens Studio API and reports."""
import math
from typing import Any, Dict, List

from ..calibration.isotonic import IsotonicCalibrator
from ..calibration.metrics import brier_score, expected_calibration_error, negative_log_likelihood
from ..calibration.platt import PlattScaler
from ..calibration.temperature import TemperatureScaler
from ..evaluation.error_detection_metrics import evaluate_error_detector
from ..explainability.consensus import MultiExplainerConsensus
from ..explainability.integrated_gradients import IntegratedGradientsExplainer
from ..explainability.lime_explainer import LIMEExplainer
from ..explainability.quality.fidelity import local_fidelity_score
from ..explainability.shap_explainer import KernelSHAPExplainer, LinearSHAPExplainer
from ..explainability.stability.evaluator import ExplanationStabilityEvaluator
from ..explainability.stability.lipschitz import LocalLipschitzEstimator
from ..explainability.tree_shap import TreeSHAPExplainer
from ..reliability.baselines import (
    score_detector_d1,
    score_detector_d2,
    score_detector_d3,
    score_detector_d4,
    score_detector_d5,
    score_detector_d6,
    score_detector_d7,
)
from ..reliability.detector import SecondaryReliabilityClassifier
from ..reliability.features import ReliabilityFeatureExtractor
from ..reliability.selective_prediction import SelectivePredictor
from ..robustness.adversarial import TabularAdversarialAuditor
from ..robustness.anomaly import MahalanobisAnomalyScorer
from ..robustness.distribution_shift import CovariateShiftSimulator
from ..robustness.ood_detectors import (
    EnergyOODDetector,
    FullCovarianceMahalanobisOOD,
    KNNOODDetector,
    evaluate_ood_performance,
)


def _to_logits(model: Any, X: List[List[float]], probs: List[float]) -> List[float]:
    if hasattr(model, "predict_logits"):
        return list(model.predict_logits(X))
    out: List[float] = []
    for p in probs:
        pc = max(1e-6, min(1.0 - 1e-6, p))
        out.append(math.log(pc / (1.0 - pc)))
    return out


def _reliability_bins(y_true: List[int], probs: List[float], n_bins: int = 5) -> List[Dict[str, Any]]:
    bins: List[Dict[str, Any]] = []
    for m in range(n_bins):
        lo = m / float(n_bins)
        hi = (m + 1) / float(n_bins)
        idx = [
            i for i, p in enumerate(probs)
            if (lo <= p < hi) or (m == n_bins - 1 and lo <= p <= hi)
        ]
        center = round(0.5 * (lo + hi), 2)
        if not idx:
            bins.append({"bin_center": center, "mean_conf": center, "empirical_acc": None, "count": 0})
            continue
        cnt = len(idx)
        acc = sum(y_true[i] for i in idx) / float(cnt)
        conf = sum(probs[i] for i in idx) / float(cnt)
        bins.append({
            "bin_center": center,
            "mean_conf": round(conf, 4),
            "empirical_acc": round(acc, 4),
            "count": cnt,
        })
    return bins


def compute_calibration_diagnostics(
    model_specs: List[tuple],
    fitted_models: Dict[str, Any],
    ds: Any,
) -> Dict[str, Any]:
    """Computes real Platt, Isotonic, Temperature scaling metrics and reliability diagrams."""
    table_rows: List[Dict[str, Any]] = []
    diagrams: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

    for key, label, _ in model_specs:
        clf = fitted_models[key]
        cal_probs = [p[1] for p in clf.predict_proba(ds.X_calib)]
        cal_logits = _to_logits(clf, ds.X_calib, cal_probs)
        test_probs = [p[1] for p in clf.predict_proba(ds.X_test)]
        test_logits = _to_logits(clf, ds.X_test, test_probs)

        platt = PlattScaler(lr=0.1, n_iter=180).fit(cal_logits, ds.y_calib)
        iso = IsotonicCalibrator().fit(cal_probs, ds.y_calib)
        temp = TemperatureScaler(lr=0.05, n_iter=120).fit(cal_logits, ds.y_calib)

        variants = {
            "uncalibrated": test_probs,
            "platt": platt.predict_proba(test_logits),
            "isotonic": iso.predict_proba(test_probs),
            "temperature": temp.predict_proba(test_logits),
        }

        diagrams[key] = {name: _reliability_bins(ds.y_test, probs) for name, probs in variants.items()}
        table_rows.append({
            "key": key,
            "model": label,
            "uncalibrated_ece": round(expected_calibration_error(ds.y_test, variants["uncalibrated"]), 4),
            "platt_ece": round(expected_calibration_error(ds.y_test, variants["platt"]), 4),
            "isotonic_ece": round(expected_calibration_error(ds.y_test, variants["isotonic"]), 4),
            "temperature_ece": round(expected_calibration_error(ds.y_test, variants["temperature"]), 4),
            "temperature_val": round(temp.temperature, 3),
            "isotonic_brier": round(brier_score(ds.y_test, variants["isotonic"]), 4),
            "isotonic_nll": round(negative_log_likelihood(ds.y_test, variants["isotonic"]), 4),
        })

    return {"table": table_rows, "diagrams": diagrams}


def compute_explainability_diagnostics(
    fitted_models: Dict[str, Any],
    ds: Any,
    seed: int = 42,
) -> Dict[str, Any]:
    """Computes Multi-Explainer Consensus matrices, noise stability curves, Lipschitz, and fidelity."""
    bg = ds.X_train[:30]
    probe = ds.X_test[:4]
    lr = fitted_models["logistic_regression"]
    rf = fitted_models["random_forest"]
    mlp = fitted_models["mlp"]

    consensus_explainers = {
        "LinearSHAP": LinearSHAPExplainer(lr, bg, ds.feature_names, seed),
        "KernelSHAP": KernelSHAPExplainer(lr, bg, n_samples=35, feature_names=ds.feature_names, random_seed=seed),
        "LIME": LIMEExplainer(lr, bg, n_perturbations=50, feature_names=ds.feature_names, random_seed=seed),
        "IntGrad": IntegratedGradientsExplainer(lr, bg, n_steps=10, feature_names=ds.feature_names, random_seed=seed),
    }

    consensus_tool = MultiExplainerConsensus(consensus_explainers, top_k=min(3, len(ds.feature_names)))
    reports = [consensus_tool.evaluate_instance(x) for x in probe[:3]]
    names = reports[0].explainer_names
    m = len(names)

    def _avg_matrix(attr_name: str) -> List[List[float]]:
        out = [[0.0] * m for _ in range(m)]
        for rep in reports:
            mat = getattr(rep, attr_name)
            for i in range(m):
                for j in range(m):
                    out[i][j] += mat[i][j] / float(len(reports))
        return [[round(val, 3) for val in row] for row in out]

    noise_levels = [0.01, 0.05, 0.10, 0.15, 0.25]
    curve_specs = [
        ("LinearSHAP (LogReg)", consensus_explainers["LinearSHAP"], lr),
        ("TreeSHAP (Random Forest)", TreeSHAPExplainer(rf, bg, ds.feature_names, seed), rf),
        ("LIME (MLP Surrogate)", LIMEExplainer(mlp, bg, n_perturbations=40, feature_names=ds.feature_names, random_seed=seed), mlp),
    ]

    bg_means = [sum(row[j] for row in bg) / float(len(bg)) for j in range(len(ds.feature_names))]

    def _sensitivity_for_fidelity(exp_obj: Any, x: List[float], attrs: List[float]) -> List[float]:
        if isinstance(exp_obj, LIMEExplainer):
            return attrs
        return [
            attrs[j] / (x[j] - bg_means[j]) if abs(x[j] - bg_means[j]) > 0.15 else 0.0
            for j in range(len(x))
        ]

    stability_curves: List[Dict[str, Any]] = []
    lip_cards: List[Dict[str, Any]] = []
    for label, exp_obj, clf_obj in curve_specs:
        vals: List[float] = []
        for sig in noise_levels:
            ev = ExplanationStabilityEvaluator(exp_obj, n_perturbations=4, noise_std=sig, random_seed=seed)
            rhos = [ev.evaluate_instance(x).spearman_rank_corr for x in probe[:3]]
            vals.append(round(sum(rhos) / float(len(rhos)), 3))

        lip = LocalLipschitzEstimator(exp_obj, n_neighbors=6, radius=0.05, random_seed=seed).estimate(probe[0])
        fid = sum(
            local_fidelity_score(
                clf_obj,
                x,
                _sensitivity_for_fidelity(exp_obj, x, exp_obj.explain_instance(x).attributions),
                n_samples=12,
                noise_std=0.05,
                seed=seed,
            )
            for x in probe[:2]
        ) / 2.0
        stability_curves.append({"label": label, "sigmas": noise_levels, "spearman": vals})
        lip_cards.append({
            "label": label,
            "lipschitz": round(lip, 3),
            "spearman_005": vals[1],
            "fidelity": round(max(0.0, fid), 3),
        })

    # Include Integrated Gradients on MLP in Lipschitz scorecard
    ig_exp = IntegratedGradientsExplainer(mlp, bg, n_steps=8, feature_names=ds.feature_names, random_seed=seed)
    ig_ev = ExplanationStabilityEvaluator(ig_exp, n_perturbations=3, noise_std=0.05, random_seed=seed)
    ig_rho = sum(ig_ev.evaluate_instance(x).spearman_rank_corr for x in probe[:2]) / 2.0
    ig_lip = LocalLipschitzEstimator(ig_exp, n_neighbors=5, radius=0.05, random_seed=seed).estimate(probe[0])
    ig_fid = local_fidelity_score(
        mlp,
        probe[0],
        _sensitivity_for_fidelity(ig_exp, probe[0], ig_exp.explain_instance(probe[0]).attributions),
        n_samples=12,
        seed=seed,
    )
    lip_cards.append({
        "label": "Integrated Gradients (MLP)",
        "lipschitz": round(ig_lip, 3),
        "spearman_005": round(ig_rho, 3),
        "fidelity": round(max(0.0, ig_fid), 3),
    })

    rf_stab = lip_cards[1]["spearman_005"]
    return {
        "explainer_names": names,
        "consensus_spearman": _avg_matrix("spearman_matrix"),
        "consensus_cosine": _avg_matrix("cosine_matrix"),
        "consensus_topk": _avg_matrix("topk_matrix"),
        "mean_consensus": round(sum(r.mean_consensus_spearman for r in reports) / float(len(reports)), 3),
        "noise_levels": noise_levels,
        "stability_curves": stability_curves,
        "lipschitz_summary": lip_cards,
        "reference_rf_stability": rf_stab,
    }


def compute_reliability_diagnostics(lr_clf: Any, ds_iid: Any, seed: int = 42) -> Dict[str, Any]:
    """Computes real D1-D7 detector benchmarks and selective risk-coverage curves."""
    from ..robustness.noise import GaussianNoisePerturbation

    exp = LinearSHAPExplainer(lr_clf, ds_iid.X_train[:40], ds_iid.feature_names, seed)
    anom = MahalanobisAnomalyScorer().fit(ds_iid.X_train)
    ext = ReliabilityFeatureExtractor(lr_clf, exp, anom)

    noise_cal = GaussianNoisePerturbation(sigma=1.85, random_seed=seed).perturb(ds_iid.X_calib)
    X_cal = ds_iid.X_calib[:35] + noise_cal[:35]
    y_cal = ds_iid.y_calib[:35] + ds_iid.y_calib[:35]

    noise_te = GaussianNoisePerturbation(sigma=1.95, random_seed=seed + 7).perturb(ds_iid.X_test)
    X_te = ds_iid.X_test[:35] + noise_te[:35]
    y_te = ds_iid.y_test[:35] + ds_iid.y_test[:35]

    Z_cal = ext.extract_dataset(X_cal)
    Z_te = ext.extract_dataset(X_te)

    preds_cal = lr_clf.predict(X_cal)
    errs_cal = [1 if p != y else 0 for p, y in zip(preds_cal, y_cal)]
    if sum(errs_cal) == 0 or sum(errs_cal) == len(errs_cal):
        errs_cal[0] = 1 - errs_cal[0]

    preds_te = lr_clf.predict(X_te)
    probs_te = lr_clf.predict_proba(X_te)
    errs_te = [1 if p != y else 0 for p, y in zip(preds_te, y_te)]

    meta = SecondaryReliabilityClassifier(lr=0.1, n_iter=150).fit(Z_cal, errs_cal)
    instab = [row[3] for row in Z_te]
    anoms = [row[4] for row in Z_te]

    det_scores = [
        ("D1", "D1: Confidence Alone", score_detector_d1(probs_te)),
        ("D2", "D2: Predictive Entropy", score_detector_d2(probs_te)),
        ("D3", "D3: Mahalanobis Anomaly", score_detector_d3(anoms)),
        ("D4", "D4: Instability Alone", score_detector_d4(instab)),
        ("D5", "D5: Confidence + Entropy", score_detector_d5(probs_te)),
        ("D6", "D6: Confidence + Instability", score_detector_d6(probs_te, instab)),
        ("D7", "D7: Combined Meta-Classifier", score_detector_d7(meta, Z_te)),
    ]

    detectors: List[Dict[str, Any]] = []
    curves: Dict[str, Dict[str, List[float]]] = {}
    for did, dname, scores in det_scores:
        m = evaluate_error_detector(errs_te, scores)
        detectors.append({
            "id": did,
            "name": dname,
            "auroc": round(m.auroc, 4),
            "auprc": round(m.auprc, 4),
            "brier": round(m.brier, 4),
        })
        if did in ("D1", "D6", "D7"):
            sc = SelectivePredictor(scores, y_te, preds_te).compute_curve(n_thresholds=10)
            curves[did] = {
                "coverages": [round(c, 3) for c in sc.coverages],
                "risks": [round(r, 4) for r in sc.selective_risks],
                "aurc": round(sc.aurc, 4),
            }

    return {"detectors": detectors, "selective_curves": curves}


def compute_stress_and_ood_diagnostics(lr_clf: Any, ds: Any, seed: int = 42) -> Dict[str, Any]:
    """Runs Tabular FGSM Adversarial Stress-Test and OOD Detector benchmark."""
    bg = ds.X_train[:30]
    exp = LinearSHAPExplainer(lr_clf, bg, ds.feature_names, seed)
    X_sub = ds.X_test[:35]
    y_sub = ds.y_test[:35]

    adv_rep = TabularAdversarialAuditor(lr_clf, epsilon=0.20).audit(X_sub, y_sub, explainer=exp)

    X_ood = CovariateShiftSimulator(shift_magnitude=2.0, random_seed=seed).transform(X_sub)
    maha = FullCovarianceMahalanobisOOD(shrinkage=0.1).fit(ds.X_train[:80])
    eng = EnergyOODDetector(lr_clf, temperature=1.0)
    knn = KNNOODDetector(k=5).fit(ds.X_train[:80])

    ood_rows = []
    for name, s_in, s_out in [
        ("Full-Cov Mahalanobis", maha.score(X_sub), maha.score(X_ood)),
        ("Energy Score (T=1.0)", eng.score(X_sub), eng.score(X_ood)),
        ("k-NN Density (k=5)", knn.score(X_sub), knn.score(X_ood)),
    ]:
        perf = evaluate_ood_performance(s_in, s_out)
        ood_rows.append({
            "detector": name,
            "auroc": round(perf["ood_auroc"], 4),
            "auprc": round(perf["ood_auprc"], 4),
            "fpr95": round(perf["fpr_at_95_tpr"], 4),
        })

    return {
        "adversarial": {
            "epsilon": adv_rep.epsilon,
            "clean_accuracy": round(adv_rep.clean_accuracy, 4),
            "adversarial_accuracy": round(adv_rep.adversarial_accuracy, 4),
            "attack_success_rate": round(adv_rep.attack_success_rate, 4),
            "attribution_cosine": round(adv_rep.mean_attribution_shift_cosine, 4),
        },
        "ood_detectors": ood_rows,
    }
