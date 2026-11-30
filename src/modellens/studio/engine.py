"""Stateful backend evaluation engine powering ModelLens Studio API and UI."""
import time
from typing import Any, Dict, List, Optional

from ..calibration.metrics import brier_score, expected_calibration_error
from ..data.registry import get_dataset
from ..data.synthetic import SyntheticShortcutDataset
from ..evaluation.fairness import FairnessAuditor
from ..explainability.counterfactuals import CounterfactualGenerator
from ..explainability.lime_explainer import LIMEExplainer
from ..explainability.shap_explainer import KernelSHAPExplainer, LinearSHAPExplainer
from ..explainability.stability.evaluator import ExplanationStabilityEvaluator
from ..explainability.tree_shap import TreeSHAPExplainer
from ..models import create_model
from ..reporting.model_card import ModelCardGenerator
from ..reporting.report_exporter import export_html_executive_report, export_markdown_summary
from ..reporting.trust_score import TrustScorecard, TrustworthinessScorer
from ..robustness.anomaly import MahalanobisAnomalyScorer
from ..robustness.distribution_shift import CovariateShiftSimulator
from ..robustness.drift_monitor import DriftMonitor
from ..robustness.noise import GaussianNoisePerturbation
from ..telemetry.ledger import ExperimentLedger
from ..telemetry.profiler import LatencyProfiler
from ..uncertainty.conformal import (
    AdaptivePredictionSetsClassifier,
    MondrianConformalClassifier,
    SplitConformalClassifier,
)
from ..uncertainty.entropy import predictive_entropy
from .diagnostics import (
    compute_calibration_diagnostics,
    compute_explainability_diagnostics,
    compute_reliability_diagnostics,
    compute_stress_and_ood_diagnostics,
)

SUPPORTED_DATASETS = [
    {"id": "synthetic_shortcut", "label": "Synthetic Shortcut (Stable vs Spurious)"},
    {"id": "credit_risk", "label": "Credit Risk Scoring"},
    {"id": "medical_triage", "label": "Clinical Medical Triage"},
    {"id": "student_performance", "label": "Student Academic Performance"},
]

MODEL_SPECS = [
    ("logistic_regression", "Logistic Regression", {"n_iter": 120}),
    ("decision_tree", "Decision Tree (CART)", {"max_depth": 5}),
    ("random_forest", "Random Forest", {"n_estimators": 8, "max_depth": 5}),
    ("gradient_boosting", "Gradient Boosting", {"n_estimators": 10, "max_depth": 3}),
    ("mlp", "MLP Neural Net", {"hidden_dim": 16, "n_epochs": 35, "optimizer": "adam"}),
    ("deep_ensemble", "Deep Ensemble", {"n_models": 3, "hidden_dim": 12, "n_epochs": 25}),
]


class StudioEngine:
    """Computes live diagnostics, simulations, conformal sets, counterfactuals, and telemetry."""

    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        self.scorer = TrustworthinessScorer()
        self.card_gen = ModelCardGenerator()
        self.ledger = ExperimentLedger()
        self._snapshot_cache: Dict[str, Dict[str, Any]] = {}
        self._context_cache: Dict[str, Dict[str, Any]] = {}

    def _normalize_dataset_name(self, dataset: str) -> str:
        valid = {item["id"] for item in SUPPORTED_DATASETS}
        return dataset if dataset in valid else "synthetic_shortcut"

    def _get_context(self, dataset: str = "synthetic_shortcut") -> Dict[str, Any]:
        ds_key = self._normalize_dataset_name(dataset)
        if ds_key in self._context_cache:
            return self._context_cache[ds_key]

        if ds_key == "synthetic_shortcut":
            ds_iid = SyntheticShortcutDataset(
                n_samples=320, train_spurious_corr=0.80, test_spurious_corr=0.80, random_seed=self.random_seed
            ).load()
            ds_shift = SyntheticShortcutDataset(
                n_samples=320, train_spurious_corr=0.80, test_spurious_corr=-0.80, random_seed=self.random_seed
            ).load()
        else:
            ds_iid = get_dataset(ds_key, n_samples=320, random_seed=self.random_seed).load()
            ds_shift = get_dataset(ds_key, n_samples=320, random_seed=self.random_seed).load()
            ds_shift.X_test = CovariateShiftSimulator(shift_magnitude=1.25, random_seed=self.random_seed).transform(
                ds_iid.X_test
            )

        fitted_models: Dict[str, Any] = {}
        for key, _, params in MODEL_SPECS:
            clf = create_model(key, hyperparameters=params, random_seed=self.random_seed)
            clf.fit(ds_iid.X_train, ds_iid.y_train)
            fitted_models[key] = clf

        anom = MahalanobisAnomalyScorer().fit(ds_iid.X_train)
        ctx = {
            "ds_iid": ds_iid,
            "ds_shift": ds_shift,
            "models": fitted_models,
            "anom": anom,
        }
        self._context_cache[ds_key] = ctx
        return ctx

    def _extract_sample_presets(self, ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
        ds_iid = ctx["ds_iid"]
        ds_shift = ctx["ds_shift"]
        lr = ctx["models"]["logistic_regression"]

        iid_vec = [round(v, 3) for v in ds_iid.X_test[0]]

        # Find highest-confidence error under shift for authentic silent failure inspection
        shift_probs = [p[1] for p in lr.predict_proba(ds_shift.X_test)]
        shift_preds = lr.predict(ds_shift.X_test)
        best_sf_idx = 0
        best_conf = -1.0
        for i, (yt, yp, pr) in enumerate(zip(ds_shift.y_test, shift_preds, shift_probs)):
            conf = max(pr, 1.0 - pr)
            if yp != yt and conf > best_conf:
                best_conf = conf
                best_sf_idx = i
        sf_vec = [round(v, 3) for v in ds_shift.X_test[best_sf_idx]]

        # Find closest-to-decision-boundary example in IID test
        iid_probs = [p[1] for p in lr.predict_proba(ds_iid.X_test)]
        bound_idx = min(range(len(iid_probs)), key=lambda i: abs(iid_probs[i] - 0.5))
        bound_vec = [round(v, 3) for v in ds_iid.X_test[bound_idx]]

        return [
            {"id": "iid_reference", "label": "IID Reference Sample", "features": iid_vec},
            {"id": "silent_failure", "label": "Shifted Silent Failure", "features": sf_vec},
            {"id": "boundary_case", "label": "Ambiguous Boundary Case", "features": bound_vec},
        ]

    def get_snapshot(self, dataset: str = "synthetic_shortcut", force_refresh: bool = False) -> Dict[str, Any]:
        ds_key = self._normalize_dataset_name(dataset)
        if force_refresh:
            self._snapshot_cache.pop(ds_key, None)
            self._context_cache.pop(ds_key, None)

        if ds_key in self._snapshot_cache:
            return self._snapshot_cache[ds_key]

        t0 = time.perf_counter()
        ctx = self._get_context(ds_key)
        ds_iid = ctx["ds_iid"]
        ds_shift = ctx["ds_shift"]
        fitted_models = ctx["models"]

        model_rows = []
        profiler = LatencyProfiler()

        for key, label, _ in MODEL_SPECS:
            clf = fitted_models[key]
            p_iid = [p[1] for p in clf.predict_proba(ds_iid.X_test)]
            pr_iid = clf.predict(ds_iid.X_test)
            acc_iid = sum(a == b for a, b in zip(pr_iid, ds_iid.y_test)) / float(len(ds_iid.y_test))
            ece_iid = expected_calibration_error(ds_iid.y_test, p_iid)

            p_sh = [p[1] for p in clf.predict_proba(ds_shift.X_test)]
            pr_sh = clf.predict(ds_shift.X_test)
            acc_sh = sum(a == b for a, b in zip(pr_sh, ds_shift.y_test)) / float(len(ds_shift.y_test))
            ece_sh = expected_calibration_error(ds_shift.y_test, p_sh)
            brier = brier_score(ds_iid.y_test, p_iid)

            lat = profiler.profile_inference(clf.predict_proba, ds_iid.X_test[:20], n_runs=4)
            cp = SplitConformalClassifier(clf, alpha=0.10).calibrate(ds_iid.X_calib, ds_iid.y_calib)
            cp_res = cp.evaluate(ds_iid.X_test, ds_iid.y_test)

            model_rows.append({
                "key": key,
                "model": label,
                "accuracy_iid": round(acc_iid, 4),
                "accuracy_shift": round(acc_sh, 4),
                "ece_iid": round(ece_iid, 4),
                "ece_shift": round(ece_sh, 4),
                "brier": round(brier, 4),
                "conformal_coverage": round(cp_res.empirical_coverage, 4),
                "conformal_set_size": round(cp_res.average_set_size, 3),
                "p50_ms": round(lat.p50_ms, 3),
                "p95_ms": round(lat.p95_ms, 3),
                "throughput": round(lat.throughput_samples_per_sec, 1),
            })

        X_cov = CovariateShiftSimulator(shift_magnitude=1.2, random_seed=self.random_seed).transform(ds_iid.X_test)
        drift_res = DriftMonitor(ds_iid.feature_names).evaluate(ds_iid.X_train, X_cov)
        drift_features = [
            {
                "feature": r.feature_name,
                "psi": round(r.psi, 4),
                "ks": round(r.ks_statistic, 4),
                "wasserstein": round(r.wasserstein_1, 4),
                "jsd": round(r.js_divergence, 4),
                "alert": r.alert_level,
            }
            for r in drift_res["feature_reports"]
        ]

        lr_clf = fitted_models["logistic_regression"]
        lr_probs = [p[1] for p in lr_clf.predict_proba(ds_iid.X_test)]
        lr_preds = lr_clf.predict(ds_iid.X_test)
        protected_idx = 6 if ds_key == "synthetic_shortcut" and len(ds_iid.X_test[0]) > 6 else 0
        groups = ["Group A" if row[protected_idx] >= 0.0 else "Group B" for row in ds_iid.X_test]
        fair_rep = FairnessAuditor().audit(ds_iid.y_test, lr_preds, lr_probs, groups)

        calib_diag = compute_calibration_diagnostics(MODEL_SPECS, fitted_models, ds_iid)
        xai_diag = compute_explainability_diagnostics(fitted_models, ds_iid, self.random_seed)
        rel_diag = compute_reliability_diagnostics(lr_clf, ds_iid, self.random_seed)
        stress_diag = compute_stress_and_ood_diagnostics(lr_clf, ds_iid, self.random_seed)
        conformal_def = self.evaluate_conformal(alpha=0.10, model_type="random_forest", dataset=ds_key)

        best_row = model_rows[2]  # Random Forest benchmark reference
        rf_stab = xai_diag["reference_rf_stability"]
        d7_auroc = next((d["auroc"] for d in rel_diag["detectors"] if d["id"] == "D7"), 0.78)
        scorecard = self.scorer.score(
            accuracy=best_row["accuracy_iid"],
            ece=best_row["ece_iid"],
            spearman_stability=rf_stab,
            shifted_accuracy_ratio=max(0.1, best_row["accuracy_shift"] / max(0.01, best_row["accuracy_iid"])),
            detector_auroc=d7_auroc,
            fairness_dp_diff=fair_rep.demographic_parity_diff,
        )

        presets = self._extract_sample_presets(ctx)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        snapshot = {
            "version": "2.0.0",
            "dataset": ds_key,
            "available_datasets": SUPPORTED_DATASETS,
            "compute_ms": round(elapsed_ms, 1),
            "feature_names": ds_iid.feature_names,
            "scorecard": {
                "overall_score": scorecard.overall_score,
                "grade": scorecard.grade,
                "sla_status": scorecard.sla_status,
                "pillars": scorecard.pillar_scores,
                "violations": scorecard.sla_violations,
            },
            "models": model_rows,
            "calibration": calib_diag,
            "explainability": xai_diag,
            "conformal_default": conformal_def,
            "drift": {
                "overall_status": drift_res["overall_status"],
                "mean_psi": round(drift_res["mean_psi"], 4),
                "critical_features": drift_res["critical_features"],
                "moderate_features": drift_res["moderate_features"],
                "features": drift_features,
            },
            "fairness": {
                "demographic_parity_diff": round(fair_rep.demographic_parity_diff, 4),
                "disparate_impact_ratio": round(fair_rep.disparate_impact_ratio, 4),
                "equal_opportunity_diff": round(fair_rep.equal_opportunity_diff, 4),
                "equalized_odds_diff": round(fair_rep.equalized_odds_diff, 4),
                "max_subgroup_ece_gap": round(fair_rep.max_subgroup_ece_gap, 4),
                "subgroups": [
                    {
                        "group": str(g),
                        "count": sm.count,
                        "positive_rate": round(sm.positive_prediction_rate, 4),
                        "tpr": round(sm.true_positive_rate, 4),
                        "fpr": round(sm.false_positive_rate, 4),
                        "accuracy": round(sm.accuracy, 4),
                        "ece": round(sm.ece, 4),
                    }
                    for g, sm in fair_rep.subgroups.items()
                ],
            },
            "detectors": rel_diag["detectors"],
            "selective_curves": rel_diag["selective_curves"],
            "stress_test": stress_diag,
            "sample_instance": presets[0]["features"],
            "sample_presets": presets,
        }
        self._snapshot_cache[ds_key] = snapshot
        return snapshot

    def evaluate_conformal(
        self,
        alpha: float = 0.10,
        model_type: str = "random_forest",
        dataset: str = "synthetic_shortcut",
    ) -> Dict[str, Any]:
        """Evaluates Split, APS, and Mondrian conformal predictors at miscoverage rate alpha."""
        alpha_clamped = max(0.02, min(0.45, float(alpha)))
        ctx = self._get_context(dataset)
        ds = ctx["ds_iid"]
        clf = ctx["models"].get(model_type, ctx["models"]["random_forest"])

        split_cp = SplitConformalClassifier(clf, alpha=alpha_clamped).calibrate(ds.X_calib, ds.y_calib)
        split_res = split_cp.evaluate(ds.X_test, ds.y_test)

        aps_cp = AdaptivePredictionSetsClassifier(
            clf, alpha=alpha_clamped, randomized=False, random_seed=self.random_seed
        ).calibrate(ds.X_calib, ds.y_calib)
        aps_res = aps_cp.evaluate(ds.X_test, ds.y_test)

        mon_cp = MondrianConformalClassifier(clf, alpha=alpha_clamped).calibrate(ds.X_calib, ds.y_calib)
        mon_sets = mon_cp.predict_sets(ds.X_test)
        mon_res = mon_cp.evaluate(ds.X_test, ds.y_test)

        min_idx = [i for i, y in enumerate(ds.y_test) if y == 1]
        min_cov = (
            sum(1 for i in min_idx if 1 in mon_sets[i]) / float(max(1, len(min_idx)))
        )

        return {
            "alpha": round(alpha_clamped, 3),
            "target_coverage": round(1.0 - alpha_clamped, 3),
            "model_type": model_type,
            "split_coverage": round(split_res.empirical_coverage, 4),
            "split_set_size": round(split_res.average_set_size, 3),
            "split_singleton_rate": round(split_res.singleton_rate, 4),
            "aps_coverage": round(aps_res.empirical_coverage, 4),
            "aps_set_size": round(aps_res.average_set_size, 3),
            "mondrian_coverage": round(mon_res.empirical_coverage, 4),
            "mondrian_minority_coverage": round(min_cov, 4),
            "mondrian_set_size": round(mon_res.average_set_size, 3),
        }

    def run_simulation(
        self,
        rho_train: float = 0.85,
        rho_test: float = -0.85,
        noise_std: float = 0.10,
        alpha: float = 0.10,
    ) -> Dict[str, Any]:
        ds = SyntheticShortcutDataset(
            n_samples=280, train_spurious_corr=rho_train, test_spurious_corr=rho_test, random_seed=self.random_seed
        ).load()
        lr = create_model("logistic_regression", hyperparameters={"n_iter": 100}, random_seed=self.random_seed).fit(
            ds.X_train, ds.y_train
        )
        X_eval = GaussianNoisePerturbation(sigma=noise_std, random_seed=self.random_seed).perturb(ds.X_test) if noise_std > 0 else ds.X_test
        probs = [p[1] for p in lr.predict_proba(X_eval)]
        preds = lr.predict(X_eval)
        acc = sum(a == b for a, b in zip(preds, ds.y_test)) / float(len(ds.y_test))
        ece = expected_calibration_error(ds.y_test, probs)

        silent = sum(1 for yt, yp, pr in zip(ds.y_test, preds, probs) if yp != yt and max(pr, 1.0 - pr) >= 0.85)
        sfr = silent / float(len(ds.y_test))
        cp = SplitConformalClassifier(lr, alpha=alpha).calibrate(ds.X_calib, ds.y_calib)
        cp_res = cp.evaluate(X_eval, ds.y_test)

        return {
            "rho_train": rho_train,
            "rho_test": rho_test,
            "noise_std": noise_std,
            "alpha": alpha,
            "accuracy": round(acc, 4),
            "ece": round(ece, 4),
            "silent_failure_rate": round(sfr, 4),
            "conformal_coverage": round(cp_res.empirical_coverage, 4),
            "conformal_set_size": round(cp_res.average_set_size, 3),
        }

    def inspect_instance(
        self,
        features: List[float],
        model_type: str = "logistic_regression",
        dataset: str = "synthetic_shortcut",
    ) -> Dict[str, Any]:
        ctx = self._get_context(dataset)
        ds = ctx["ds_iid"]
        clf = ctx["models"].get(model_type, ctx["models"]["logistic_regression"])

        d = len(ds.feature_names)
        vec = list(features[:d]) + [0.0] * max(0, d - len(features))

        prob_vec = clf.predict_proba([vec])[0]
        pred = 1 if prob_vec[1] >= 0.5 else 0
        ent = predictive_entropy(prob_vec)

        if model_type in ("logistic_regression", "linear_svc"):
            exp = LinearSHAPExplainer(clf, ds.X_train[:40], feature_names=ds.feature_names, random_seed=self.random_seed)
        elif model_type in ("decision_tree", "random_forest"):
            exp = TreeSHAPExplainer(clf, ds.X_train[:40], feature_names=ds.feature_names, random_seed=self.random_seed)
        else:
            exp = KernelSHAPExplainer(
                clf, ds.X_train[:30], n_samples=40, feature_names=ds.feature_names, random_seed=self.random_seed
            )

        attr_res = exp.explain_instance(vec)
        stab = ExplanationStabilityEvaluator(exp, n_perturbations=4, noise_std=0.05, random_seed=self.random_seed).evaluate_instance(vec)
        anom = ctx["anom"].score([vec])[0]
        cp = SplitConformalClassifier(clf, alpha=0.10).calibrate(ds.X_calib, ds.y_calib)
        pset = cp.predict_sets([vec])[0]

        return {
            "dataset": self._normalize_dataset_name(dataset),
            "model_type": model_type,
            "predicted_class": pred,
            "prob_class1": round(prob_vec[1], 4),
            "confidence": round(max(prob_vec), 4),
            "entropy": round(ent, 4),
            "spearman_stability": round(stab.spearman_rank_corr, 4),
            "mahalanobis_anomaly": round(anom, 4),
            "conformal_set": pset,
            "feature_names": ds.feature_names,
            "attributions": [round(a, 4) for a in attr_res.attributions],
            "base_value": round(attr_res.base_value, 4),
        }

    def generate_counterfactual(
        self,
        features: List[float],
        model_type: str = "logistic_regression",
        immutable_indices: Optional[List[int]] = None,
        dataset: str = "synthetic_shortcut",
    ) -> Dict[str, Any]:
        ctx = self._get_context(dataset)
        ds = ctx["ds_iid"]
        clf = ctx["models"].get(model_type, ctx["models"]["logistic_regression"])
        d = len(ds.feature_names)
        vec = list(features[:d]) + [0.0] * max(0, d - len(features))

        cf_gen = CounterfactualGenerator(
            clf, max_iter=60, step_size=0.25, immutable_indices=immutable_indices or [], random_seed=self.random_seed
        )
        res = cf_gen.generate(vec)
        return {
            "dataset": self._normalize_dataset_name(dataset),
            "validity": res.validity,
            "original_prob": round(res.original_prob, 4),
            "counterfactual_prob": round(res.counterfactual_prob, 4),
            "target_class": res.target_class,
            "l1_distance": round(res.l1_distance, 4),
            "sparsity_changes": res.sparsity_changes,
            "counterfactual_input": [round(v, 4) for v in res.counterfactual_input],
            "feature_deltas": [round(d_val, 4) for d_val in res.feature_deltas],
        }

    def _to_scorecard_obj(self, snap: Dict[str, Any]) -> TrustScorecard:
        sc = snap["scorecard"]
        return TrustScorecard(
            overall_score=sc["overall_score"],
            grade=sc["grade"],
            sla_status=sc["sla_status"],
            pillar_scores=sc["pillars"],
            sla_violations=sc["violations"],
        )

    def get_model_card(self, dataset: str = "synthetic_shortcut") -> Dict[str, str]:
        snap = self.get_snapshot(dataset=dataset)
        card_obj = self._to_scorecard_obj(snap)
        return self.card_gen.generate(
            "ModelLens Suite (Random Forest / MLP)",
            snap["dataset"],
            card_obj,
            {"models_evaluated": len(snap["models"]), "mean_psi": snap["drift"]["mean_psi"]},
        )

    def get_executive_report(self, dataset: str = "synthetic_shortcut") -> Dict[str, str]:
        """Generates self-contained HTML and Markdown Executive Audit Reports from real snapshot telemetry."""
        snap = self.get_snapshot(dataset=dataset)
        card_obj = self._to_scorecard_obj(snap)
        stab_ref = snap["explainability"]["reference_rf_stability"]
        det_ref = next((d["auroc"] for d in snap["detectors"] if d["id"] == "D7"), 0.78)
        rows = [
            {
                "model": m["model"],
                "acc_iid": m["accuracy_iid"],
                "acc_shift": m["accuracy_shift"],
                "ece": m["ece_iid"],
                "stability": stab_ref,
                "det_auroc": det_ref,
            }
            for m in snap["models"]
        ]
        title = f"ModelLens Executive Audit Report ({snap['dataset']})"
        return {
            "html": export_html_executive_report(title, card_obj, rows),
            "markdown": export_markdown_summary(title, card_obj, rows),
        }
