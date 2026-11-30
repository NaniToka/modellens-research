"""Robustness evaluation, distribution shift simulation, drift monitoring, OOD, and adversarial audits."""
from .distribution_shift import CovariateShiftSimulator, LabelShiftSimulator, ConceptShiftSimulator
from .noise import GaussianNoisePerturbation, LaplaceNoisePerturbation, UniformNoisePerturbation
from .masking import FeatureMaskingCorruption
from .anomaly import MahalanobisAnomalyScorer
from .evaluator import RobustnessEvaluator, RobustnessProfile
from .attribution_drift import track_attribution_drift
from .drift_monitor import DriftMonitor, FeatureDriftReport, population_stability_index, ks_two_sample_statistic, wasserstein_1d
from .ood_detectors import FullCovarianceMahalanobisOOD, EnergyOODDetector, KNNOODDetector, evaluate_ood_performance
from .adversarial import TabularAdversarialAuditor, AdversarialAuditReport

__all__ = [
    "CovariateShiftSimulator", "LabelShiftSimulator", "ConceptShiftSimulator",
    "GaussianNoisePerturbation", "LaplaceNoisePerturbation", "UniformNoisePerturbation",
    "FeatureMaskingCorruption", "MahalanobisAnomalyScorer",
    "RobustnessEvaluator", "RobustnessProfile", "track_attribution_drift",
    "DriftMonitor", "FeatureDriftReport", "population_stability_index",
    "ks_two_sample_statistic", "wasserstein_1d",
    "FullCovarianceMahalanobisOOD", "EnergyOODDetector", "KNNOODDetector",
    "evaluate_ood_performance", "TabularAdversarialAuditor", "AdversarialAuditReport",
]
