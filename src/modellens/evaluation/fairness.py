"""Fairness & Subgroup Calibration Auditor."""
from dataclasses import dataclass
from typing import List, Dict, Any
from ..calibration.metrics import expected_calibration_error


@dataclass
class SubgroupMetrics:
    group_id: Any
    count: int
    positive_prediction_rate: float
    true_positive_rate: float
    false_positive_rate: float
    accuracy: float
    ece: float


@dataclass
class FairnessAuditReport:
    demographic_parity_diff: float
    disparate_impact_ratio: float
    equal_opportunity_diff: float
    equalized_odds_diff: float
    max_subgroup_ece_gap: float
    subgroups: Dict[Any, SubgroupMetrics]


class FairnessAuditor:
    """
    Evaluates group fairness disparities and subgroup calibration drift across protected attributes:
    - Demographic Parity Difference & Disparate Impact (4/5ths rule)
    - Equal Opportunity Difference (TPR gap)
    - Equalized Odds Difference (max of TPR and FPR gaps)
    - Subgroup Calibration Gap (max ECE difference across subgroups)
    """

    def audit(
        self,
        y_true: List[int],
        y_pred: List[int],
        y_probs: List[float],
        sensitive_attrs: List[Any],
    ) -> FairnessAuditReport:
        groups: Dict[Any, List[int]] = {}
        for idx, g in enumerate(sensitive_attrs):
            groups.setdefault(g, []).append(idx)

        subgroups: Dict[Any, SubgroupMetrics] = {}
        for g, indices in groups.items():
            yt = [y_true[i] for i in indices]
            yp = [y_pred[i] for i in indices]
            pr = [y_probs[i] for i in indices]
            n = max(1, len(indices))

            ppr = sum(yp) / float(n)
            acc = sum(1 for a, b in zip(yt, yp) if a == b) / float(n)
            pos_idx = [k for k in range(len(yt)) if yt[k] == 1]
            neg_idx = [k for k in range(len(yt)) if yt[k] == 0]
            tpr = sum(1 for k in pos_idx if yp[k] == 1) / float(max(1, len(pos_idx)))
            fpr = sum(1 for k in neg_idx if yp[k] == 1) / float(max(1, len(neg_idx)))
            ece = expected_calibration_error(yt, pr, n_bins=5)

            subgroups[g] = SubgroupMetrics(g, len(indices), ppr, tpr, fpr, acc, ece)

        pprs = [m.positive_prediction_rate for m in subgroups.values()]
        tprs = [m.true_positive_rate for m in subgroups.values()]
        fprs = [m.false_positive_rate for m in subgroups.values()]
        eces = [m.ece for m in subgroups.values()]

        dp_diff = (max(pprs) - min(pprs)) if pprs else 0.0
        di_ratio = (min(pprs) / max(1e-9, max(pprs))) if pprs and max(pprs) > 0 else 1.0
        eo_diff = (max(tprs) - min(tprs)) if tprs else 0.0
        eodds_diff = max(eo_diff, (max(fprs) - min(fprs)) if fprs else 0.0)
        ece_gap = (max(eces) - min(eces)) if eces else 0.0

        return FairnessAuditReport(
            demographic_parity_diff=dp_diff,
            disparate_impact_ratio=di_ratio,
            equal_opportunity_diff=eo_diff,
            equalized_odds_diff=eodds_diff,
            max_subgroup_ece_gap=ece_gap,
            subgroups=subgroups,
        )
