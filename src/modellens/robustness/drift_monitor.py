"""Distribution Drift Monitoring: PSI, Two-Sample KS Test, Wasserstein-1, and Jensen-Shannon Divergence."""
import math
from dataclasses import dataclass
from typing import List, Dict


@dataclass
class FeatureDriftReport:
    feature_name: str
    psi: float
    ks_statistic: float
    wasserstein_1: float
    js_divergence: float
    alert_level: str  # "OK", "MODERATE", "CRITICAL"


def _compute_histogram(vals: List[float], edges: List[float]) -> List[float]:
    n = max(1, len(vals))
    n_bins = len(edges) - 1
    counts = [0] * n_bins
    for v in vals:
        placed = False
        for b in range(n_bins):
            if (b == 0 and v <= edges[1]) or (b == n_bins - 1 and v > edges[b]) or (edges[b] < v <= edges[b + 1]):
                counts[b] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    # Laplace smoothed density
    return [(c + 0.5) / float(n + 0.5 * n_bins) for c in counts]


def population_stability_index(ref: List[float], cur: List[float], n_bins: int = 10) -> float:
    """Computes Population Stability Index (PSI). >0.1 moderate, >0.25 critical drift."""
    mn = min(min(ref), min(cur))
    mx = max(max(ref), max(cur))
    if mx - mn < 1e-12:
        return 0.0
    step = (mx - mn) / float(n_bins)
    edges = [mn + i * step for i in range(n_bins + 1)]
    p_ref = _compute_histogram(ref, edges)
    p_cur = _compute_histogram(cur, edges)
    return sum((c - r) * math.log(c / r) for r, c in zip(p_ref, p_cur))


def ks_two_sample_statistic(ref: List[float], cur: List[float]) -> float:
    """Computes exact empirical two-sample Kolmogorov-Smirnov supremum statistic D_{n,m}."""
    s_ref = sorted(ref)
    s_cur = sorted(cur)
    n1, n2 = len(s_ref), len(s_cur)
    if n1 == 0 or n2 == 0:
        return 0.0
    i, j = 0, 0
    max_d = 0.0
    while i < n1 and j < n2:
        if s_ref[i] <= s_cur[j]:
            i += 1
        else:
            j += 1
        d = abs(i / float(n1) - j / float(n2))
        if d > max_d:
            max_d = d
    return max_d


def wasserstein_1d(ref: List[float], cur: List[float]) -> float:
    """Computes exact 1D Wasserstein-1 (Earth Mover's) distance via quantile interpolation."""
    s_ref = sorted(ref)
    s_cur = sorted(cur)
    m = max(len(s_ref), len(s_cur))
    if m == 0:
        return 0.0
    def interp(arr, q):
        pos = q * (len(arr) - 1)
        lo = int(math.floor(pos))
        hi = min(len(arr) - 1, lo + 1)
        frac = pos - lo
        return arr[lo] * (1.0 - frac) + arr[hi] * frac
    return sum(abs(interp(s_ref, k / float(m)) - interp(s_cur, k / float(m))) for k in range(m)) / float(m)


def jensen_shannon_divergence(ref: List[float], cur: List[float], n_bins: int = 10) -> float:
    """Computes symmetric Jensen-Shannon divergence bounded in [0, ln(2)]."""
    mn = min(min(ref), min(cur))
    mx = max(max(ref), max(cur))
    if mx - mn < 1e-12:
        return 0.0
    step = (mx - mn) / float(n_bins)
    edges = [mn + i * step for i in range(n_bins + 1)]
    p = _compute_histogram(ref, edges)
    q = _compute_histogram(cur, edges)
    m = [0.5 * (pi + qi) for pi, qi in zip(p, q)]
    kl_pm = sum(pi * math.log(pi / mi) for pi, mi in zip(p, m))
    kl_qm = sum(qi * math.log(qi / mi) for qi, mi in zip(q, m))
    return max(0.0, 0.5 * (kl_pm + kl_qm))


class DriftMonitor:
    """Monitors multivariate covariate drift per feature and produces executive alert levels."""

    def __init__(self, feature_names: List[str], psi_warn: float = 0.10, psi_crit: float = 0.25):
        self.feature_names = feature_names
        self.psi_warn = psi_warn
        self.psi_crit = psi_crit

    def evaluate(self, X_ref: List[List[float]], X_cur: List[List[float]]) -> Dict[str, object]:
        d = len(self.feature_names)
        reports: List[FeatureDriftReport] = []
        crit_count = 0
        warn_count = 0

        for j in range(d):
            col_ref = [row[j] for row in X_ref]
            col_cur = [row[j] for row in X_cur]
            psi = population_stability_index(col_ref, col_cur)
            ks = ks_two_sample_statistic(col_ref, col_cur)
            w1 = wasserstein_1d(col_ref, col_cur)
            jsd = jensen_shannon_divergence(col_ref, col_cur)

            if psi >= self.psi_crit or ks >= 0.30:
                alert = "CRITICAL"
                crit_count += 1
            elif psi >= self.psi_warn or ks >= 0.15:
                alert = "MODERATE"
                warn_count += 1
            else:
                alert = "OK"

            reports.append(FeatureDriftReport(self.feature_names[j], psi, ks, w1, jsd, alert))

        mean_psi = sum(r.psi for r in reports) / max(1, d)
        overall_status = "CRITICAL" if crit_count > 0 else ("MODERATE" if warn_count > 0 else "HEALTHY")
        return {
            "overall_status": overall_status,
            "mean_psi": mean_psi,
            "critical_features": crit_count,
            "moderate_features": warn_count,
            "feature_reports": reports,
        }
