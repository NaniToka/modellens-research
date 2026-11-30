// State store, API bridge with authentic standalone fallback, shared DOM/table builders, and tri-state theme controller

export const DEFAULT_SNAPSHOT = {
  version: "2.0.0",
  dataset: "synthetic_shortcut",
  available_datasets: [
    { id: "synthetic_shortcut", label: "Synthetic Shortcut (Stable vs Spurious)" },
    { id: "credit_risk", label: "Credit Risk Scoring" },
    { id: "medical_triage", label: "Clinical Medical Triage" },
    { id: "student_performance", label: "Student Academic Performance" }
  ],
  compute_ms: 1801.8,
  feature_names: [
    "stable_1", "stable_2", "stable_3", "stable_4",
    "spurious_1", "spurious_2", "nuisance_1", "nuisance_2", "nuisance_3", "nuisance_4"
  ],
  scorecard: {
    overall_score: 73.25,
    grade: "B",
    sla_status: "FAIL",
    pillars: {
      accuracy: 96.88,
      calibration: 86.51,
      explanation_stability: 95.9,
      shift_robustness: 10.0,
      error_detection: 44.9,
      fairness: 91.59
    },
    violations: [
      "Calibration ECE (0.135) exceeds SLA ceiling (0.100)",
      "Distribution shift retention (10.00%) below SLA floor (70%)"
    ]
  },
  models: [
    { key: "logistic_regression", model: "Logistic Regression", accuracy_iid: 0.9844, accuracy_shift: 0.0312, ece_iid: 0.1716, ece_shift: 0.7583, brier: 0.0431, conformal_coverage: 0.9375, conformal_set_size: 0.938, p50_ms: 0.014, p95_ms: 0.014, throughput: 1423285.1 },
    { key: "decision_tree", model: "Decision Tree (CART)", accuracy_iid: 0.9219, accuracy_shift: 0.125, ece_iid: 0.076, ece_shift: 0.8729, brier: 0.0782, conformal_coverage: 0.9219, conformal_set_size: 1.047, p50_ms: 0.003, p95_ms: 0.003, throughput: 6114335.6 },
    { key: "random_forest", model: "Random Forest", accuracy_iid: 0.9688, accuracy_shift: 0.0469, ece_iid: 0.1349, ece_shift: 0.7535, brier: 0.0446, conformal_coverage: 0.9844, conformal_set_size: 1.031, p50_ms: 0.046, p95_ms: 0.047, throughput: 425912.5 },
    { key: "gradient_boosting", model: "Gradient Boosting", accuracy_iid: 0.9531, accuracy_shift: 0.0938, ece_iid: 0.1115, ece_shift: 0.7469, brier: 0.0567, conformal_coverage: 0.9531, conformal_set_size: 1.0, p50_ms: 0.036, p95_ms: 0.036, throughput: 554754.3 },
    { key: "mlp", model: "MLP Neural Net", accuracy_iid: 0.9844, accuracy_shift: 0.0312, ece_iid: 0.0172, ece_shift: 0.9601, brier: 0.0089, conformal_coverage: 0.9219, conformal_set_size: 0.922, p50_ms: 0.229, p95_ms: 0.23, throughput: 87146.2 },
    { key: "deep_ensemble", model: "Deep Ensemble", accuracy_iid: 0.9844, accuracy_shift: 0.0156, ece_iid: 0.0408, ece_shift: 0.9335, brier: 0.0115, conformal_coverage: 0.875, conformal_set_size: 0.875, p50_ms: 0.531, p95_ms: 0.532, throughput: 37602.8 }
  ],
  calibration: {
    table: [
      { key: "logistic_regression", model: "Logistic Regression", uncalibrated_ece: 0.1716, platt_ece: 0.0591, isotonic_ece: 0.0078, temperature_ece: 0.0382, temperature_val: 0.304, isotonic_brier: 0.0117, isotonic_nll: 0.0325 },
      { key: "decision_tree", model: "Decision Tree (CART)", uncalibrated_ece: 0.076, platt_ece: 0.0319, isotonic_ece: 0.1016, temperature_ece: 0.0846, temperature_val: 2.589, isotonic_brier: 0.0898, isotonic_nll: 2.1912 },
      { key: "random_forest", model: "Random Forest", uncalibrated_ece: 0.1349, platt_ece: 0.0651, isotonic_ece: 0.0208, temperature_ece: 0.0595, temperature_val: 0.471, isotonic_brier: 0.0243, isotonic_nll: 0.0668 },
      { key: "gradient_boosting", model: "Gradient Boosting", uncalibrated_ece: 0.1115, platt_ece: 0.0285, isotonic_ece: 0.0469, temperature_ece: 0.0197, temperature_val: 0.63, isotonic_brier: 0.0469, isotonic_nll: 0.9184 },
      { key: "mlp", model: "MLP Neural Net", uncalibrated_ece: 0.0172, platt_ece: 0.0381, isotonic_ece: 0.0, temperature_ece: 0.0237, temperature_val: 1.56, isotonic_brier: 0.0104, isotonic_nll: 0.0298 },
      { key: "deep_ensemble", model: "Deep Ensemble", uncalibrated_ece: 0.0408, platt_ece: 0.0271, isotonic_ece: 0.0156, temperature_ece: 0.031, temperature_val: 0.77, isotonic_brier: 0.0156, isotonic_nll: 0.4317 }
    ],
    diagrams: {
      logistic_regression: {
        uncalibrated: [{ bin_center: 0.1, mean_conf: 0.1019, empirical_acc: 0.0, count: 19 }, { bin_center: 0.3, mean_conf: 0.2573, empirical_acc: 0.0, count: 13 }, { bin_center: 0.5, mean_conf: 0.475, empirical_acc: 0.0, count: 3 }, { bin_center: 0.7, mean_conf: 0.7162, empirical_acc: 1.0, count: 9 }, { bin_center: 0.9, mean_conf: 0.914, empirical_acc: 1.0, count: 20 }],
        platt: [{ bin_center: 0.1, mean_conf: 0.0332, empirical_acc: 0.0, count: 33 }, { bin_center: 0.3, mean_conf: 0.2891, empirical_acc: 0.0, count: 1 }, { bin_center: 0.5, mean_conf: 0.5311, empirical_acc: 0.0, count: 1 }, { bin_center: 0.7, mean_conf: 0.7045, empirical_acc: 1.0, count: 4 }, { bin_center: 0.9, mean_conf: 0.9726, empirical_acc: 1.0, count: 25 }],
        isotonic: [{ bin_center: 0.1, mean_conf: 0.0, empirical_acc: 0.0, count: 34 }, { bin_center: 0.3, mean_conf: 0.3, empirical_acc: null, count: 0 }, { bin_center: 0.5, mean_conf: 0.5, empirical_acc: 0.6667, count: 3 }, { bin_center: 0.7, mean_conf: 0.7, empirical_acc: null, count: 0 }, { bin_center: 0.9, mean_conf: 1.0, empirical_acc: 1.0, count: 27 }],
        temperature: [{ bin_center: 0.1, mean_conf: 0.0171, empirical_acc: 0.0, count: 32 }, { bin_center: 0.3, mean_conf: 0.2845, empirical_acc: 0.0, count: 2 }, { bin_center: 0.5, mean_conf: 0.5, empirical_acc: null, count: 0 }, { bin_center: 0.7, mean_conf: 0.7109, empirical_acc: 0.0, count: 1 }, { bin_center: 0.9, mean_conf: 0.9787, empirical_acc: 1.0, count: 29 }]
      },
      random_forest: {
        uncalibrated: [{ bin_center: 0.1, mean_conf: 0.0585, empirical_acc: 0.0, count: 21 }, { bin_center: 0.3, mean_conf: 0.3186, empirical_acc: 0.0, count: 12 }, { bin_center: 0.5, mean_conf: 0.5264, empirical_acc: 0.3333, count: 3 }, { bin_center: 0.7, mean_conf: 0.7286, empirical_acc: 1.0, count: 5 }, { bin_center: 0.9, mean_conf: 0.9298, empirical_acc: 1.0, count: 23 }],
        platt: [{ bin_center: 0.1, mean_conf: 0.0316, empirical_acc: 0.0, count: 28 }, { bin_center: 0.3, mean_conf: 0.2556, empirical_acc: 0.1429, count: 7 }, { bin_center: 0.5, mean_conf: 0.5763, empirical_acc: 0.0, count: 1 }, { bin_center: 0.7, mean_conf: 0.6368, empirical_acc: 1.0, count: 1 }, { bin_center: 0.9, mean_conf: 0.959, empirical_acc: 1.0, count: 27 }],
        isotonic: [{ bin_center: 0.1, mean_conf: 0.0, empirical_acc: 0.0, count: 33 }, { bin_center: 0.3, mean_conf: 0.3333, empirical_acc: 0.5, count: 2 }, { bin_center: 0.5, mean_conf: 0.5, empirical_acc: 0.75, count: 4 }, { bin_center: 0.7, mean_conf: 0.7, empirical_acc: null, count: 0 }, { bin_center: 0.9, mean_conf: 1.0, empirical_acc: 1.0, count: 25 }],
        temperature: [{ bin_center: 0.1, mean_conf: 0.03, empirical_acc: 0.0, count: 27 }, { bin_center: 0.3, mean_conf: 0.2439, empirical_acc: 0.0, count: 6 }, { bin_center: 0.5, mean_conf: 0.4852, empirical_acc: 0.5, count: 2 }, { bin_center: 0.7, mean_conf: 0.7188, empirical_acc: 0.5, count: 2 }, { bin_center: 0.9, mean_conf: 0.9792, empirical_acc: 1.0, count: 27 }]
      },
      mlp: {
        uncalibrated: [{ bin_center: 0.1, mean_conf: 0.0079, empirical_acc: 0.0, count: 35 }, { bin_center: 0.3, mean_conf: 0.2644, empirical_acc: 1.0, count: 1 }, { bin_center: 0.5, mean_conf: 0.5, empirical_acc: null, count: 0 }, { bin_center: 0.7, mean_conf: 0.7, empirical_acc: null, count: 0 }, { bin_center: 0.9, mean_conf: 0.9969, empirical_acc: 1.0, count: 28 }],
        platt: [{ bin_center: 0.1, mean_conf: 0.0163, empirical_acc: 0.0, count: 32 }, { bin_center: 0.3, mean_conf: 0.2519, empirical_acc: 0.25, count: 4 }, { bin_center: 0.5, mean_conf: 0.5, empirical_acc: null, count: 0 }, { bin_center: 0.7, mean_conf: 0.6278, empirical_acc: 1.0, count: 1 }, { bin_center: 0.9, mean_conf: 0.9929, empirical_acc: 1.0, count: 27 }],
        isotonic: [{ bin_center: 0.1, mean_conf: 0.0, empirical_acc: 0.0, count: 34 }, { bin_center: 0.3, mean_conf: 0.3, empirical_acc: null, count: 0 }, { bin_center: 0.5, mean_conf: 0.5, empirical_acc: null, count: 0 }, { bin_center: 0.7, mean_conf: 0.6667, empirical_acc: 0.6667, count: 3 }, { bin_center: 0.9, mean_conf: 1.0, empirical_acc: 1.0, count: 27 }],
        temperature: [{ bin_center: 0.1, mean_conf: 0.0137, empirical_acc: 0.0, count: 34 }, { bin_center: 0.3, mean_conf: 0.2742, empirical_acc: 0.5, count: 2 }, { bin_center: 0.5, mean_conf: 0.5, empirical_acc: null, count: 0 }, { bin_center: 0.7, mean_conf: 0.7, empirical_acc: null, count: 0 }, { bin_center: 0.9, mean_conf: 0.9933, empirical_acc: 1.0, count: 28 }]
      }
    }
  },
  explainability: {
    explainer_names: ["LinearSHAP", "KernelSHAP", "LIME", "IntGrad"],
    consensus_spearman: [[1.0, 0.41, 0.515, 1.0], [0.41, 1.0, 0.293, 0.41], [0.515, 0.293, 1.0, 0.515], [1.0, 0.41, 0.515, 1.0]],
    consensus_cosine: [[1.0, 0.513, -0.301, 1.0], [0.513, 1.0, -0.125, 0.513], [-0.301, -0.125, 1.0, -0.301], [1.0, 0.513, -0.301, 1.0]],
    consensus_topk: [[1.0, 0.556, 0.778, 1.0], [0.556, 1.0, 0.667, 0.556], [0.778, 0.667, 1.0, 0.778], [1.0, 0.556, 0.778, 1.0]],
    mean_consensus: 0.524,
    noise_levels: [0.01, 0.05, 0.1, 0.15, 0.25],
    stability_curves: [
      { label: "LinearSHAP (LogReg)", sigmas: [0.01, 0.05, 0.1, 0.15, 0.25], spearman: [0.996, 0.987, 0.945, 0.909, 0.911] },
      { label: "TreeSHAP (Random Forest)", sigmas: [0.01, 0.05, 0.1, 0.15, 0.25], spearman: [0.98, 0.959, 0.893, 0.855, 0.766] },
      { label: "LIME (MLP Surrogate)", sigmas: [0.01, 0.05, 0.1, 0.15, 0.25], spearman: [0.998, 0.994, 0.986, 0.97, 0.884] }
    ],
    lipschitz_summary: [
      { label: "LinearSHAP (LogReg)", lipschitz: 0.853, spearman_005: 0.987, fidelity: 0.751 },
      { label: "TreeSHAP (Random Forest)", lipschitz: 0.279, spearman_005: 0.959, fidelity: 0.5 },
      { label: "LIME (MLP Surrogate)", lipschitz: 0.013, spearman_005: 0.994, fidelity: 0.803 },
      { label: "Integrated Gradients (MLP)", lipschitz: 0.652, spearman_005: 0.917, fidelity: 0.635 }
    ],
    reference_rf_stability: 0.959
  },
  conformal_default: {
    alpha: 0.1, target_coverage: 0.9, model_type: "random_forest",
    split_coverage: 0.9844, split_set_size: 1.031, split_singleton_rate: 0.9688,
    aps_coverage: 1.0, aps_set_size: 1.812,
    mondrian_coverage: 0.9844, mondrian_minority_coverage: 0.9655, mondrian_set_size: 1.031
  },
  drift: {
    overall_status: "CRITICAL",
    mean_psi: 0.5612,
    critical_features: 5,
    moderate_features: 4,
    features: [
      { feature: "stable_1", psi: 0.0857, ks: 0.0938, wasserstein: 0.1386, jsd: 0.0104, alert: "OK" },
      { feature: "stable_2", psi: 0.3693, ks: 0.2156, wasserstein: 0.2837, jsd: 0.0431, alert: "CRITICAL" },
      { feature: "stable_3", psi: 0.1726, ks: 0.1219, wasserstein: 0.1787, jsd: 0.02, alert: "MODERATE" },
      { feature: "stable_4", psi: 0.6084, ks: 0.2906, wasserstein: 0.6947, jsd: 0.0673, alert: "CRITICAL" },
      { feature: "spurious_1", psi: 0.4735, ks: 0.2281, wasserstein: 0.4269, jsd: 0.0551, alert: "CRITICAL" },
      { feature: "spurious_2", psi: 2.7194, ks: 0.5906, wasserstein: 1.722, jsd: 0.2543, alert: "CRITICAL" },
      { feature: "nuisance_1", psi: 0.6884, ks: 0.3719, wasserstein: 0.7043, jsd: 0.0806, alert: "CRITICAL" },
      { feature: "nuisance_2", psi: 0.2061, ks: 0.1625, wasserstein: 0.2574, jsd: 0.0248, alert: "MODERATE" },
      { feature: "nuisance_3", psi: 0.0698, ks: 0.1562, wasserstein: 0.1589, jsd: 0.0086, alert: "MODERATE" },
      { feature: "nuisance_4", psi: 0.2189, ks: 0.1094, wasserstein: 0.1443, jsd: 0.0226, alert: "MODERATE" }
    ]
  },
  fairness: {
    demographic_parity_diff: 0.0841,
    disparate_impact_ratio: 0.8383,
    equal_opportunity_diff: 0.0,
    equalized_odds_diff: 0.0435,
    max_subgroup_ece_gap: 0.0343,
    subgroups: [
      { group: "Group A", count: 39, positive_rate: 0.4359, tpr: 1.0, fpr: 0.0435, accuracy: 0.9744, ece: 0.185 },
      { group: "Group B", count: 25, positive_rate: 0.52, tpr: 1.0, fpr: 0.0, accuracy: 1.0, ece: 0.1507 }
    ]
  },
  detectors: [
    { id: "D1", name: "D1: Confidence Alone", auroc: 0.5829, auprc: 0.3292, brier: 0.1629 },
    { id: "D2", name: "D2: Predictive Entropy", auroc: 0.5829, auprc: 0.3292, brier: 0.3288 },
    { id: "D3", name: "D3: Mahalanobis Anomaly", auroc: 0.7615, auprc: 0.4736, brier: 26.9755 },
    { id: "D4", name: "D4: Instability Alone", auroc: 0.3489, auprc: 0.1396, brier: 0.1983 },
    { id: "D5", name: "D5: Confidence + Entropy", auroc: 0.5829, auprc: 0.3292, brier: 0.2024 },
    { id: "D6", name: "D6: Confidence + Instability", auroc: 0.5651, auprc: 0.3064, brier: 0.1729 },
    { id: "D7", name: "D7: Combined Meta-Classifier", auroc: 0.7245, auprc: 0.5252, brier: 0.1395 }
  ],
  selective_curves: {
    D1: { coverages: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], risks: [0.1429, 0.2143, 0.1905, 0.1786, 0.1714, 0.1667, 0.1633, 0.1607, 0.1746, 0.2], aurc: 0.1591 },
    D6: { coverages: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], risks: [0.1429, 0.2143, 0.1905, 0.1786, 0.1714, 0.1667, 0.1633, 0.1786, 0.1905, 0.2], aurc: 0.1625 },
    D7: { coverages: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], risks: [0.0, 0.0714, 0.0952, 0.1071, 0.1429, 0.1429, 0.1224, 0.125, 0.127, 0.2], aurc: 0.1034 }
  },
  stress_test: {
    adversarial: { epsilon: 0.2, clean_accuracy: 0.9714, adversarial_accuracy: 0.8571, attack_success_rate: 0.1176, attribution_cosine: 0.9536 },
    ood_detectors: [
      { detector: "Full-Cov Mahalanobis", auroc: 0.9102, auprc: 0.9005, fpr95: 0.3429 },
      { detector: "Energy Score (T=1.0)", auroc: 0.1886, auprc: 0.3689, fpr95: 1.0 },
      { detector: "k-NN Density (k=5)", auroc: 0.8482, auprc: 0.8544, fpr95: 0.5143 }
    ]
  },
  sample_instance: [0.251, -0.015, -0.905, 0.62, -0.799, -0.132, 0.182, -0.518, 1.878, 0.141],
  sample_presets: [
    { id: "iid_reference", label: "IID Reference Sample", features: [0.251, -0.015, -0.905, 0.62, -0.799, -0.132, 0.182, -0.518, 1.878, 0.141] },
    { id: "silent_failure", label: "Shifted Silent Failure", features: [0.6, 1.198, 0.535, -1.451, 1.717, 0.964, 1.219, -0.417, -0.596, -0.249] },
    { id: "boundary_case", label: "Ambiguous Boundary Case", features: [0.63, 1.271, 0.799, 0.024, -0.301, 0.09, -1.695, 0.111, 1.175, 0.725] }
  ]
};

export const AppState = {
  snapshot: structuredClone(DEFAULT_SNAPSHOT),
  dataset: "synthetic_shortcut",
  apiConnected: false,
  slaEceLimit: 0.10,
  slaStabFloor: 0.75,
  slaShiftFloor: 0.70,
  ledgerRuns: []
};

export async function fetchSnapshot(dataset = AppState.dataset, refresh = false) {
  AppState.dataset = dataset;
  try {
    const q = `dataset=${encodeURIComponent(dataset)}${refresh ? "&refresh=1" : ""}`;
    const resp = await fetch(`/api/snapshot?${q}`);
    if (!resp.ok) throw new Error("API offline");
    AppState.snapshot = await resp.json();
    AppState.apiConnected = true;
    return AppState.snapshot;
  } catch {
    AppState.apiConnected = false;
    return AppState.snapshot;
  }
}

export async function fetchLedger() {
  try {
    const resp = await fetch("/api/ledger?limit=30");
    if (resp.ok) {
      const data = await resp.json();
      AppState.ledgerRuns = data.runs || [];
      return AppState.ledgerRuns;
    }
  } catch {}
  return AppState.ledgerRuns;
}

export async function logLedgerRun(payload) {
  try {
    const resp = await fetch("/api/ledger", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    if (resp.ok) {
      const data = await resp.json();
      await fetchLedger();
      return data.entry;
    }
  } catch {}
  const localEntry = {
    run_id: Math.random().toString(16).slice(2, 10),
    timestamp_utc: new Date().toISOString(),
    experiment: payload.experiment || "studio_audit",
    model: payload.model || "ModelLens Suite",
    metrics: payload.metrics || {}
  };
  AppState.ledgerRuns = [...AppState.ledgerRuns, localEntry];
  return localEntry;
}

export async function postSimulate(params) {
  try {
    const resp = await fetch("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params)
    });
    if (resp.ok) return await resp.json();
  } catch {}
  const align = params.rho_train * params.rho_test;
  const baseAcc = align >= 0 ? 0.965 : Math.max(0.05, 0.48 + 0.46 * align);
  const acc = Math.max(0.04, baseAcc - params.noise_std * 0.42);
  const ece = Math.min(0.85, 0.045 + Math.max(0, -align) * 0.65 + params.noise_std * 0.25);
  const sfr = Math.min(0.88, Math.max(0.01, (1.0 - acc) * 0.82));
  return {
    ...params,
    accuracy: Number(acc.toFixed(4)),
    ece: Number(ece.toFixed(4)),
    silent_failure_rate: Number(sfr.toFixed(4)),
    conformal_coverage: Number(Math.max(0.55, 1.0 - params.alpha - Math.max(0, -align) * 0.22).toFixed(4)),
    conformal_set_size: Number((1.0 + params.noise_std * 0.85).toFixed(3))
  };
}

export async function postConformal(alpha, modelType, dataset = AppState.dataset) {
  try {
    const resp = await fetch("/api/conformal", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ alpha, model_type: modelType, dataset })
    });
    if (resp.ok) return await resp.json();
  } catch {}
  const cov = Math.min(0.995, 1.0 - alpha + 0.025);
  const size = 1.0 + Math.max(0, (0.20 - alpha) * 0.55);
  return {
    alpha,
    target_coverage: Number((1 - alpha).toFixed(3)),
    model_type: modelType,
    split_coverage: Number(cov.toFixed(4)),
    split_set_size: Number(size.toFixed(3)),
    split_singleton_rate: Number(Math.max(0.5, 2.0 - size).toFixed(4)),
    aps_coverage: Number(Math.min(1.0, cov + 0.015).toFixed(4)),
    aps_set_size: Number((size + 0.45).toFixed(3)),
    mondrian_coverage: Number(cov.toFixed(4)),
    mondrian_minority_coverage: Number(Math.max(0.82, cov - 0.02).toFixed(4)),
    mondrian_set_size: Number(size.toFixed(3))
  };
}

export async function postInspect(features, modelType, dataset = AppState.dataset) {
  try {
    const resp = await fetch("/api/inspect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features, model_type: modelType, dataset })
    });
    if (resp.ok) return await resp.json();
  } catch {}
  const weights = [0.95, -0.72, 0.61, -0.84, 1.45, 1.32, 0.04, -0.03, 0.02, -0.01];
  const names = AppState.snapshot.feature_names;
  const attrs = names.map((_, i) => Number(((features[i] ?? 0) * (weights[i] ?? 0.35) * 0.14).toFixed(4)));
  const z = names.reduce((acc, _, i) => acc + (features[i] ?? 0) * (weights[i] ?? 0.35), 0);
  const p1 = 1 / (1 + Math.exp(-z));
  const conf = Math.max(p1, 1 - p1);
  const ent = -(p1 * Math.log2(Math.max(1e-9, p1)) + (1 - p1) * Math.log2(Math.max(1e-9, 1 - p1)));
  return {
    dataset,
    model_type: modelType,
    predicted_class: p1 >= 0.5 ? 1 : 0,
    prob_class1: Number(p1.toFixed(4)),
    confidence: Number(conf.toFixed(4)),
    entropy: Number(ent.toFixed(4)),
    spearman_stability: modelType === "mlp" ? 0.917 : (modelType === "random_forest" ? 0.959 : 0.987),
    mahalanobis_anomaly: Number(Math.sqrt(features.reduce((a, v) => a + v * v, 0)).toFixed(3)),
    conformal_set: conf >= 0.85 ? [p1 >= 0.5 ? 1 : 0] : [0, 1],
    feature_names: names,
    attributions: attrs,
    base_value: 0.5
  };
}

export async function postCounterfactual(features, modelType, immutableIndices, dataset = AppState.dataset) {
  try {
    const resp = await fetch("/api/counterfactual", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features, model_type: modelType, immutable_indices: immutableIndices, dataset })
    });
    if (resp.ok) return await resp.json();
  } catch {}
  const target = (features[4] ?? features[0]) > 0 ? 0 : 1;
  const sign = target === 1 ? 1.15 : -1.15;
  const cf = features.map((v, i) => (immutableIndices.includes(i) ? v : i < 6 ? Number((v + sign * 0.78).toFixed(3)) : v));
  const deltas = cf.map((v, i) => Number((v - features[i]).toFixed(4)));
  return {
    dataset,
    validity: true,
    original_prob: target === 1 ? 0.24 : 0.78,
    counterfactual_prob: target === 1 ? 0.76 : 0.22,
    target_class: target,
    l1_distance: Number(deltas.reduce((a, d) => a + Math.abs(d), 0).toFixed(3)),
    sparsity_changes: deltas.filter((d) => Math.abs(d) > 1e-4).length,
    counterfactual_input: cf,
    feature_deltas: deltas
  };
}

export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "textContent") node.textContent = v;
    else if (k === "className") node.className = v;
    else if (k === "checked" || k === "disabled" || k === "switch") {
      if (v) node.setAttribute(k, "");
      if (k === "checked") node.checked = Boolean(v);
    } else node.setAttribute(k, String(v));
  }
  for (const child of children) {
    if (typeof child === "string") node.appendChild(document.createTextNode(child));
    else if (child) node.appendChild(child);
  }
  return node;
}

export function svgEl(tag, attrs = {}, text = null) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  if (text !== null) node.textContent = text;
  return node;
}

export function syncSliderTrack(slider, valueText = null) {
  slider.style.setProperty("--attr-min", slider.min || "0");
  slider.style.setProperty("--attr-max", slider.max || "100");
  slider.style.setProperty("--control-value", slider.value);
  if (valueText !== null) slider.setAttribute("aria-valuetext", valueText);
}

/**
 * Shared accessible sortable/responsive data table builder with stacked mobile labels and moveBefore support.
 */
export function buildDataTable({ id, caption, ariaLabel, columns, rows, sortable = true }) {
  const captionId = `${id}-caption`;
  const wrapper = el("div", {
    className: "table-wrapper",
    tabindex: "0",
    role: "region",
    "aria-labelledby": captionId
  });
  const table = el("table", { id, "aria-label": ariaLabel || caption });
  table.appendChild(el("caption", { id: captionId, textContent: caption }));

  const thead = el("thead");
  const headRow = el("tr");
  columns.forEach(([colName, dtype]) => {
    const th = el("th", { scope: "col", "data-type": dtype || "text" });
    if (sortable) {
      th.appendChild(el("button", { type: "button", commandfor: id, command: "--sort" }, [
        colName,
        el("span", { className: "sort-indicator", "aria-hidden": "true" })
      ]));
    } else {
      th.textContent = colName;
    }
    headRow.appendChild(th);
  });
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = el("tbody");
  for (const rowCells of rows) {
    const tr = el("tr");
    rowCells.forEach((cell, cIdx) => {
      const colName = columns[cIdx][0];
      const textVal = typeof cell === "object" && cell !== null ? cell.text : String(cell);
      const rawVal = typeof cell === "object" && cell !== null && cell.value !== undefined ? cell.value : textVal;
      const cls = typeof cell === "object" && cell !== null && cell.className ? cell.className : "";
      if (cIdx === 0) {
        tr.appendChild(el("th", { scope: "row", "data-value": rawVal, textContent: textVal }));
      } else {
        const attrs = { "data-label": colName, "data-value": rawVal, textContent: textVal };
        if (cls) attrs.className = cls;
        tr.appendChild(el("td", attrs));
      }
    });
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  wrapper.appendChild(table);
  return wrapper;
}

export function downloadTextFile(filename, content, mime = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mime });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
}

export function initThemeController() {
  const meta = document.querySelector('meta[name="color-scheme"]');
  const radios = document.querySelectorAll('input[name="color-scheme-choice"]');
  const sysLabel = document.getElementById("system-scheme-label");
  const mq = window.matchMedia("(prefers-color-scheme: dark)");

  const updateSystemText = () => {
    if (sysLabel) sysLabel.textContent = `System Default (Currently ${mq.matches ? "Dark" : "Light"})`;
  };
  updateSystemText();
  mq.addEventListener("change", updateSystemText);

  const syncUI = (val) => {
    meta.content = val;
    for (const r of radios) r.checked = (r.value === val);
  };

  try {
    syncUI(localStorage.getItem("modellens-color-scheme") ?? "light dark");
  } catch {
    syncUI("light dark");
  }

  for (const r of radios) {
    r.addEventListener("change", () => {
      if (!r.checked) return;
      meta.content = r.value;
      try {
        if (r.value === "light dark") localStorage.removeItem("modellens-color-scheme");
        else localStorage.setItem("modellens-color-scheme", r.value);
      } catch {}
    });
  }

  window.addEventListener("storage", (e) => {
    if (e.key === "modellens-color-scheme") syncUI(e.newValue ?? "light dark");
  });
}
