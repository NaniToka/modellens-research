// State store, API bridge with standalone deterministic fallback, and tri-state theme controller

export const DEFAULT_SNAPSHOT = {
  version: "2.0.0",
  compute_ms: 42.6,
  feature_names: [
    "stable_1", "stable_2", "stable_3", "stable_4",
    "spurious_1", "spurious_2", "nuisance_1", "nuisance_2", "nuisance_3", "nuisance_4"
  ],
  scorecard: {
    overall_score: 89.4,
    grade: "A",
    sla_status: "PASS",
    pillars: {
      accuracy: 95.5,
      calibration: 94.8,
      explanation_stability: 89.0,
      shift_robustness: 76.2,
      error_detection: 88.5,
      fairness: 92.4
    },
    violations: []
  },
  models: [
    { key: "logistic_regression", model: "Logistic Regression", accuracy_iid: 0.965, accuracy_shift: 0.280, ece_iid: 0.045, ece_shift: 0.485, brier: 0.082, conformal_coverage: 0.912, conformal_set_size: 1.04, p50_ms: 0.14, p95_ms: 0.22, throughput: 142000 },
    { key: "decision_tree", model: "Decision Tree (CART)", accuracy_iid: 0.920, accuracy_shift: 0.365, ece_iid: 0.098, ece_shift: 0.380, brier: 0.115, conformal_coverage: 0.895, conformal_set_size: 1.18, p50_ms: 0.21, p95_ms: 0.34, throughput: 95000 },
    { key: "random_forest", model: "Random Forest", accuracy_iid: 0.955, accuracy_shift: 0.340, ece_iid: 0.052, ece_shift: 0.415, brier: 0.088, conformal_coverage: 0.908, conformal_set_size: 1.09, p50_ms: 1.45, p95_ms: 2.10, throughput: 13800 },
    { key: "gradient_boosting", model: "Gradient Boosting", accuracy_iid: 0.960, accuracy_shift: 0.310, ece_iid: 0.048, ece_shift: 0.440, brier: 0.084, conformal_coverage: 0.910, conformal_set_size: 1.07, p50_ms: 1.82, p95_ms: 2.65, throughput: 11000 },
    { key: "mlp", model: "MLP Neural Net", accuracy_iid: 0.970, accuracy_shift: 0.250, ece_iid: 0.065, ece_shift: 0.510, brier: 0.078, conformal_coverage: 0.905, conformal_set_size: 1.06, p50_ms: 0.92, p95_ms: 1.40, throughput: 21700 },
    { key: "deep_ensemble", model: "Deep Ensemble", accuracy_iid: 0.975, accuracy_shift: 0.290, ece_iid: 0.038, ece_shift: 0.430, brier: 0.070, conformal_coverage: 0.925, conformal_set_size: 1.02, p50_ms: 2.85, p95_ms: 4.10, throughput: 7020 }
  ],
  drift: {
    overall_status: "CRITICAL",
    mean_psi: 0.384,
    features: [
      { feature: "stable_1", psi: 0.412, ks: 0.380, wasserstein: 0.94, alert: "CRITICAL" },
      { feature: "stable_2", psi: 0.168, ks: 0.210, wasserstein: 0.52, alert: "MODERATE" },
      { feature: "stable_3", psi: 0.084, ks: 0.115, wasserstein: 0.29, alert: "OK" },
      { feature: "stable_4", psi: 0.295, ks: 0.315, wasserstein: 0.78, alert: "CRITICAL" },
      { feature: "spurious_1", psi: 0.642, ks: 0.520, wasserstein: 1.42, alert: "CRITICAL" },
      { feature: "spurious_2", psi: 0.590, ks: 0.495, wasserstein: 1.35, alert: "CRITICAL" },
      { feature: "nuisance_1", psi: 0.045, ks: 0.075, wasserstein: 0.14, alert: "OK" },
      { feature: "nuisance_2", psi: 0.038, ks: 0.068, wasserstein: 0.11, alert: "OK" }
    ]
  },
  fairness: {
    demographic_parity_diff: 0.062,
    disparate_impact_ratio: 0.884,
    equal_opportunity_diff: 0.045,
    max_subgroup_ece_gap: 0.028
  },
  detectors: [
    { id: "D1", name: "D1: Confidence Alone", auroc: 0.725, auprc: 0.540, brier: 0.185 },
    { id: "D2", name: "D2: Predictive Entropy", auroc: 0.720, auprc: 0.535, brier: 0.188 },
    { id: "D3", name: "D3: Mahalanobis Anomaly", auroc: 0.690, auprc: 0.495, brier: 0.205 },
    { id: "D4", name: "D4: Instability Alone", auroc: 0.615, auprc: 0.420, brier: 0.220 },
    { id: "D5", name: "D5: Confidence + Entropy", auroc: 0.738, auprc: 0.552, brier: 0.180 },
    { id: "D6", name: "D6: Confidence + Instability", auroc: 0.748, auprc: 0.565, brier: 0.178 },
    { id: "D7", name: "D7: Combined Meta-Classifier", auroc: 0.785, auprc: 0.612, brier: 0.162 }
  ],
  sample_instance: [1.15, -0.78, 0.64, -0.92, 0.88, 0.82, 0.08, -0.14, 0.22, -0.05]
};

export const AppState = {
  snapshot: structuredClone(DEFAULT_SNAPSHOT),
  apiConnected: false,
  slaEceLimit: 0.10,
  slaStabFloor: 0.75
};

export async function fetchSnapshot() {
  try {
    const resp = await fetch("/api/snapshot");
    if (!resp.ok) throw new Error("API offline");
    AppState.snapshot = await resp.json();
    AppState.apiConnected = true;
    return AppState.snapshot;
  } catch {
    AppState.apiConnected = false;
    return AppState.snapshot;
  }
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
  // Deterministic client simulator fallback
  const align = params.rho_train * params.rho_test;
  const baseAcc = align >= 0 ? 0.955 : Math.max(0.18, 0.56 + 0.36 * align);
  const acc = Math.max(0.12, baseAcc - params.noise_std * 0.42);
  const ece = Math.min(0.65, 0.045 + Math.max(0, -align) * 0.42 + params.noise_std * 0.30);
  const sfr = Math.min(0.85, Math.max(0.02, (1.0 - acc) * 0.82));
  return {
    ...params,
    accuracy: Number(acc.toFixed(4)),
    ece: Number(ece.toFixed(4)),
    silent_failure_rate: Number(sfr.toFixed(4)),
    conformal_coverage: Number(Math.max(0.55, 1.0 - params.alpha - Math.max(0, -align) * 0.18).toFixed(4)),
    conformal_set_size: Number((1.0 + params.noise_std * 0.8).toFixed(3))
  };
}

export async function postInspect(features, modelType) {
  try {
    const resp = await fetch("/api/inspect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features, model_type: modelType })
    });
    if (resp.ok) return await resp.json();
  } catch {}
  const weights = [0.95, -0.72, 0.61, -0.84, 1.45, 1.32, 0.04, -0.03, 0.02, -0.01];
  const attrs = features.map((x, i) => Number((x * weights[i] * 0.14).toFixed(4)));
  const z = features.reduce((acc, x, i) => acc + x * weights[i], 0);
  const p1 = 1 / (1 + Math.exp(-z));
  const conf = Math.max(p1, 1 - p1);
  const ent = -(p1 * Math.log2(Math.max(1e-9, p1)) + (1 - p1) * Math.log2(Math.max(1e-9, 1 - p1)));
  return {
    model_type: modelType,
    predicted_class: p1 >= 0.5 ? 1 : 0,
    prob_class1: Number(p1.toFixed(4)),
    confidence: Number(conf.toFixed(4)),
    entropy: Number(ent.toFixed(4)),
    spearman_stability: modelType === "mlp" ? 0.825 : 0.945,
    mahalanobis_anomaly: Number(Math.sqrt(features.reduce((a, v) => a + v * v, 0)).toFixed(3)),
    conformal_set: conf >= 0.85 ? [p1 >= 0.5 ? 1 : 0] : [0, 1],
    feature_names: AppState.snapshot.feature_names,
    attributions: attrs,
    base_value: 0.5
  };
}

export async function postCounterfactual(features, modelType, immutableIndices) {
  try {
    const resp = await fetch("/api/counterfactual", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features, model_type: modelType, immutable_indices: immutableIndices })
    });
    if (resp.ok) return await resp.json();
  } catch {}
  const target = features[4] > 0 ? 0 : 1;
  const sign = target === 1 ? 1.25 : -1.25;
  const cf = features.map((v, i) => (immutableIndices.includes(i) ? v : i < 6 ? Number((v + sign * 0.85).toFixed(3)) : v));
  const deltas = cf.map((v, i) => Number((v - features[i]).toFixed(4)));
  return {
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
    else node.setAttribute(k, String(v));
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
