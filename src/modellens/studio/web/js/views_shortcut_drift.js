import { AppState, buildDataTable, el, postSimulate, svgEl, syncSliderTrack } from "./state.js";

function buildDriftHeatmapSvg(features, metricKey = "psi") {
  const shown = features.slice(0, 10);
  const w = 500, rowH = 26, h = Math.max(220, 44 + shown.length * rowH), ox = 122, barMax = 245;
  const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": `Covariate Feature Drift ${metricKey.toUpperCase()} Chart` });
  svg.appendChild(svgEl("title", {}, `Covariate Drift Breakdown (${metricKey.toUpperCase()})`));

  const vals = shown.map(f => f[metricKey] ?? f.psi);
  const maxVal = Math.max(metricKey === "psi" ? 0.35 : 0.25, ...vals);

  if (metricKey === "psi") {
    for (const [thresh, lbl, col] of [[0.10, "WARN 0.10", "var(--status-warn)"], [0.25, "CRIT 0.25", "var(--status-fail)"]]) {
      const tx = ox + Math.min(barMax, (thresh / maxVal) * barMax);
      svg.appendChild(svgEl("line", { x1: tx.toFixed(1), y1: 18, x2: tx.toFixed(1), y2: h - 18, stroke: col, "stroke-dasharray": "3", "stroke-opacity": "0.65" }));
      svg.appendChild(svgEl("text", { x: tx.toFixed(1), y: 14, "font-size": "8.5", fill: col, "text-anchor": "middle" }, lbl));
    }
  }

  shown.forEach((f, idx) => {
    const y = 26 + idx * rowH;
    const val = f[metricKey] ?? f.psi;
    const color = f.alert === "CRITICAL" ? "var(--status-fail)" : (f.alert === "MODERATE" ? "var(--status-warn)" : "var(--brand-primary)");
    const bw = Math.max(4, (val / maxVal) * barMax);
    svg.appendChild(svgEl("text", { x: 12, y: y + 13, "font-size": "10.5", "font-weight": "600", fill: "currentColor" }, f.feature));
    svg.appendChild(svgEl("rect", { x: ox, y: y, width: bw.toFixed(1), height: 16, fill: color, rx: "3" }));
    svg.appendChild(svgEl("text", {
      x: (ox + bw + 8).toFixed(1), y: y + 12.5, "font-size": "10", "font-weight": "700", fill: color
    }, `${val.toFixed(3)} (${f.alert})`));
  });
  return svg;
}

export function renderShortcutDriftView() {
  const container = document.getElementById("view-shortcut");
  container.replaceChildren();
  const snap = AppState.snapshot;

  const rhoTrainInput = el("input", { id: "sim-rho-train", type: "range", min: "0.0", max: "0.95", step: "0.05", value: "0.85" });
  const rhoTestInput = el("input", { id: "sim-rho-test", type: "range", min: "-0.95", max: "0.95", step: "0.05", value: "-0.85" });
  const noiseInput = el("input", { id: "sim-noise", type: "range", min: "0.0", max: "0.60", step: "0.05", value: "0.10" });

  const lblTrain = el("span", { textContent: "+0.85" });
  const lblTest = el("span", { textContent: "-0.85" });
  const lblNoise = el("span", { textContent: "0.10" });

  const kpiOut = el("div", { className: "kpi-grid" });
  const updateKpis = (res) => {
    kpiOut.replaceChildren();
    for (const [t, v, s] of [
      ["Evaluated Accuracy", `${(res.accuracy * 100).toFixed(1)}%`, res.accuracy < 0.65 ? "✕ Shortcut collapse detected" : "✓ Generalization preserved"],
      ["Silent Failure Rate", `${(res.silent_failure_rate * 100).toFixed(1)}%`, "High-confidence errors (>= 0.85)"],
      ["Evaluated ECE", res.ece.toFixed(3), "Calibration error under shift"],
      ["Conformal Coverage", `${(res.conformal_coverage * 100).toFixed(1)}%`, `Mean Set Size: ${res.conformal_set_size}`]
    ]) {
      kpiOut.appendChild(el("div", { className: "kpi-card" }, [
        el("span", { className: "kpi-title", textContent: t }),
        el("strong", { className: "kpi-value", textContent: v }),
        el("span", { className: "kpi-sub", textContent: s })
      ]));
    }
  };

  let simTimer = null;
  const triggerSim = () => {
    const rt = parseFloat(rhoTrainInput.value);
    const rv = parseFloat(rhoTestInput.value);
    const ns = parseFloat(noiseInput.value);
    const tTxt = (rt >= 0 ? "+" : "") + rt.toFixed(2);
    const vTxt = (rv >= 0 ? "+" : "") + rv.toFixed(2);
    const nTxt = ns.toFixed(2);
    lblTrain.textContent = tTxt;
    lblTest.textContent = vTxt;
    lblNoise.textContent = nTxt;
    syncSliderTrack(rhoTrainInput, tTxt);
    syncSliderTrack(rhoTestInput, vTxt);
    syncSliderTrack(noiseInput, nTxt);
    clearTimeout(simTimer);
    simTimer = setTimeout(async () => {
      const res = await postSimulate({ rho_train: rt, rho_test: rv, noise_std: ns, alpha: 0.10 });
      updateKpis(res);
    }, 85);
  };

  rhoTrainInput.addEventListener("input", triggerSim);
  rhoTestInput.addEventListener("input", triggerSim);
  noiseInput.addEventListener("input", triggerSim);

  const presetToolbar = el("div", { className: "card-toolbar" });
  for (const [lbl, rt, rv, ns] of [
    ["Severe Reversal (-0.90)", 0.90, -0.90, 0.10],
    ["Decorrelated Shift (0.00)", 0.85, 0.00, 0.15],
    ["IID Baseline (+0.85)", 0.85, 0.85, 0.05]
  ]) {
    const btn = el("button", { type: "button", className: "btn-secondary", textContent: lbl });
    btn.addEventListener("click", () => {
      rhoTrainInput.value = String(rt);
      rhoTestInput.value = String(rv);
      noiseInput.value = String(ns);
      triggerSim();
    });
    presetToolbar.appendChild(btn);
  }
  presetToolbar.appendChild(el("button", {
    type: "button", className: "btn-secondary", command: "show-modal", commandfor: "case-study-dialog",
    textContent: "Inspect Counterexample"
  }));

  container.appendChild(el("div", { className: "surface-card" }, [
    el("div", { className: "card-header" }, [
      el("h2", { textContent: "Interactive Shortcut Reversal & Perturbation Simulator" }),
      presetToolbar
    ]),
    el("div", { className: "control-grid" }, [
      el("div", { className: "slider-control" }, [el("div", { className: "slider-header" }, [el("label", { for: "sim-rho-train", textContent: "Train Spurious Correlation" }), lblTrain]), rhoTrainInput]),
      el("div", { className: "slider-control" }, [el("div", { className: "slider-header" }, [el("label", { for: "sim-rho-test", textContent: "Test Spurious Correlation" }), lblTest]), rhoTestInput]),
      el("div", { className: "slider-control" }, [el("div", { className: "slider-header" }, [el("label", { for: "sim-noise", textContent: "Gaussian Noise Sigma" }), lblNoise]), noiseInput])
    ]),
    kpiOut
  ]));
  triggerSim();

  // Drift Monitor Card with metric switcher + detailed table
  const driftMetricSelect = el("select", { id: "drift-metric-select", "aria-label": "Drift metric selector" }, [
    el("option", { value: "psi", textContent: "Population Stability Index (PSI)" }),
    el("option", { value: "ks", textContent: "Two-Sample KS Statistic" }),
    el("option", { value: "wasserstein", textContent: "Wasserstein-1 Earth Mover" }),
    el("option", { value: "jsd", textContent: "Jensen-Shannon Divergence" })
  ]);
  const driftMount = el("div", { className: "svg-frame" });
  const renderDriftSvg = () => driftMount.replaceChildren(buildDriftHeatmapSvg(snap.drift.features, driftMetricSelect.value));
  driftMetricSelect.addEventListener("change", renderDriftSvg);
  renderDriftSvg();

  const driftStatusIcon = snap.drift.overall_status === "HEALTHY" ? "✓" : (snap.drift.overall_status === "MODERATE" ? "⚠" : "✕");
  const driftSlaState = snap.drift.overall_status === "HEALTHY" ? "PASS" : (snap.drift.overall_status === "MODERATE" ? "WARN" : "FAIL");

  const driftTable = buildDataTable({
    id: "feature-drift-table",
    caption: "Per-Feature Multivariate Covariate Drift Telemetry",
    columns: [
      ["Feature", "text"],
      ["PSI", "number"],
      ["KS Stat", "number"],
      ["Wasserstein-1", "number"],
      ["JS Div", "number"],
      ["Alert Status", "text"]
    ],
    rows: snap.drift.features.map(f => [
      { value: f.feature, text: f.feature },
      { value: f.psi, text: f.psi.toFixed(4) },
      { value: f.ks, text: f.ks.toFixed(4) },
      { value: f.wasserstein, text: f.wasserstein.toFixed(4) },
      { value: f.jsd ?? 0, text: (f.jsd ?? 0).toFixed(4) },
      { value: f.alert, text: f.alert, className: f.alert === "CRITICAL" ? "delta-neg" : (f.alert === "OK" ? "delta-pos" : "") }
    ])
  });

  container.appendChild(el("div", { className: "surface-card" }, [
    el("div", { className: "card-header" }, [
      el("h2", { textContent: "Multivariate Covariate Drift Monitor" }),
      el("div", { className: "card-toolbar" }, [
        driftMetricSelect,
        el("span", { className: "sla-badge", "data-sla": driftSlaState, textContent: `${driftStatusIcon} ${snap.drift.overall_status} · Mean PSI ${snap.drift.mean_psi.toFixed(3)}` })
      ])
    ]),
    driftMount,
    driftTable
  ]));
}
