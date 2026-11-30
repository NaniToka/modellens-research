import { AppState, el, svgEl, postSimulate } from "./state.js";

function buildDriftHeatmapSvg(features) {
  const w = 480, h = 250, ox = 125, barMax = 240;
  const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Covariate Feature Drift PSI Heatmap" });
  const maxPsi = Math.max(0.35, ...features.map(f => f.psi));

  features.slice(0, 8).forEach((f, idx) => {
    const y = 26 + idx * 27;
    const color = f.alert === "CRITICAL" ? "var(--status-fail)" : (f.alert === "MODERATE" ? "var(--status-warn)" : "var(--brand-primary)");
    const bw = Math.max(6, (f.psi / maxPsi) * barMax);
    svg.appendChild(svgEl("text", { x: 14, y: y + 13, "font-size": "11", fill: "currentColor" }, f.feature));
    svg.appendChild(svgEl("rect", { x: ox, y: y, width: bw.toFixed(1), height: 17, fill: color, rx: "3" }));
    svg.appendChild(svgEl("text", { x: (ox + bw + 8).toFixed(1), y: y + 13, "font-size": "10.5", "font-weight": "700", fill: color }, `PSI ${f.psi.toFixed(3)} (${f.alert})`));
  });
  return svg;
}

export function renderShortcutDriftView() {
  const container = document.getElementById("view-shortcut");
  container.replaceChildren();
  const snap = AppState.snapshot;

  const rhoTrainInput = el("input", { id: "sim-rho-train", type: "range", min: "0.0", max: "0.95", step: "0.05", value: "0.85" });
  const rhoTestInput = el("input", { id: "sim-rho-test", type: "range", min: "-0.95", max: "0.95", step: "0.05", value: "-0.85" });
  const noiseInput = el("input", { id: "sim-noise", type: "range", min: "0.0", max: "0.50", step: "0.05", value: "0.10" });

  const lblTrain = el("span", { textContent: "+0.85" });
  const lblTest = el("span", { textContent: "-0.85" });
  const lblNoise = el("span", { textContent: "0.10" });

  const kpiOut = el("div", { className: "kpi-grid" });
  const updateKpis = (res) => {
    kpiOut.replaceChildren();
    for (const [t, v, s] of [
      ["Evaluated Accuracy", `${(res.accuracy * 100).toFixed(1)}%`, res.accuracy < 0.60 ? "✕ Shortcut collapse detected" : "✓ Generalization preserved"],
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
    lblTrain.textContent = (rt >= 0 ? "+" : "") + rt.toFixed(2);
    lblTest.textContent = (rv >= 0 ? "+" : "") + rv.toFixed(2);
    lblNoise.textContent = ns.toFixed(2);
    clearTimeout(simTimer);
    simTimer = setTimeout(async () => {
      const res = await postSimulate({ rho_train: rt, rho_test: rv, noise_std: ns, alpha: 0.10 });
      updateKpis(res);
    }, 90);
  };

  rhoTrainInput.addEventListener("input", triggerSim);
  rhoTestInput.addEventListener("input", triggerSim);
  noiseInput.addEventListener("input", triggerSim);

  container.appendChild(el("div", { className: "surface-card" }, [
    el("div", { className: "card-header" }, [
      el("h2", { textContent: "Interactive Shortcut Reversal & Perturbation Simulator" }),
      el("button", { type: "button", className: "btn-secondary", command: "show-modal", commandfor: "case-study-dialog", textContent: "Inspect Stable-Yet-Wrong Counterexample" })
    ]),
    el("div", { className: "control-grid" }, [
      el("div", { className: "slider-control" }, [el("div", { className: "slider-header" }, [el("label", { for: "sim-rho-train", textContent: "Train Spurious Correlation" }), lblTrain]), rhoTrainInput]),
      el("div", { className: "slider-control" }, [el("div", { className: "slider-header" }, [el("label", { for: "sim-rho-test", textContent: "Test Spurious Correlation" }), lblTest]), rhoTestInput]),
      el("div", { className: "slider-control" }, [el("div", { className: "slider-header" }, [el("label", { for: "sim-noise", textContent: "Gaussian Noise Sigma" }), lblNoise]), noiseInput])
    ]),
    kpiOut
  ]));
  triggerSim();

  // Drift Monitor Card
  container.appendChild(el("div", { className: "surface-card" }, [
    el("div", { className: "card-header" }, [
      el("h2", { textContent: "Multivariate Covariate Drift Monitor (PSI, KS, Wasserstein-1)" }),
      el("span", { className: "sla-badge", "data-sla": snap.drift.overall_status === "CRITICAL" ? "FAIL" : "PASS", textContent: `✕ ${snap.drift.overall_status} · Mean PSI ${snap.drift.mean_psi}` })
    ]),
    el("div", { className: "svg-frame" }, [buildDriftHeatmapSvg(snap.drift.features)])
  ]));
}
