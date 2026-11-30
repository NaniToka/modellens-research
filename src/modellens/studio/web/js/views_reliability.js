import { AppState, buildDataTable, el, svgEl, syncSliderTrack } from "./state.js";

function interpolateRiskAtTau(curve, tau) {
  const covs = curve.coverages;
  const risks = curve.risks;
  for (let i = 0; i < covs.length; i++) {
    if (covs[i] >= tau) {
      if (i === 0) return risks[0];
      const t = (tau - covs[i - 1]) / Math.max(1e-6, covs[i] - covs[i - 1]);
      return risks[i - 1] + t * (risks[i] - risks[i - 1]);
    }
  }
  return risks[risks.length - 1] ?? 0;
}

function buildSelectiveCurveSvg(curves, tau) {
  const w = 460, h = 280, ox = 54, oy = 230, pw = 365, ph = 160;
  const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Selective Risk versus Coverage Tradeoff Curve" });
  svg.appendChild(svgEl("title", {}, "Selective Risk vs Coverage Curve (D1 vs D6 vs D7)"));

  svg.appendChild(svgEl("line", { x1: ox, y1: oy, x2: ox + pw, y2: oy, stroke: "currentColor", "stroke-opacity": "0.35" }));
  svg.appendChild(svgEl("line", { x1: ox, y1: oy, x2: ox, y2: oy - ph, stroke: "currentColor", "stroke-opacity": "0.35" }));

  const allRisks = [...(curves.D1?.risks || [0.2]), ...(curves.D7?.risks || [0.2])];
  const maxRisk = Math.max(0.25, ...allRisks) * 1.1;

  for (const covTick of [0.2, 0.4, 0.6, 0.8, 1.0]) {
    const cx = ox + covTick * pw;
    svg.appendChild(svgEl("text", { x: cx.toFixed(1), y: oy + 16, "font-size": "9.5", fill: "var(--text-muted)", "text-anchor": "middle" }, `${Math.round(covTick * 100)}%`));
  }
  for (const rFrac of [0, 0.5, 1.0]) {
    const ry = oy - rFrac * ph;
    const rVal = rFrac * maxRisk;
    svg.appendChild(svgEl("text", { x: ox - 8, y: ry + 4, "font-size": "9.5", fill: "var(--text-muted)", "text-anchor": "end" }, `${(rVal * 100).toFixed(0)}%`));
  }

  const plotLine = (curve, color, width, dash = null) => {
    if (!curve) return;
    const pts = curve.coverages.map((c, i) => {
      const px = ox + c * pw;
      const py = oy - (curve.risks[i] / maxRisk) * ph;
      return `${px.toFixed(1)},${py.toFixed(1)}`;
    }).join(" ");
    const attrs = { fill: "none", stroke: color, "stroke-width": String(width), points: pts };
    if (dash) attrs["stroke-dasharray"] = dash;
    svg.appendChild(svgEl("polyline", attrs));
  };

  plotLine(curves.D1, "var(--status-warn)", 2.2, "4");
  plotLine(curves.D6, "var(--brand-accent)", 2.0, "2");
  plotLine(curves.D7, "var(--brand-primary)", 2.8);

  const tx = ox + tau * pw;
  svg.appendChild(svgEl("line", { x1: tx.toFixed(1), y1: oy, x2: tx.toFixed(1), y2: oy - ph, stroke: "var(--text-primary)", "stroke-width": "1.6", "stroke-dasharray": "3" }));
  svg.appendChild(svgEl("text", { x: ox + 10, y: 20, "font-size": "10", fill: "var(--brand-primary)", "font-weight": "700" }, `― D7 Combined (AURC ${(curves.D7?.aurc ?? 0).toFixed(4)})`));
  svg.appendChild(svgEl("text", { x: ox + 10, y: 35, "font-size": "10", fill: "var(--brand-accent)", "font-weight": "650" }, `┄ D6 Conf+Instability (AURC ${(curves.D6?.aurc ?? 0).toFixed(4)})`));
  svg.appendChild(svgEl("text", { x: ox + 10, y: 50, "font-size": "10", fill: "var(--status-warn)", "font-weight": "650" }, `┄ D1 Confidence Alone (AURC ${(curves.D1?.aurc ?? 0).toFixed(4)})`));
  return svg;
}

export function renderReliabilityView() {
  const container = document.getElementById("view-reliability");
  container.replaceChildren();
  const snap = AppState.snapshot;
  const curves = snap.selective_curves || {
    D1: { coverages: [0.2, 0.5, 0.8, 1.0], risks: [0.15, 0.17, 0.17, 0.20], aurc: 0.16 },
    D7: { coverages: [0.2, 0.5, 0.8, 1.0], risks: [0.06, 0.12, 0.12, 0.20], aurc: 0.10 }
  };

  const tauSlider = el("input", { id: "tau-cov-slider", type: "range", min: "0.20", max: "1.00", step: "0.05", value: "0.70" });
  const tauVal = el("span", { textContent: "70% Acceptance Coverage" });
  syncSliderTrack(tauSlider, "70% Acceptance Coverage");

  const svgMount = el("div", { className: "svg-frame" });
  const riskKpis = el("div", { className: "kpi-grid" });

  const updateAtTau = () => {
    const t = parseFloat(tauSlider.value);
    const label = `${(t * 100).toFixed(0)}% Acceptance Coverage`;
    tauVal.textContent = label;
    syncSliderTrack(tauSlider, label);
    svgMount.replaceChildren(buildSelectiveCurveSvg(curves, t));

    const r1 = interpolateRiskAtTau(curves.D1, t);
    const r7 = interpolateRiskAtTau(curves.D7, t);
    const red = r1 > 1e-6 ? ((r1 - r7) / r1) * 100 : 0;

    riskKpis.replaceChildren();
    for (const [title, val, sub] of [
      ["D7 Selective Risk @ tau", `${(r7 * 100).toFixed(1)}%`, `AURC = ${(curves.D7?.aurc ?? 0).toFixed(4)}`],
      ["D1 Baseline Risk @ tau", `${(r1 * 100).toFixed(1)}%`, `AURC = ${(curves.D1?.aurc ?? 0).toFixed(4)}`],
      ["Risk Reduction vs D1", `${red >= 0 ? "-" : "+"}${Math.abs(red).toFixed(1)}%`, `${((1 - t) * 100).toFixed(0)}% escalated to human review`]
    ]) {
      riskKpis.appendChild(el("div", { className: "kpi-card" }, [
        el("span", { className: "kpi-title", textContent: title }),
        el("strong", { className: "kpi-value", textContent: val }),
        el("span", { className: "kpi-sub", textContent: sub })
      ]));
    }
  };
  tauSlider.addEventListener("input", updateAtTau);
  updateAtTau();

  const detTable = buildDataTable({
    id: "detectors-benchmark-table",
    caption: "Error Detector Benchmarks (D1 - D7) on Out-of-Calib Regimes",
    columns: [
      ["Detector Signal", "text"],
      ["AUROC", "number"],
      ["AUPRC", "number"],
      ["Brier Score", "number"]
    ],
    rows: snap.detectors.map(d => [
      { value: d.name, text: d.name },
      { value: d.auroc, text: d.auroc.toFixed(4) },
      { value: d.auprc, text: d.auprc.toFixed(4) },
      { value: d.brier, text: d.brier.toFixed(4) }
    ])
  });

  const twoCol = el("div", { className: "two-col-grid" }, [
    el("div", { className: "surface-card" }, [
      el("h2", { textContent: "Selective Prediction Risk-Coverage Curve" }),
      el("div", { className: "slider-control" }, [
        el("div", { className: "slider-header" }, [el("label", { for: "tau-cov-slider", textContent: "Operating Acceptance Coverage" }), tauVal]),
        tauSlider
      ]),
      riskKpis,
      svgMount
    ]),
    el("div", { className: "surface-card" }, [
      el("h2", { textContent: "Explanation-Reliability Coupling Benchmarks" }),
      el("p", {
        style: "font-size:0.86rem; color:var(--text-secondary);",
        textContent: "Compares individual and fused reliability features (entropy, confidence gap, prediction volatility, SHAP instability, Mahalanobis distance)."
      }),
      detTable
    ])
  ]);
  container.appendChild(twoCol);
}
