import { AppState, buildDataTable, el, postConformal, svgEl, syncSliderTrack } from "./state.js";

function buildReliabilityDiagramSvg(uncalBins, calBins, rowInfo, calMethod) {
  const w = 460, h = 295, ox = 52, oy = 240, pw = 360, ph = 185;
  const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Calibration Reliability Diagram" });
  svg.appendChild(svgEl("title", {}, `${rowInfo.model}: Uncalibrated vs ${calMethod} Reliability Diagram`));

  svg.appendChild(svgEl("line", { x1: ox, y1: oy, x2: ox + pw, y2: oy, stroke: "currentColor", "stroke-opacity": "0.35" }));
  svg.appendChild(svgEl("line", { x1: ox, y1: oy, x2: ox, y2: oy - ph, stroke: "currentColor", "stroke-opacity": "0.35" }));
  svg.appendChild(svgEl("line", { x1: ox, y1: oy, x2: ox + pw, y2: oy - ph, stroke: "currentColor", "stroke-dasharray": "4", "stroke-opacity": "0.45" }));

  for (const tick of [0.0, 0.5, 1.0]) {
    const ty = oy - tick * ph;
    svg.appendChild(svgEl("text", { x: ox - 8, y: ty + 4, "font-size": "9.5", fill: "var(--text-muted)", "text-anchor": "end" }, tick.toFixed(1)));
  }

  const slotW = pw / 5;
  const barW = 22;
  for (let idx = 0; idx < 5; idx++) {
    const u = uncalBins[idx] || { bin_center: 0.1 + idx * 0.2, empirical_acc: null, count: 0 };
    const c = calBins[idx] || { bin_center: 0.1 + idx * 0.2, empirical_acc: null, count: 0 };
    const cx = ox + idx * slotW + slotW * 0.5;

    if (u.empirical_acc !== null) {
      const hu = Math.max(3, u.empirical_acc * ph);
      svg.appendChild(svgEl("rect", {
        x: (cx - barW - 2).toFixed(1), y: (oy - hu).toFixed(1), width: barW, height: hu.toFixed(1),
        fill: "var(--status-fail)", "fill-opacity": "0.62", rx: "2"
      }));
    }
    if (c.empirical_acc !== null) {
      const hc = Math.max(3, c.empirical_acc * ph);
      svg.appendChild(svgEl("rect", {
        x: (cx + 2).toFixed(1), y: (oy - hc).toFixed(1), width: barW, height: hc.toFixed(1),
        fill: "var(--brand-primary)", "fill-opacity": "0.88", rx: "2"
      }));
    }
    svg.appendChild(svgEl("text", {
      x: cx.toFixed(1), y: oy + 16, "font-size": "10", fill: "currentColor", "text-anchor": "middle"
    }, u.bin_center.toFixed(1)));
    svg.appendChild(svgEl("text", {
      x: cx.toFixed(1), y: oy + 29, "font-size": "8.5", fill: "var(--text-muted)", "text-anchor": "middle"
    }, `n=${c.count}`));
  }

  const calEce = rowInfo[`${calMethod}_ece`] ?? rowInfo.isotonic_ece;
  svg.appendChild(svgEl("text", { x: ox + 10, y: 20, "font-size": "10.5", "font-weight": "700", fill: "var(--status-fail)" },
    `■ Uncalibrated (ECE ${rowInfo.uncalibrated_ece.toFixed(3)})`));
  svg.appendChild(svgEl("text", { x: ox + 10, y: 36, "font-size": "10.5", "font-weight": "700", fill: "var(--brand-primary)" },
    `■ ${calMethod.toUpperCase()} Calibrated (ECE ${calEce.toFixed(3)})`));
  svg.appendChild(svgEl("text", { x: ox + pw * 0.5, y: h - 6, "font-size": "9.5", fill: "var(--text-muted)", "text-anchor": "middle" },
    "Confidence Bin Center (Dashed line = Perfect Calibration)"));
  return svg;
}

export function renderCalibrationLab() {
  const container = document.getElementById("view-calibration");
  container.replaceChildren();
  const snap = AppState.snapshot;
  const calData = snap.calibration;
  const calRows = calData.table;

  const modelKeysWithDiag = calRows.filter(r => calData.diagrams[r.key]);
  const modelSelect = el("select", { id: "cal-model-select", "aria-label": "Select model for reliability diagram" },
    modelKeysWithDiag.map(r => el("option", { value: r.key, textContent: r.model }))
  );
  if (calData.diagrams.random_forest) modelSelect.value = "random_forest";

  const methodSelect = el("select", { id: "cal-method-select", "aria-label": "Select calibration technique" }, [
    el("option", { value: "isotonic", textContent: "Isotonic Regression (PAVA)" }),
    el("option", { value: "platt", textContent: "Platt Scaling (Logistic)" }),
    el("option", { value: "temperature", textContent: "Temperature Scaling" })
  ]);

  const diagMount = el("div", { className: "svg-frame" });
  const diagCallout = el("div", { className: "audit-callout" });

  const redrawDiagram = () => {
    const key = modelSelect.value;
    const method = methodSelect.value;
    const row = calRows.find(r => r.key === key) || calRows[0];
    const diagSet = calData.diagrams[key] || Object.values(calData.diagrams)[0];
    const uncal = diagSet.uncalibrated;
    const calBins = diagSet[method] || diagSet.isotonic;
    diagMount.replaceChildren(buildReliabilityDiagramSvg(uncal, calBins, row, method));
    const afterEce = row[`${method}_ece`] ?? row.isotonic_ece;
    const delta = row.uncalibrated_ece - afterEce;
    const pct = row.uncalibrated_ece > 0 ? (delta / row.uncalibrated_ece) * 100 : 0;
    diagCallout.textContent = delta >= 0
      ? `✓ ${method.toUpperCase()} reduced ${row.model} ECE from ${row.uncalibrated_ece.toFixed(4)} to ${afterEce.toFixed(4)} (${pct.toFixed(1)}% improvement).`
      : `⚠ ${row.model} small calibration sample increased ECE to ${afterEce.toFixed(4)}; use Isotonic or Platt on larger calib splits.`;
  };
  modelSelect.addEventListener("change", redrawDiagram);
  methodSelect.addEventListener("change", redrawDiagram);
  redrawDiagram();

  const diagCard = el("div", { className: "surface-card" }, [
    el("div", { className: "card-header" }, [
      el("h2", { textContent: "Reliability Diagram Explorer" }),
      el("div", { className: "card-toolbar" }, [modelSelect, methodSelect])
    ]),
    diagCallout,
    diagMount
  ]);

  // Real Conformal Prediction Explorer querying /api/conformal
  const cpDef = snap.conformal_default || { alpha: 0.10, split_coverage: 0.90, mondrian_minority_coverage: 0.89, split_set_size: 1.05, aps_coverage: 0.94, aps_set_size: 1.4 };
  const alphaSlider = el("input", {
    id: "cp-alpha-slider", type: "range", min: "0.05", max: "0.35", step: "0.05", value: String(cpDef.alpha ?? 0.10)
  });
  const alphaVal = el("span", { textContent: `${(cpDef.alpha ?? 0.10).toFixed(2)} (Target ${((1 - (cpDef.alpha ?? 0.10)) * 100).toFixed(0)}%)` });
  syncSliderTrack(alphaSlider, alphaVal.textContent);

  const cpModelSelect = el("select", { id: "cp-model-select", "aria-label": "Conformal base classifier" },
    snap.models.map(m => el("option", { value: m.key, textContent: m.model }))
  );
  cpModelSelect.value = cpDef.model_type || "random_forest";
  const cpSummary = el("div", { className: "kpi-grid" });

  const renderConformalKpis = (res) => {
    cpSummary.replaceChildren();
    const targetPct = (res.target_coverage * 100).toFixed(0);
    for (const [t, v, s] of [
      ["Split Conformal Coverage", `${(res.split_coverage * 100).toFixed(1)}%`, `Guarantee >= ${targetPct}% · Singleton ${(res.split_singleton_rate * 100).toFixed(0)}%`],
      ["APS Cumulative Set Cov", `${(res.aps_coverage * 100).toFixed(1)}%`, `Adaptive |C(x)| = ${res.aps_set_size}`],
      ["Mondrian Minority Cov", `${(res.mondrian_minority_coverage * 100).toFixed(1)}%`, `Mean Set |C(x)| = ${res.split_set_size}`]
    ]) {
      cpSummary.appendChild(el("div", { className: "kpi-card" }, [
        el("span", { className: "kpi-title", textContent: t }),
        el("strong", { className: "kpi-value", textContent: v }),
        el("span", { className: "kpi-sub", textContent: s })
      ]));
    }
  };
  renderConformalKpis(cpDef);

  let cpTimer = null;
  const triggerConformal = () => {
    const a = parseFloat(alphaSlider.value);
    const txt = `${a.toFixed(2)} (Target ${((1 - a) * 100).toFixed(0)}%)`;
    alphaVal.textContent = txt;
    syncSliderTrack(alphaSlider, txt);
    clearTimeout(cpTimer);
    cpTimer = setTimeout(async () => {
      const res = await postConformal(a, cpModelSelect.value, snap.dataset);
      renderConformalKpis(res);
    }, 90);
  };
  alphaSlider.addEventListener("input", triggerConformal);
  cpModelSelect.addEventListener("change", triggerConformal);

  const cpCard = el("div", { className: "surface-card" }, [
    el("div", { className: "card-header" }, [
      el("h2", { textContent: "Distribution-Free Conformal Prediction Explorer" }),
      cpModelSelect
    ]),
    el("div", { className: "slider-control" }, [
      el("div", { className: "slider-header" }, [
        el("label", { for: "cp-alpha-slider", textContent: "Miscoverage Tolerance (alpha)" }),
        alphaVal
      ]),
      alphaSlider
    ]),
    cpSummary
  ]);

  const twoCol = el("div", { className: "two-col-grid" }, [diagCard, cpCard]);
  container.appendChild(twoCol);

  const tableEl = buildDataTable({
    id: "calibration-benchmark-table",
    caption: "Post-Hoc Probability Calibration Comparison (Fitted on Calib Split)",
    columns: [
      ["Model", "text"],
      ["Uncalibrated ECE", "number"],
      ["Platt ECE", "number"],
      ["Isotonic ECE", "number"],
      ["Temp Scale ECE", "number"],
      ["Temp (T)", "number"],
      ["Isotonic Brier", "number"],
      ["Isotonic NLL", "number"]
    ],
    rows: calRows.map(r => [
      { value: r.model, text: r.model },
      { value: r.uncalibrated_ece, text: r.uncalibrated_ece.toFixed(4) },
      { value: r.platt_ece, text: r.platt_ece.toFixed(4) },
      { value: r.isotonic_ece, text: r.isotonic_ece.toFixed(4) },
      { value: r.temperature_ece, text: r.temperature_ece.toFixed(4) },
      { value: r.temperature_val, text: r.temperature_val.toFixed(3) },
      { value: r.isotonic_brier, text: r.isotonic_brier.toFixed(4) },
      { value: r.isotonic_nll, text: r.isotonic_nll.toFixed(4) }
    ])
  });
  container.appendChild(el("div", { className: "surface-card" }, [tableEl]));
}
