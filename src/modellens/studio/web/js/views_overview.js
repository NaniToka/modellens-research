import { AppState, buildDataTable, el, svgEl } from "./state.js";

function buildRadarSvg(pillars) {
  const keys = Object.keys(pillars);
  const w = 480, h = 320, cx = 240, cy = 162, r = 98;
  const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Six-pillar Trustworthiness Radar Chart" });
  svg.appendChild(svgEl("title", {}, "Six-Pillar Enterprise Trustworthiness Profile"));

  for (const ring of [0.25, 0.5, 0.75, 1.0]) {
    const pts = keys.map((_, i) => {
      const a = -Math.PI / 2 + (2 * Math.PI * i) / keys.length;
      return `${(cx + r * ring * Math.cos(a)).toFixed(1)},${(cy + r * ring * Math.sin(a)).toFixed(1)}`;
    }).join(" ");
    svg.appendChild(svgEl("polygon", {
      points: pts, fill: "none", stroke: "currentColor", "stroke-opacity": "0.18", "stroke-width": "1"
    }));
    if (ring === 0.5 || ring === 1.0) {
      svg.appendChild(svgEl("text", {
        x: cx + 4, y: (cy - r * ring - 3).toFixed(1), "font-size": "9", fill: "var(--text-muted)"
      }, `${Math.round(ring * 100)}`));
    }
  }

  const dataPts = [];
  const vertices = [];
  keys.forEach((k, i) => {
    const a = -Math.PI / 2 + (2 * Math.PI * i) / keys.length;
    const cosA = Math.cos(a), sinA = Math.sin(a);
    svg.appendChild(svgEl("line", {
      x1: cx, y1: cy, x2: (cx + r * cosA).toFixed(1), y2: (cy + r * sinA).toFixed(1),
      stroke: "currentColor", "stroke-opacity": "0.24", "stroke-width": "1"
    }));
    const raw = Math.max(0, Math.min(100, pillars[k]));
    const v = raw / 100;
    const px = cx + r * v * cosA;
    const py = cy + r * v * sinA;
    dataPts.push(`${px.toFixed(1)},${py.toFixed(1)}`);
    vertices.push([px, py, raw]);

    const lx = cx + (r + 22) * cosA;
    const ly = cy + (r + 18) * sinA;
    const anchor = Math.abs(cosA) < 0.25 ? "middle" : (cosA > 0 ? "start" : "end");
    svg.appendChild(svgEl("text", {
      x: lx.toFixed(1), y: ly.toFixed(1), "font-size": "10", "font-weight": "650",
      fill: "currentColor", "text-anchor": anchor
    }, `${k.replace(/_/g, " ").toUpperCase()} (${raw.toFixed(0)})`));
  });

  svg.appendChild(svgEl("polygon", {
    points: dataPts.join(" "),
    fill: "var(--brand-primary)", "fill-opacity": "0.28",
    stroke: "var(--brand-primary)", "stroke-width": "2.4"
  }));

  for (const [vx, vy] of vertices) {
    svg.appendChild(svgEl("circle", {
      cx: vx.toFixed(1), cy: vy.toFixed(1), r: "3.8",
      fill: "var(--brand-primary)", stroke: "var(--bg-surface)", "stroke-width": "1.5"
    }));
  }
  return svg;
}

export function renderOverview() {
  const container = document.getElementById("view-overview");
  container.replaceChildren();
  const snap = AppState.snapshot;
  const models = snap.models;
  const rfRef = models.find(m => m.key === "random_forest") || models[0];
  const stabRef = snap.explainability?.reference_rf_stability ?? 0.90;
  const d1 = snap.detectors.find(d => d.id === "D1") || snap.detectors[0];
  const d7 = snap.detectors.find(d => d.id === "D7") || snap.detectors[snap.detectors.length - 1];
  const aurocGain = d7.auroc - d1.auroc;
  const shiftRatio = rfRef.accuracy_shift / Math.max(0.01, rfRef.accuracy_iid);

  // Dynamically evaluate governance SLA checks using Settings thresholds
  const slaItems = [
    [`Calibration ECE <= ${AppState.slaEceLimit.toFixed(2)}`, `${rfRef.ece_iid.toFixed(3)} (${rfRef.model})`, rfRef.ece_iid <= AppState.slaEceLimit ? "PASS" : "FAIL"],
    [`Explanation Stability >= ${AppState.slaStabFloor.toFixed(2)}`, `Spearman ${stabRef.toFixed(3)} (TreeSHAP)`, stabRef >= AppState.slaStabFloor ? "PASS" : "FAIL"],
    [`Shift Retention >= ${(AppState.slaShiftFloor * 100).toFixed(0)}%`, `${(shiftRatio * 100).toFixed(1)}% retained`, shiftRatio >= AppState.slaShiftFloor ? "PASS" : "FAIL"],
    ["Conformal 90% Coverage >= 88%", `${(rfRef.conformal_coverage * 100).toFixed(1)}% empirical`, rfRef.conformal_coverage >= 0.88 ? "PASS" : "WARN"],
    ["Fairness 4/5ths Impact >= 0.80", `DI Ratio ${snap.fairness.disparate_impact_ratio.toFixed(3)}`, snap.fairness.disparate_impact_ratio >= 0.80 ? "PASS" : "FAIL"],
    ["D7 Error Detector Gain", `${aurocGain >= 0 ? "+" : ""}${aurocGain.toFixed(3)} AUROC vs D1`, aurocGain > 0 ? "PASS" : "WARN"]
  ];

  const fails = slaItems.filter(([, , st]) => st === "FAIL").length;
  const warns = slaItems.filter(([, , st]) => st === "WARN").length;
  const computedSla = fails > 0 ? "FAIL" : (warns > 0 ? "WARN" : "PASS");

  // Sync Hero Trust Badge
  const heroVal = document.getElementById("hero-score-val");
  const heroPill = document.getElementById("hero-grade-pill");
  if (heroVal) heroVal.textContent = snap.scorecard.overall_score.toFixed(1);
  if (heroPill) {
    const icon = computedSla === "PASS" ? "✓" : (computedSla === "WARN" ? "⚠" : "✕");
    heroPill.textContent = `${icon} Grade ${snap.scorecard.grade} · SLA ${computedSla}`;
    heroPill.setAttribute("data-sla", computedSla);
  }

  // KPI Grid
  const kpiGrid = el("div", { className: "kpi-grid" });
  const kpis = [
    ["Peak IID Accuracy", `${(Math.max(...models.map(m => m.accuracy_iid)) * 100).toFixed(1)}%`, `Domain: ${snap.dataset}`],
    ["Best Shift Retention", `${(Math.max(...models.map(m => m.accuracy_shift)) * 100).toFixed(1)}%`, "Worst-case distribution shift eval"],
    ["Lowest Calibration ECE", `${Math.min(...models.map(m => m.ece_iid)).toFixed(3)}`, "Pre-calibration best architecture"],
    ["Conformal 90% Coverage", `${(rfRef.conformal_coverage * 100).toFixed(1)}%`, `Mean Set Size: ${rfRef.conformal_set_size}`],
    ["D7 Error Detector AUROC", d7.auroc.toFixed(3), `${aurocGain >= 0 ? "+" : ""}${aurocGain.toFixed(3)} over D1 (${d1.auroc.toFixed(3)})`],
    ["Audit Compute Latency", `${snap.compute_ms} ms`, `${models.length} architectures profiled end-to-end`]
  ];
  for (const [title, val, sub] of kpis) {
    kpiGrid.appendChild(el("div", { className: "kpi-card" }, [
      el("span", { className: "kpi-title", textContent: title }),
      el("strong", { className: "kpi-value", textContent: val }),
      el("span", { className: "kpi-sub", textContent: sub })
    ]));
  }
  container.appendChild(kpiGrid);

  // Two-col radar + SLA gates
  const twoCol = el("div", { className: "two-col-grid" });
  const radarCard = el("div", { className: "surface-card" }, [
    el("div", { className: "card-header" }, [
      el("h2", { textContent: "Trustworthiness Pillar Profile" }),
      el("span", { className: "sla-badge", "data-sla": computedSla, textContent: `${computedSla} · ${snap.scorecard.overall_score}/100` })
    ]),
    el("div", { className: "svg-frame" }, [buildRadarSvg(snap.scorecard.pillars)])
  ]);

  const slaList = el("ul", { style: "list-style:none; padding:0; display:flex; flex-direction:column; gap:0.55rem;" });
  for (const [label, metric, state] of slaItems) {
    const icon = state === "PASS" ? "✓" : (state === "WARN" ? "⚠" : "✕");
    slaList.appendChild(el("li", {
      style: "display:flex; justify-content:space-between; align-items:center; padding:0.5rem 0.75rem; border:1px solid var(--border-subtle); border-radius:var(--radius-sm);"
    }, [
      el("div", {}, [
        el("strong", { style: "font-size:0.88rem;", textContent: label }),
        el("div", { style: "font-size:0.78rem; color:var(--text-muted);", textContent: metric })
      ]),
      el("span", { className: "sla-badge", "data-sla": state, textContent: `${icon} ${state}` })
    ]));
  }
  const slaCard = el("div", { className: "surface-card" }, [
    el("div", { className: "card-header" }, [
      el("h2", { textContent: "Governance SLA Gates" }),
      el("button", { type: "button", className: "btn-secondary", command: "show-modal", commandfor: "case-study-dialog", textContent: "Inspect Silent Failure" })
    ]),
    slaList
  ]);

  twoCol.appendChild(radarCard);
  twoCol.appendChild(slaCard);
  container.appendChild(twoCol);

  const tableEl = buildDataTable({
    id: "benchmark-matrix-table",
    caption: "Cross-Architecture Reliability, Calibration & Latency Benchmark",
    columns: [
      ["Model Family", "text"],
      ["IID Acc", "number"],
      ["Shift Acc", "number"],
      ["IID ECE", "number"],
      ["Brier", "number"],
      ["Conformal Cov", "number"],
      ["p50 (ms)", "number"],
      ["Throughput (/s)", "number"]
    ],
    rows: models.map(m => [
      { value: m.model, text: m.model },
      { value: m.accuracy_iid, text: `${(m.accuracy_iid * 100).toFixed(1)}%` },
      { value: m.accuracy_shift, text: `${(m.accuracy_shift * 100).toFixed(1)}%` },
      { value: m.ece_iid, text: m.ece_iid.toFixed(3) },
      { value: m.brier, text: m.brier.toFixed(3) },
      { value: m.conformal_coverage, text: `${(m.conformal_coverage * 100).toFixed(1)}%` },
      { value: m.p50_ms, text: m.p50_ms.toFixed(3) },
      { value: m.throughput, text: Math.round(m.throughput).toLocaleString() }
    ])
  });
  container.appendChild(el("div", { className: "surface-card" }, [tableEl]));
}
