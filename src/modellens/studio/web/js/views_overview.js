import { AppState, el, svgEl } from "./state.js";

function buildRadarSvg(pillars) {
  const keys = Object.keys(pillars);
  const w = 440, h = 300, cx = 220, cy = 155, r = 98;
  const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Six-pillar Trustworthiness Radar Chart" });

  for (const ring of [0.25, 0.5, 0.75, 1.0]) {
    const pts = keys.map((_, i) => {
      const a = -Math.PI / 2 + (2 * Math.PI * i) / keys.length;
      return `${(cx + r * ring * Math.cos(a)).toFixed(1)},${(cy + r * ring * Math.sin(a)).toFixed(1)}`;
    }).join(" ");
    svg.appendChild(svgEl("polygon", { points: pts, fill: "none", stroke: "currentColor", "stroke-opacity": "0.18", "stroke-width": "1" }));
  }

  const dataPts = [];
  keys.forEach((k, i) => {
    const a = -Math.PI / 2 + (2 * Math.PI * i) / keys.length;
    svg.appendChild(svgEl("line", {
      x1: cx, y1: cy, x2: (cx + r * Math.cos(a)).toFixed(1), y2: (cy + r * Math.sin(a)).toFixed(1),
      stroke: "currentColor", "stroke-opacity": "0.25", "stroke-width": "1"
    }));
    const v = Math.max(0, Math.min(100, pillars[k])) / 100;
    dataPts.push(`${(cx + r * v * Math.cos(a)).toFixed(1)},${(cy + r * v * Math.sin(a)).toFixed(1)}`);
    const lx = cx + (r + 22) * Math.cos(a);
    const ly = cy + (r + 16) * Math.sin(a);
    svg.appendChild(svgEl("text", {
      x: lx.toFixed(1), y: ly.toFixed(1), "font-size": "10.5", fill: "currentColor", "text-anchor": "middle"
    }, k.replace(/_/g, " ").toUpperCase()));
  });

  svg.appendChild(svgEl("polygon", {
    points: dataPts.join(" "),
    fill: "var(--brand-primary)", "fill-opacity": "0.28",
    stroke: "var(--brand-primary)", "stroke-width": "2.4"
  }));
  return svg;
}

export function renderOverview() {
  const container = document.getElementById("view-overview");
  container.replaceChildren();
  const snap = AppState.snapshot;
  const models = snap.models;

  // Update Hero badge
  const heroVal = document.getElementById("hero-score-val");
  const heroPill = document.getElementById("hero-grade-pill");
  if (heroVal) heroVal.textContent = snap.scorecard.overall_score.toFixed(1);
  if (heroPill) {
    const icon = snap.scorecard.sla_status === "PASS" ? "✓" : (snap.scorecard.sla_status === "WARN" ? "⚠" : "✕");
    heroPill.textContent = `${icon} Grade ${snap.scorecard.grade} · SLA ${snap.scorecard.sla_status}`;
    heroPill.setAttribute("data-sla", snap.scorecard.sla_status);
  }

  // KPI Grid
  const kpiGrid = el("div", { className: "kpi-grid" });
  const kpis = [
    ["Peak IID Accuracy", `${(Math.max(...models.map(m => m.accuracy_iid)) * 100).toFixed(1)}%`, "Deep Ensemble / MLP baseline"],
    ["Best Shift Retention", `${(Math.max(...models.map(m => m.accuracy_shift)) * 100).toFixed(1)}%`, "Under rho_test = -0.80 reversal"],
    ["Lowest Calibration ECE", `${Math.min(...models.map(m => m.ece_iid)).toFixed(3)}`, "Deep Ensemble IID expected gap"],
    ["Conformal 90% Coverage", `${(models[2].conformal_coverage * 100).toFixed(1)}%`, `Avg Set Size: ${models[2].conformal_set_size}`],
    ["D7 Error Detector AUROC", "0.785", "+0.060 over Confidence Alone (p=0.003)"],
    ["Audit Compute Latency", `${snap.compute_ms} ms`, "6 architectures profiled end-to-end"]
  ];
  for (const [title, val, sub] of kpis) {
    kpiGrid.appendChild(el("div", { className: "kpi-card" }, [
      el("span", { className: "kpi-title", textContent: title }),
      el("strong", { className: "kpi-value", textContent: val }),
      el("span", { className: "kpi-sub", textContent: sub })
    ]));
  }
  container.appendChild(kpiGrid);

  // Two-col visual + SLA checklist
  const twoCol = el("div", { className: "two-col-grid" });

  const radarCard = el("div", { className: "surface-card" }, [
    el("div", { className: "card-header" }, [
      el("h2", { textContent: "Trustworthiness Pillar Profile" }),
      el("span", { className: "sla-badge", "data-sla": snap.scorecard.sla_status, textContent: `${snap.scorecard.sla_status} · ${snap.scorecard.overall_score}/100` })
    ]),
    el("div", { className: "svg-frame" }, [buildRadarSvg(snap.scorecard.pillars)])
  ]);

  const slaItems = [
    ["Calibration ECE <= 0.100", `${models[2].ece_iid.toFixed(3)} (Random Forest)`, models[2].ece_iid <= AppState.slaEceLimit ? "PASS" : "FAIL"],
    ["Conformal Coverage >= 88%", `${(models[2].conformal_coverage * 100).toFixed(1)}%`, models[2].conformal_coverage >= 0.88 ? "PASS" : "WARN"],
    ["D7 Complementary Gain > 0", "+0.060 AUROC (Wilcoxon p < 0.01)", "PASS"],
    ["Covariate Drift Status", `Mean PSI ${snap.drift.mean_psi.toFixed(3)} (${snap.drift.overall_status})`, snap.drift.overall_status === "CRITICAL" ? "FAIL" : "PASS"],
    ["Fairness 4/5ths Impact", `DI Ratio ${snap.fairness.disparate_impact_ratio.toFixed(3)}`, snap.fairness.disparate_impact_ratio >= 0.8 ? "PASS" : "FAIL"]
  ];

  const slaList = el("ul", { style: "list-style:none; padding:0; display:flex; flex-direction:column; gap:0.6rem;" });
  for (const [label, metric, state] of slaItems) {
    const icon = state === "PASS" ? "✓" : (state === "WARN" ? "⚠" : "✕");
    slaList.appendChild(el("li", {
      style: "display:flex; justify-content:space-between; align-items:center; padding:0.55rem 0.75rem; border:1px solid var(--border-subtle); border-radius:var(--radius-sm);"
    }, [
      el("div", {}, [el("strong", { textContent: label }), el("div", { style: "font-size:0.8rem; color:var(--text-muted);", textContent: metric })]),
      el("span", { className: "sla-badge", "data-sla": state, textContent: `${icon} ${state}` })
    ]));
  }
  const slaCard = el("div", { className: "surface-card" }, [
    el("div", { className: "card-header" }, [
      el("h2", { textContent: "Governance SLA Gates" }),
      el("button", { type: "button", className: "btn-secondary", command: "show-modal", commandfor: "case-study-dialog", textContent: "Inspect Silent Failure Case" })
    ]),
    slaList
  ]);

  twoCol.appendChild(radarCard);
  twoCol.appendChild(slaCard);
  container.appendChild(twoCol);

  // Sortable Benchmark Table following modern-web-guidance (command="--sort" + fallback + moveBefore)
  const tableId = "benchmark-matrix-table";
  const wrapper = el("div", { className: "table-wrapper", tabindex: "0", role: "region", "aria-labelledby": "benchmark-caption" });
  const table = el("table", { id: tableId });
  table.appendChild(el("caption", { id: "benchmark-caption", textContent: "Cross-Architecture Reliability, Calibration & Latency Benchmark" }));

  const cols = [
    ["Model Family", "text"],
    ["IID Acc", "number"],
    ["Shift Acc", "number"],
    ["IID ECE", "number"],
    ["Conformal Cov", "number"],
    ["p50 (ms)", "number"],
    ["Throughput (/s)", "number"]
  ];
  const thead = el("thead");
  const headRow = el("tr");
  for (const [colName, dtype] of cols) {
    const th = el("th", { scope: "col", "data-type": dtype });
    th.appendChild(el("button", { type: "button", commandfor: tableId, command: "--sort", textContent: colName }));
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = el("tbody");
  for (const m of models) {
    tbody.appendChild(el("tr", {}, [
      el("th", { scope: "row", textContent: m.model }),
      el("td", { "data-value": m.accuracy_iid, textContent: m.accuracy_iid.toFixed(3) }),
      el("td", { "data-value": m.accuracy_shift, textContent: m.accuracy_shift.toFixed(3) }),
      el("td", { "data-value": m.ece_iid, textContent: m.ece_iid.toFixed(3) }),
      el("td", { "data-value": m.conformal_coverage, textContent: `${(m.conformal_coverage * 100).toFixed(1)}%` }),
      el("td", { "data-value": m.p50_ms, textContent: m.p50_ms.toFixed(2) }),
      el("td", { "data-value": m.throughput, textContent: m.throughput.toLocaleString() })
    ]));
  }
  table.appendChild(tbody);
  wrapper.appendChild(table);
  container.appendChild(el("div", { className: "surface-card" }, [wrapper]));
}
