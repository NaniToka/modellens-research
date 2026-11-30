import { el, svgEl } from "./state.js";

function buildConsensusSvg() {
  const names = ["LinearSHAP", "KernelSHAP", "TreeSHAP", "LIME", "IntGrad"];
  const mat = [
    [1.00, 0.96, 0.89, 0.87, 0.91],
    [0.96, 1.00, 0.91, 0.89, 0.90],
    [0.89, 0.91, 1.00, 0.84, 0.82],
    [0.87, 0.89, 0.84, 1.00, 0.85],
    [0.91, 0.90, 0.82, 0.85, 1.00]
  ];
  const w = 440, h = 290, cell = 42, ox = 110, oy = 50;
  const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Multi-Explainer Spearman Consensus Matrix" });

  names.forEach((n, i) => {
    svg.appendChild(svgEl("text", { x: ox - 8, y: oy + i * cell + 25, "font-size": "10.5", fill: "currentColor", "text-anchor": "end" }, n));
    svg.appendChild(svgEl("text", { x: ox + i * cell + cell / 2, y: oy - 10, "font-size": "10", fill: "currentColor", "text-anchor": "middle" }, n.slice(0, 6)));
    names.forEach((_, j) => {
      const val = mat[i][j];
      const op = (0.2 + (val - 0.7) * 2.2).toFixed(2);
      svg.appendChild(svgEl("rect", {
        x: ox + j * cell + 2, y: oy + i * cell + 2, width: cell - 4, height: cell - 4,
        fill: "var(--brand-primary)", "fill-opacity": Math.max(0.15, Math.min(0.95, op)), rx: "4"
      }));
      svg.appendChild(svgEl("text", {
        x: ox + j * cell + cell / 2, y: oy + i * cell + 25, "font-size": "10.5", "font-weight": "700",
        fill: "var(--text-primary)", "text-anchor": "middle"
      }, val.toFixed(2)));
    });
  });
  return svg;
}

function buildStabilityCurvesSvg() {
  const w = 440, h = 270, ox = 55, oy = 220, pw = 340, ph = 165;
  const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Spearman Explanation Stability Across Perturbation Noise" });
  svg.appendChild(svgEl("line", { x1: ox, y1: oy, x2: ox + pw, y2: oy, stroke: "currentColor", "stroke-opacity": "0.35" }));
  svg.appendChild(svgEl("line", { x1: ox, y1: oy, x2: ox, y2: oy - ph, stroke: "currentColor", "stroke-opacity": "0.35" }));

  const series = [
    ["LinearSHAP (LogReg)", "var(--brand-primary)", [0.99, 0.98, 0.96, 0.94, 0.91]],
    ["TreeSHAP (Random Forest)", "var(--brand-accent)", [0.95, 0.91, 0.87, 0.82, 0.76]],
    ["LIME (MLP Neural)", "var(--status-warn)", [0.89, 0.83, 0.76, 0.67, 0.58]]
  ];
  series.forEach(([name, color, vals], sIdx) => {
    const pts = vals.map((v, idx) => `${ox + (idx / 4) * pw},${oy - v * ph}`).join(" ");
    svg.appendChild(svgEl("polyline", { fill: "none", stroke: color, "stroke-width": "2.4", points: pts }));
    svg.appendChild(svgEl("text", { x: ox + 12, y: 24 + sIdx * 16, "font-size": "10.5", fill: color, "font-weight": "700" }, `― ${name}`));
  });
  return svg;
}

export function renderExplainabilityView() {
  const container = document.getElementById("view-xai");
  container.replaceChildren();

  const twoCol = el("div", { className: "two-col-grid" });
  twoCol.appendChild(el("div", { className: "surface-card" }, [
    el("h2", { textContent: "Multi-Explainer Spearman Consensus Matrix" }),
    el("p", { style: "font-size:0.86rem; color:var(--text-secondary);", textContent: "Pairwise rank alignment across LinearSHAP, KernelSHAP, TreeSHAP, LIME, and Integrated Gradients." }),
    el("div", { className: "svg-frame" }, [buildConsensusSvg()])
  ]));

  twoCol.appendChild(el("div", { className: "surface-card" }, [
    el("h2", { textContent: "Local Explanation Stability Under Perturbation" }),
    el("p", { style: "font-size:0.86rem; color:var(--text-secondary);", textContent: "Spearman rank stability vs Gaussian neighborhood noise sigma (0.01 to 0.25)." }),
    el("div", { className: "svg-frame" }, [buildStabilityCurvesSvg()])
  ]));
  container.appendChild(twoCol);

  const lipGrid = el("div", { className: "kpi-grid" });
  for (const [m, lip, sp, fid] of [
    ["Logistic Regression (LinearSHAP)", "0.42", "0.985", "0.994"],
    ["Random Forest (TreeSHAP)", "1.18", "0.890", "0.912"],
    ["MLP Neural Net (Integrated Gradients)", "2.05", "0.820", "0.875"],
    ["MLP Neural Net (LIME Surrogate)", "2.84", "0.785", "0.831"]
  ]) {
    lipGrid.appendChild(el("div", { className: "kpi-card" }, [
      el("span", { className: "kpi-title", textContent: m }),
      el("strong", { className: "kpi-value", textContent: `L = ${lip}` }),
      el("span", { className: "kpi-sub", textContent: `Spearman: ${sp} · Local Fidelity: ${fid}` })
    ]));
  }
  container.appendChild(el("div", { className: "surface-card" }, [
    el("h2", { textContent: "Local Lipschitz Continuity & Faithfulness Summary" }),
    lipGrid
  ]));
}
