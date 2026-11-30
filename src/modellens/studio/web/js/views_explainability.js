import { AppState, el, svgEl } from "./state.js";

function buildConsensusSvg(names, mat, metricLabel) {
  const m = names.length;
  const cell = Math.min(54, Math.floor(240 / Math.max(2, m)));
  const w = 440, h = 290, ox = 115, oy = 56;
  const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": `Multi-Explainer ${metricLabel} Consensus Matrix` });
  svg.appendChild(svgEl("title", {}, `Multi-Explainer ${metricLabel} Consensus Matrix`));

  names.forEach((n, i) => {
    svg.appendChild(svgEl("text", {
      x: ox - 10, y: oy + i * cell + cell * 0.6, "font-size": "10.5", "font-weight": "600",
      fill: "currentColor", "text-anchor": "end"
    }, n));
    svg.appendChild(svgEl("text", {
      x: ox + i * cell + cell * 0.5, y: oy - 12, "font-size": "10", "font-weight": "600",
      fill: "currentColor", "text-anchor": "middle"
    }, n.slice(0, 8)));

    names.forEach((_, j) => {
      const val = mat[i]?.[j] ?? 0;
      const isNeg = val < 0;
      const tone = isNeg ? "var(--status-fail)" : (val >= 0.7 ? "var(--brand-primary)" : "var(--brand-accent)");
      const op = Math.max(0.08, Math.min(0.36, Math.abs(val) * 0.34)).toFixed(2);
      svg.appendChild(svgEl("rect", {
        x: ox + j * cell + 2, y: oy + i * cell + 2, width: cell - 4, height: cell - 4,
        fill: tone, "fill-opacity": op, stroke: tone, "stroke-opacity": "0.55", "stroke-width": "1", rx: "5"
      }));
      svg.appendChild(svgEl("text", {
        x: ox + j * cell + cell * 0.5, y: oy + i * cell + cell * 0.6,
        "font-size": "11", "font-weight": "750", fill: "var(--text-primary)", "text-anchor": "middle"
      }, val.toFixed(2)));
    });
  });

  svg.appendChild(svgEl("text", {
    x: ox, y: h - 10, "font-size": "9.5", fill: "var(--text-muted)"
  }, `Pairwise agreement across same model predictions (${metricLabel})`));
  return svg;
}

function buildStabilityCurvesSvg(curves, sigmas) {
  const w = 440, h = 285, ox = 54, oy = 230, pw = 345, ph = 158;
  const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Spearman Explanation Stability Across Perturbation Noise" });
  svg.appendChild(svgEl("title", {}, "Explanation Stability Under Neighborhood Perturbation"));

  svg.appendChild(svgEl("line", { x1: ox, y1: oy, x2: ox + pw, y2: oy, stroke: "currentColor", "stroke-opacity": "0.35" }));
  svg.appendChild(svgEl("line", { x1: ox, y1: oy, x2: ox, y2: oy - ph, stroke: "currentColor", "stroke-opacity": "0.35" }));

  // SLA floor line (Spearman >= slaStabFloor)
  const floor = Math.max(0.1, Math.min(0.99, AppState.slaStabFloor ?? 0.75));
  const floorY = oy - floor * ph;
  svg.appendChild(svgEl("line", {
    x1: ox, y1: floorY.toFixed(1), x2: ox + pw, y2: floorY.toFixed(1),
    stroke: "var(--status-warn)", "stroke-dasharray": "4", "stroke-opacity": "0.75"
  }));
  svg.appendChild(svgEl("text", {
    x: ox + pw, y: (floorY - 4).toFixed(1), "font-size": "9", fill: "var(--status-warn)", "text-anchor": "end"
  }, `SLA Floor (${floor.toFixed(2)})`));

  sigmas.forEach((sig, idx) => {
    const sx = ox + (idx / Math.max(1, sigmas.length - 1)) * pw;
    svg.appendChild(svgEl("text", {
      x: sx.toFixed(1), y: oy + 16, "font-size": "9.5", fill: "var(--text-muted)", "text-anchor": "middle"
    }, `σ=${sig}`));
  });

  const palette = ["var(--brand-primary)", "var(--brand-accent)", "var(--status-warn)"];
  curves.forEach((c, sIdx) => {
    const color = palette[sIdx % palette.length];
    const pts = c.spearman.map((v, idx) => {
      const clamped = Math.max(0, Math.min(1, v));
      return `${(ox + (idx / Math.max(1, c.spearman.length - 1)) * pw).toFixed(1)},${(oy - clamped * ph).toFixed(1)}`;
    });
    svg.appendChild(svgEl("polyline", { fill: "none", stroke: color, "stroke-width": "2.4", points: pts.join(" ") }));
    pts.forEach(pt => {
      const [px, py] = pt.split(",");
      svg.appendChild(svgEl("circle", { cx: px, cy: py, r: "3.2", fill: color }));
    });
    svg.appendChild(svgEl("text", { x: ox + 8, y: 20 + sIdx * 15, "font-size": "10", fill: color, "font-weight": "700" }, `― ${c.label}`));
  });
  return svg;
}

export function renderExplainabilityView() {
  const container = document.getElementById("view-xai");
  container.replaceChildren();
  const xai = AppState.snapshot.explainability;

  const metricSelect = el("select", { id: "xai-consensus-metric", "aria-label": "Consensus similarity metric" }, [
    el("option", { value: "spearman", textContent: "Spearman Rank Correlation" }),
    el("option", { value: "cosine", textContent: "Cosine Vector Similarity" }),
    el("option", { value: "topk", textContent: "Top-3 Feature Overlap" })
  ]);
  const consensusMount = el("div", { className: "svg-frame" });

  const renderHeatmap = () => {
    const mode = metricSelect.value;
    const mat = mode === "cosine"
      ? xai.consensus_cosine
      : (mode === "topk" ? xai.consensus_topk : xai.consensus_spearman);
    const label = mode === "cosine" ? "Cosine" : (mode === "topk" ? "Top-K Overlap" : "Spearman Rho");
    consensusMount.replaceChildren(buildConsensusSvg(xai.explainer_names, mat, label));
  };
  metricSelect.addEventListener("change", renderHeatmap);
  renderHeatmap();

  const twoCol = el("div", { className: "two-col-grid" });
  twoCol.appendChild(el("div", { className: "surface-card" }, [
    el("div", { className: "card-header" }, [
      el("h2", { textContent: "Multi-Explainer Consensus Matrix" }),
      metricSelect
    ]),
    el("p", {
      style: "font-size:0.86rem; color:var(--text-secondary);",
      textContent: `Mean off-diagonal Spearman consensus: ${xai.mean_consensus.toFixed(3)} across LinearSHAP, KernelSHAP, LIME, and Integrated Gradients.`
    }),
    consensusMount
  ]));

  twoCol.appendChild(el("div", { className: "surface-card" }, [
    el("h2", { textContent: "Local Explanation Stability Under Perturbation" }),
    el("p", {
      style: "font-size:0.86rem; color:var(--text-secondary);",
      textContent: "Measured Spearman attribution stability across Gaussian neighborhood noise sweeps (σ = 0.01 to 0.25)."
    }),
    el("div", { className: "svg-frame" }, [buildStabilityCurvesSvg(xai.stability_curves, xai.noise_levels)])
  ]));
  container.appendChild(twoCol);

  const lipGrid = el("div", { className: "kpi-grid" });
  for (const item of xai.lipschitz_summary) {
    lipGrid.appendChild(el("div", { className: "kpi-card" }, [
      el("span", { className: "kpi-title", textContent: item.label }),
      el("strong", { className: "kpi-value", textContent: `L = ${item.lipschitz.toFixed(3)}` }),
      el("span", { className: "kpi-sub", textContent: `Spearman(σ=0.05): ${item.spearman_005.toFixed(3)} · Faithfulness: ${item.fidelity.toFixed(3)}` })
    ]));
  }
  container.appendChild(el("div", { className: "surface-card" }, [
    el("h2", { textContent: "Local Lipschitz Continuity & Faithfulness Summary" }),
    lipGrid
  ]));
}
