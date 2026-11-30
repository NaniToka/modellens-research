import { AppState, el, svgEl, postInspect, postCounterfactual } from "./state.js";

function buildWaterfallSvg(featureNames, attributions, baseVal, prob1) {
  const w = 480, h = 290, ox = 115;
  const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Local Feature Attribution Waterfall" });
  svg.appendChild(svgEl("text", { x: 14, y: 22, "font-size": "11.5", "font-weight": "700", fill: "currentColor" },
    `Base E[f(x)] = ${baseVal.toFixed(3)}  ->  Prediction P(Y=1|x) = ${prob1.toFixed(3)}`));
  const maxAbs = Math.max(0.10, ...attributions.map(a => Math.abs(a)));

  featureNames.slice(0, 8).forEach((fname, idx) => {
    const val = attributions[idx] || 0;
    const y = 38 + idx * 30;
    const bw = Math.max(4, (Math.abs(val) / maxAbs) * 180);
    const col = val >= 0 ? "var(--brand-primary)" : "var(--status-fail)";
    svg.appendChild(svgEl("text", { x: 14, y: y + 14, "font-size": "11", fill: "currentColor" }, fname));
    svg.appendChild(svgEl("rect", { x: ox, y: y, width: bw.toFixed(1), height: 18, fill: col, rx: "3" }));
    svg.appendChild(svgEl("text", { x: (ox + bw + 8).toFixed(1), y: y + 14, "font-size": "10.5", "font-weight": "700", fill: col }, `${val >= 0 ? "+" : ""}${val.toFixed(3)}`));
  });
  return svg;
}

export function renderInspectorView() {
  const container = document.getElementById("view-inspector");
  container.replaceChildren();
  const snap = AppState.snapshot;
  const curFeatures = [...snap.sample_instance];

  const modelSelect = el("select", { id: "inspector-model-select" }, snap.models.map(m => el("option", { value: m.key, textContent: m.model })));
  const slidersGrid = el("div", { className: "control-grid" });
  const kpiOut = el("div", { className: "kpi-grid" });
  const waterfallWrap = el("div", { className: "svg-frame" });
  const cfOutput = el("div", { style: "font-size:0.88rem; color:var(--text-secondary);" });

  const runInspect = async () => {
    const res = await postInspect(curFeatures, modelSelect.value);
    kpiOut.replaceChildren();
    for (const [t, v, s] of [
      ["Predicted Class", `Class ${res.predicted_class}`, `P(Y=1|x) = ${res.prob_class1.toFixed(3)}`],
      ["Predictive Entropy", res.entropy.toFixed(3), `Confidence = ${(res.confidence * 100).toFixed(1)}%`],
      ["Explanation Stability", res.spearman_stability.toFixed(3), "Local Spearman rho"],
      ["Conformal Set C(x)", `{ ${res.conformal_set.join(", ")} }`, `Mahalanobis Dist: ${res.mahalanobis_anomaly}`]
    ]) {
      kpiOut.appendChild(el("div", { className: "kpi-card" }, [
        el("span", { className: "kpi-title", textContent: t }),
        el("strong", { className: "kpi-value", textContent: v }),
        el("span", { className: "kpi-sub", textContent: s })
      ]));
    }
    waterfallWrap.replaceChildren(buildWaterfallSvg(res.feature_names, res.attributions, res.base_value, res.prob_class1));
  };

  let timer = null;
  snap.feature_names.slice(0, 6).forEach((fname, idx) => {
    const valLbl = el("span", { textContent: curFeatures[idx].toFixed(2) });
    const inp = el("input", { id: `feat-slider-${idx}`, type: "range", min: "-2.5", max: "2.5", step: "0.05", value: curFeatures[idx] });
    inp.addEventListener("input", () => {
      curFeatures[idx] = parseFloat(inp.value);
      valLbl.textContent = curFeatures[idx].toFixed(2);
      clearTimeout(timer);
      timer = setTimeout(runInspect, 80);
    });
    slidersGrid.appendChild(el("div", { className: "slider-control" }, [
      el("div", { className: "slider-header" }, [el("label", { for: `feat-slider-${idx}`, textContent: fname }), valLbl]),
      inp
    ]));
  });

  modelSelect.addEventListener("change", runInspect);

  const btnCf = el("button", { type: "button", className: "btn-primary", textContent: "Compute Counterfactual Recourse" });
  btnCf.addEventListener("click", async () => {
    cfOutput.textContent = "Optimizing minimal recourse perturbation...";
    const res = await postCounterfactual(curFeatures, modelSelect.value, [0]);
    const changes = res.feature_deltas
      .map((d, i) => Math.abs(d) > 1e-3 ? `${snap.feature_names[i]}: ${d >= 0 ? "+" : ""}${d.toFixed(2)}` : null)
      .filter(Boolean)
      .join(" | ");
    cfOutput.textContent = res.validity
      ? `✓ Valid Recourse to Class ${res.target_class} (New P=${res.counterfactual_prob.toFixed(3)}, L1=${res.l1_distance}, Changes=${res.sparsity_changes}): ${changes}`
      : `⚠ Partial Recourse (P=${res.counterfactual_prob.toFixed(3)}): ${changes}`;
  });

  container.appendChild(el("div", { className: "surface-card" }, [
    el("div", { className: "card-header" }, [
      el("h2", { textContent: "Live Observation Inspector & What-If Perturbation" }),
      el("div", { style: "display:flex; gap:0.6rem; align-items:center;" }, [
        el("label", { for: "inspector-model-select", textContent: "Model:" }),
        modelSelect,
        btnCf
      ])
    ]),
    slidersGrid,
    kpiOut,
    cfOutput,
    waterfallWrap
  ]));

  runInspect();
}
