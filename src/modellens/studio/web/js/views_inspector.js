import { AppState, buildDataTable, el, postCounterfactual, postInspect, svgEl, syncSliderTrack } from "./state.js";

function buildWaterfallSvg(featureNames, attributions, baseVal, prob1) {
  const nShown = Math.min(10, featureNames.length);
  const w = 520, rowH = 26, h = 52 + nShown * rowH, zx = 255, halfSpan = 165;
  const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Diverging Local Feature Attribution Waterfall" });
  svg.appendChild(svgEl("title", {}, "Diverging Feature Attribution Contributions"));

  svg.appendChild(svgEl("text", { x: 14, y: 20, "font-size": "11", "font-weight": "700", fill: "currentColor" },
    `Base E[f(x)] = ${baseVal.toFixed(3)}   →   P(Y=1|x) = ${prob1.toFixed(3)}`));
  svg.appendChild(svgEl("line", { x1: zx, y1: 30, x2: zx, y2: h - 10, stroke: "currentColor", "stroke-opacity": "0.45", "stroke-dasharray": "3" }));

  const maxAbs = Math.max(0.08, ...attributions.slice(0, nShown).map(a => Math.abs(a)));
  for (let idx = 0; idx < nShown; idx++) {
    const fname = featureNames[idx];
    const val = attributions[idx] || 0;
    const y = 36 + idx * rowH;
    const bw = Math.max(3, (Math.abs(val) / maxAbs) * halfSpan);
    const col = val >= 0 ? "var(--brand-primary)" : "var(--status-fail)";
    const rx = val >= 0 ? zx : zx - bw;
    const lblX = val >= 0 ? zx + bw + 6 : zx - bw - 6;
    const lblAnchor = val >= 0 ? "start" : "end";

    svg.appendChild(svgEl("text", { x: 14, y: y + 13, "font-size": "10.5", "font-weight": "600", fill: "currentColor" }, fname));
    svg.appendChild(svgEl("rect", { x: rx.toFixed(1), y: y, width: bw.toFixed(1), height: 16, fill: col, rx: "3" }));
    svg.appendChild(svgEl("text", {
      x: lblX.toFixed(1), y: y + 12.5, "font-size": "10", "font-weight": "700", fill: col, "text-anchor": lblAnchor
    }, `${val >= 0 ? "+" : ""}${val.toFixed(3)}`));
  }
  return svg;
}

export function renderInspectorView() {
  const container = document.getElementById("view-inspector");
  container.replaceChildren();
  const snap = AppState.snapshot;
  const fnames = snap.feature_names;
  const curFeatures = [...snap.sample_instance];
  const immutableSet = new Set([0]);
  const sliderRefs = [];

  const modelSelect = el("select", { id: "inspector-model-select", "aria-label": "Target model for inspection" },
    snap.models.map(m => el("option", { value: m.key, textContent: m.model }))
  );

  const slidersGrid = el("div", { className: "control-grid" });
  const kpiOut = el("div", { className: "kpi-grid" });
  const waterfallWrap = el("div", { className: "svg-frame" });
  const cfBox = el("div", { style: "display:flex; flex-direction:column; gap:0.75rem;" });

  const runInspect = async () => {
    const res = await postInspect(curFeatures, modelSelect.value, snap.dataset);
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
  fnames.forEach((fname, idx) => {
    const initVal = curFeatures[idx] ?? 0;
    const valLbl = el("span", { textContent: initVal.toFixed(2) });
    const inp = el("input", {
      id: `feat-slider-${idx}`, type: "range", min: "-3.0", max: "3.0", step: "0.05", value: String(initVal)
    });
    syncSliderTrack(inp, initVal.toFixed(2));

    const lockCb = el("input", {
      id: `feat-lock-${idx}`, type: "checkbox", switch: true, checked: immutableSet.has(idx),
      "aria-label": `Lock ${fname} as immutable during counterfactual recourse`
    });
    lockCb.addEventListener("change", () => {
      if (lockCb.checked) immutableSet.add(idx);
      else immutableSet.delete(idx);
    });

    inp.addEventListener("input", () => {
      curFeatures[idx] = parseFloat(inp.value);
      const txt = curFeatures[idx].toFixed(2);
      valLbl.textContent = txt;
      syncSliderTrack(inp, txt);
      clearTimeout(timer);
      timer = setTimeout(runInspect, 80);
    });

    sliderRefs.push({ inp, valLbl, idx });
    slidersGrid.appendChild(el("div", { className: "slider-control" }, [
      el("div", { className: "slider-header" }, [el("label", { for: `feat-slider-${idx}`, textContent: fname }), valLbl]),
      inp,
      el("label", { className: "switch-label", for: `feat-lock-${idx}` }, [lockCb, "Lock Immutable"])
    ]));
  });

  // Preset observation selector buttons
  const presets = snap.sample_presets || [{ id: "iid_reference", label: "IID Reference Sample", features: snap.sample_instance }];
  const presetToolbar = el("div", { className: "card-toolbar" });
  presets.forEach((preset, pIdx) => {
    const pBtn = el("button", {
      type: "button", className: pIdx === 0 ? "btn-secondary is-active" : "btn-secondary", textContent: preset.label
    });
    pBtn.addEventListener("click", () => {
      for (const b of presetToolbar.querySelectorAll("button")) b.classList.remove("is-active");
      pBtn.classList.add("is-active");
      preset.features.forEach((v, i) => {
        if (i < curFeatures.length) {
          curFeatures[i] = v;
          sliderRefs[i].inp.value = String(v);
          sliderRefs[i].valLbl.textContent = v.toFixed(2);
          syncSliderTrack(sliderRefs[i].inp, v.toFixed(2));
        }
      });
      cfBox.replaceChildren();
      runInspect();
    });
    presetToolbar.appendChild(pBtn);
  });

  modelSelect.addEventListener("change", runInspect);

  const btnCf = el("button", { type: "button", className: "btn-primary", textContent: "Compute Counterfactual Recourse" });
  btnCf.addEventListener("click", async () => {
    cfBox.replaceChildren(el("div", { className: "audit-callout", textContent: "Optimizing minimal recourse perturbation under immutability constraints..." }));
    const res = await postCounterfactual(curFeatures, modelSelect.value, [...immutableSet], snap.dataset);

    const statusLine = res.validity
      ? `✓ Valid Recourse to Class ${res.target_class}: P(Y=1) moved from ${res.original_prob.toFixed(3)} → ${res.counterfactual_prob.toFixed(3)} (L1 = ${res.l1_distance.toFixed(3)}, Changes = ${res.sparsity_changes})`
      : `⚠ Partial Recourse (P=${res.counterfactual_prob.toFixed(3)}, L1=${res.l1_distance.toFixed(3)}) — unlock more mutable features to cross threshold.`;

    const btnApplyCf = el("button", { type: "button", className: "btn-secondary", textContent: "Apply Counterfactual to Sliders" });
    btnApplyCf.addEventListener("click", () => {
      res.counterfactual_input.forEach((v, i) => {
        if (i < curFeatures.length) {
          curFeatures[i] = v;
          sliderRefs[i].inp.value = String(v);
          sliderRefs[i].valLbl.textContent = v.toFixed(2);
          syncSliderTrack(sliderRefs[i].inp, v.toFixed(2));
        }
      });
      runInspect();
    });

    const deltaRows = fnames.map((fname, i) => {
      const orig = curFeatures[i] ?? 0;
      const cfv = res.counterfactual_input[i] ?? orig;
      const d = res.feature_deltas[i] ?? 0;
      return [
        { value: fname, text: fname },
        { value: orig, text: orig.toFixed(3) },
        { value: cfv, text: cfv.toFixed(3) },
        { value: d, text: `${d >= 0 ? "+" : ""}${d.toFixed(3)}`, className: Math.abs(d) > 1e-3 ? (d >= 0 ? "delta-pos" : "delta-neg") : "" },
        { value: immutableSet.has(i) ? "Locked" : "Mutable", text: immutableSet.has(i) ? "Locked" : "Mutable" }
      ];
    });

    cfBox.replaceChildren(
      el("div", { className: "audit-callout" }, [
        el("div", { style: "display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:0.5rem;" }, [
          el("span", { textContent: statusLine }),
          btnApplyCf
        ])
      ]),
      buildDataTable({
        id: "counterfactual-deltas-table",
        caption: "Algorithmic Recourse Feature Perturbation Plan",
        columns: [["Feature", "text"], ["Original", "number"], ["Counterfactual", "number"], ["Delta", "number"], ["Constraint", "text"]],
        rows: deltaRows
      })
    );
  });

  container.appendChild(el("div", { className: "surface-card" }, [
    el("div", { className: "card-header" }, [
      el("h2", { textContent: "Live Observation Inspector & Counterfactual Recourse" }),
      el("div", { className: "card-toolbar" }, [
        el("label", { for: "inspector-model-select", textContent: "Model:" }),
        modelSelect,
        btnCf
      ])
    ]),
    presetToolbar,
    slidersGrid,
    kpiOut,
    cfBox,
    waterfallWrap
  ]));

  runInspect();
}
