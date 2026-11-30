import { AppState, el, svgEl } from "./state.js";

function buildSelectiveCurveSvg(tau) {
  const w = 440, h = 270, ox = 55, oy = 220, pw = 340, ph = 165;
  const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Selective Risk versus Coverage Tradeoff Curve" });
  svg.appendChild(svgEl("line", { x1: ox, y1: oy, x2: ox + pw, y2: oy, stroke: "currentColor", "stroke-opacity": "0.35" }));
  svg.appendChild(svgEl("line", { x1: ox, y1: oy, x2: ox, y2: oy - ph, stroke: "currentColor", "stroke-opacity": "0.35" }));

  const covs = [0.2, 0.4, 0.6, 0.8, 1.0];
  const d1Risk = [0.04, 0.08, 0.14, 0.22, 0.34];
  const d7Risk = [0.01, 0.03, 0.07, 0.14, 0.34];

  const toPts = (arr) => covs.map((c, i) => `${ox + c * pw},${oy - arr[i] * ph * 2.4}`).join(" ");
  svg.appendChild(svgEl("polyline", { fill: "none", stroke: "var(--status-warn)", "stroke-width": "2.2", "stroke-dasharray": "4", points: toPts(d1Risk) }));
  svg.appendChild(svgEl("polyline", { fill: "none", stroke: "var(--brand-primary)", "stroke-width": "2.6", points: toPts(d7Risk) }));

  const tx = ox + tau * pw;
  svg.appendChild(svgEl("line", { x1: tx, y1: oy, x2: tx, y2: oy - ph, stroke: "var(--brand-accent)", "stroke-width": "1.8", "stroke-dasharray": "3" }));
  svg.appendChild(svgEl("text", { x: ox + 10, y: 24, "font-size": "10.5", fill: "var(--brand-primary)", "font-weight": "700" }, "― D7 Combined Meta-Detector (Lower Selective Risk)"));
  svg.appendChild(svgEl("text", { x: ox + 10, y: 40, "font-size": "10.5", fill: "var(--status-warn)" }, "┄ D1 Confidence Baseline"));
  return svg;
}

export function renderReliabilityView() {
  const container = document.getElementById("view-reliability");
  container.replaceChildren();
  const snap = AppState.snapshot;

  const tauSlider = el("input", { id: "tau-cov-slider", type: "range", min: "0.20", max: "1.00", step: "0.05", value: "0.75" });
  const tauVal = el("span", { textContent: "75% Coverage" });
  const svgMount = el("div", { className: "svg-frame" }, [buildSelectiveCurveSvg(0.75)]);

  tauSlider.addEventListener("input", () => {
    const t = parseFloat(tauSlider.value);
    tauVal.textContent = `${(t * 100).toFixed(0)}% Coverage`;
    svgMount.replaceChildren(buildSelectiveCurveSvg(t));
  });

  const twoCol = el("div", { className: "two-col-grid" });
  twoCol.appendChild(el("div", { className: "surface-card" }, [
    el("h2", { textContent: "Selective Prediction Risk-Coverage Curve" }),
    el("div", { className: "slider-control" }, [
      el("div", { className: "slider-header" }, [el("label", { for: "tau-cov-slider", textContent: "Operating Acceptance Coverage" }), tauVal]),
      tauSlider
    ]),
    svgMount
  ]));

  const detRows = snap.detectors.map(d => el("tr", {}, [
    el("th", { scope: "row", textContent: d.name }),
    el("td", { textContent: d.auroc.toFixed(3) }),
    el("td", { textContent: d.auprc.toFixed(3) }),
    el("td", { textContent: d.brier.toFixed(3) })
  ]));
  const detTable = el("table", {}, [
    el("caption", { textContent: "Error Detector Benchmarks (D1 - D7)" }),
    el("thead", {}, [el("tr", {}, [
      el("th", { scope: "col", textContent: "Detector" }),
      el("th", { scope: "col", textContent: "AUROC" }),
      el("th", { scope: "col", textContent: "AUPRC" }),
      el("th", { scope: "col", textContent: "Brier" })
    ])]),
    el("tbody", {}, detRows)
  ]);

  twoCol.appendChild(el("div", { className: "surface-card" }, [
    el("h2", { textContent: "Explanation-Reliability Coupling Benchmarks" }),
    el("div", { className: "table-wrapper", tabindex: "0", role: "region", "aria-label": "Detector Benchmarks" }, [detTable])
  ]));
  container.appendChild(twoCol);
}
