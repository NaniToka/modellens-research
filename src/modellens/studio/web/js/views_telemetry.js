import { AppState, el } from "./state.js";

export function renderTelemetryView() {
  const container = document.getElementById("view-telemetry");
  container.replaceChildren();
  const snap = AppState.snapshot;

  const fairGrid = el("div", { className: "kpi-grid" });
  const f = snap.fairness;
  for (const [title, val, sub] of [
    ["Demographic Parity Diff", f.demographic_parity_diff.toFixed(3), "Target <= 0.100"],
    ["Disparate Impact Ratio", f.disparate_impact_ratio.toFixed(3), "4/5ths threshold >= 0.800"],
    ["Equal Opportunity Diff", f.equal_opportunity_diff.toFixed(3), "True positive parity gap"],
    ["Subgroup ECE Gap", f.max_subgroup_ece_gap.toFixed(3), "Cross-group calibration equity"]
  ]) {
    fairGrid.appendChild(el("div", { className: "kpi-card" }, [
      el("span", { className: "kpi-title", textContent: title }),
      el("strong", { className: "kpi-value", textContent: val }),
      el("span", { className: "kpi-sub", textContent: sub })
    ]));
  }

  const latTable = el("table", {}, [
    el("caption", { textContent: "Runtime Inference Latency & Throughput Telemetry" }),
    el("thead", {}, [el("tr", {}, [
      el("th", { scope: "col", textContent: "Architecture" }),
      el("th", { scope: "col", textContent: "p50 Latency (ms)" }),
      el("th", { scope: "col", textContent: "p95 Latency (ms)" }),
      el("th", { scope: "col", textContent: "Throughput (samples/s)" })
    ])]),
    el("tbody", {}, snap.models.map(m => el("tr", {}, [
      el("th", { scope: "row", textContent: m.model }),
      el("td", { textContent: m.p50_ms.toFixed(3) }),
      el("td", { textContent: m.p95_ms.toFixed(3) }),
      el("td", { textContent: m.throughput.toLocaleString() })
    ])))
  ]);

  container.appendChild(el("div", { className: "surface-card" }, [
    el("h2", { textContent: "Fairness & Subgroup Calibration Audit" }),
    fairGrid
  ]));
  container.appendChild(el("div", { className: "surface-card" }, [
    el("div", { className: "table-wrapper", tabindex: "0", role: "region", "aria-label": "Latency Telemetry" }, [latTable])
  ]));
}
