import { AppState, fetchSnapshot, initThemeController, el } from "./state.js";
import { renderOverview } from "./views_overview.js";
import { renderCalibrationLab } from "./views_calibration.js";
import { renderExplainabilityView } from "./views_explainability.js";
import { renderShortcutDriftView } from "./views_shortcut_drift.js";
import { renderReliabilityView } from "./views_reliability.js";
import { renderInspectorView } from "./views_inspector.js";
import { renderTelemetryView } from "./views_telemetry.js";

function initTabs() {
  const tablist = document.querySelector('[role="tablist"]');
  const tabs = [...tablist.querySelectorAll('[role="tab"]')];
  const panels = [...document.querySelectorAll('[role="tabpanel"]')];

  const activateTab = (tab, moveFocus = false) => {
    const targetId = tab.getAttribute("data-panel");
    for (const t of tabs) {
      const sel = t === tab;
      t.setAttribute("aria-selected", String(sel));
      t.toggleAttribute("focusgroupstart", sel);
      t.tabIndex = sel ? 0 : -1;
    }
    for (const p of panels) {
      if (p.id === targetId) {
        p.removeAttribute("hidden");
        p.tabIndex = 0;
      } else {
        p.setAttribute("hidden", "until-found");
        p.removeAttribute("tabindex");
      }
    }
    if (moveFocus) tab.focus();
  };

  for (const tab of tabs) {
    tab.addEventListener("click", () => activateTab(tab, false));
  }

  // Fallback arrow-key navigation for browsers without native focusgroup
  tablist.addEventListener("keydown", (e) => {
    const idx = tabs.indexOf(document.activeElement);
    if (idx === -1) return;
    let next = -1;
    if (e.key === "ArrowRight") next = (idx + 1) % tabs.length;
    else if (e.key === "ArrowLeft") next = (idx - 1 + tabs.length) % tabs.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = tabs.length - 1;
    if (next !== -1) {
      e.preventDefault();
      activateTab(tabs[next], true);
    }
  });

  // Sync panel reveal with find-in-page beforematch
  for (const p of panels) {
    p.addEventListener("beforematch", () => {
      const tab = tabs.find(t => t.getAttribute("data-panel") === p.id);
      if (tab) activateTab(tab, false);
    });
  }
}

function initSortableTables() {
  const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });
  const liveStatus = document.getElementById("live-status");

  const sortTable = (table, button) => {
    const th = button.closest("th");
    const tbody = table.tBodies[0];
    const dir = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
    for (const h of table.tHead.rows[0].cells) h.removeAttribute("aria-sort");
    th.setAttribute("aria-sort", dir);

    const colIdx = th.cellIndex;
    const dtype = th.dataset.type || "text";
    const factor = dir === "ascending" ? 1 : -1;
    const getVal = (row) => row.cells[colIdx].dataset.value ?? row.cells[colIdx].textContent.trim();
    const rows = [...tbody.rows].sort((a, b) =>
      factor * (dtype === "number" ? parseFloat(getVal(a)) - parseFloat(getVal(b)) : collator.compare(getVal(a), getVal(b)))
    );

    const applyOrder = () => {
      for (const row of rows) {
        if ("moveBefore" in tbody) tbody.moveBefore(row, null);
        else tbody.appendChild(row);
      }
    };
    if ("startViewTransition" in table) table.startViewTransition(applyOrder);
    else applyOrder();

    if (liveStatus) liveStatus.textContent = `Sorted by ${button.textContent.trim()}, ${dir}, ${rows.length} rows`;
  };

  document.addEventListener("command", (e) => {
    if (e.command === "--sort" && e.target instanceof HTMLTableElement) {
      sortTable(e.target, e.source);
    }
  });

  // Progressive fallback for browsers without Invoker Commands
  if (!("commandForElement" in HTMLButtonElement.prototype)) {
    document.addEventListener("click", (e) => {
      const btn = e.target.closest('button[command="--sort"]');
      if (btn) {
        const tbl = document.getElementById(btn.getAttribute("commandfor"));
        if (tbl) sortTable(tbl, btn);
      }
    });
  }
}

function initDialogs() {
  // Progressive fallback for browsers without native commandfor="show-modal" or closedby="any"
  if (!("commandForElement" in HTMLButtonElement.prototype)) {
    document.addEventListener("click", (e) => {
      const btn = e.target.closest('button[command="show-modal"]');
      if (btn) {
        const dlg = document.getElementById(btn.getAttribute("commandfor"));
        if (dlg) dlg.showModal();
      }
    });
  }

  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const outside = (e, d) => {
      const r = d.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    for (const dlg of document.querySelectorAll('dialog[closedby="any"]')) {
      let pressedOut = false;
      dlg.addEventListener("pointerdown", (e) => { pressedOut = outside(e, dlg); });
      dlg.addEventListener("pointerup", (e) => { if (pressedOut && outside(e, dlg)) dlg.close(); });
    }
  }

  for (const dlg of document.querySelectorAll("dialog")) {
    dlg.addEventListener("close", () => {
      if (dlg.id === "settings-dialog" && dlg.returnValue === "confirm") {
        const eceInp = document.getElementById("sla-ece-input");
        const stabInp = document.getElementById("sla-stab-input");
        if (eceInp) AppState.slaEceLimit = parseFloat(eceInp.value) || 0.10;
        if (stabInp) AppState.slaStabFloor = parseFloat(stabInp.value) || 0.75;
        renderOverview();
      }
      dlg.returnValue = "";
    });
  }

  // Case study modal content
  const csBody = document.getElementById("case-study-body");
  if (csBody) {
    csBody.appendChild(el("p", { textContent: "Observation #test_042 illustrates ModelLens Hypothesis H6: under shortcut reversal (rho_train = +0.90 -> rho_test = -0.90), MLPClassifier retains 96.5% confidence and 0.942 Spearman explanation stability while outputting an incorrect prediction." }));
    csBody.appendChild(el("pre", {
      className: "code-viewer",
      textContent: JSON.stringify({
        sample_id: "test_042",
        model: "MLPClassifier",
        predicted_prob: 0.965,
        ground_truth: 0,
        predicted_label: 1,
        spearman_stability: 0.942,
        spurious_attribution_ratio: 0.885,
        diagnosis: "Stable attribution on inverted spurious_1 & spurious_2 signals."
      }, null, 2)
    }));
  }

  // Model card modal loader & downloaders
  const pre = document.getElementById("model-card-pre");
  let latestCard = { markdown: "", json: "{}" };
  const loadModelCard = async () => {
    try {
      const resp = await fetch("/api/model-card");
      if (resp.ok) latestCard = await resp.json();
    } catch {
      const sc = AppState.snapshot.scorecard;
      latestCard = {
        markdown: `# Model Card: ModelLens Suite\nTrust Index: ${sc.overall_score}/100 (${sc.grade}) — SLA: ${sc.sla_status}\n\nPillars:\n${JSON.stringify(sc.pillars, null, 2)}`,
        json: JSON.stringify({ schema: "modellens-eu-ai-act-card-v2", scorecard: sc, models: AppState.snapshot.models }, null, 2)
      };
    }
    if (pre) pre.textContent = latestCard.markdown;
  };
  document.getElementById("btn-export-card")?.addEventListener("click", loadModelCard);

  const downloadText = (filename, content) => {
    const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
    URL.revokeObjectURL(a.href);
  };
  document.getElementById("btn-download-card-md")?.addEventListener("click", () => downloadText("modellens_model_card.md", latestCard.markdown));
  document.getElementById("btn-download-card-json")?.addEventListener("click", () => downloadText("modellens_model_card.json", latestCard.json));
}

function renderAllViews() {
  renderOverview();
  renderCalibrationLab();
  renderExplainabilityView();
  renderShortcutDriftView();
  renderReliabilityView();
  renderInspectorView();
  renderTelemetryView();
}

async function bootstrap() {
  initThemeController();
  initTabs();
  initSortableTables();
  initDialogs();

  await fetchSnapshot();
  const badge = document.getElementById("connection-label");
  if (badge) badge.textContent = AppState.apiConnected ? "Live Python API" : "Standalone Mode";

  renderAllViews();

  document.getElementById("btn-refresh-audit")?.addEventListener("click", async () => {
    await fetchSnapshot();
    renderAllViews();
  });
}

bootstrap();
