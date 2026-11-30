import { AppState, downloadTextFile, el, fetchSnapshot, initThemeController } from "./state.js";
import { renderCalibrationLab } from "./views_calibration.js";
import { renderExplainabilityView } from "./views_explainability.js";
import { renderInspectorView } from "./views_inspector.js";
import { renderOverview } from "./views_overview.js";
import { renderReliabilityView } from "./views_reliability.js";
import { renderShortcutDriftView } from "./views_shortcut_drift.js";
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
    try {
      tab.scrollIntoView({ block: "nearest", inline: "nearest", container: "nearest" });
    } catch {
      tab.scrollIntoView({ block: "nearest", inline: "nearest" });
    }
    if (moveFocus) tab.focus();
  };

  for (const tab of tabs) {
    tab.addEventListener("click", () => activateTab(tab, false));
  }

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

    const colLabel = button.textContent.replace(/[⇅▲▼]/g, "").trim();
    if (liveStatus) liveStatus.textContent = `Sorted by ${colLabel}, ${dir}, ${rows.length} rows`;
  };

  document.addEventListener("command", (e) => {
    if (e.command === "--sort" && e.target instanceof HTMLTableElement) {
      sortTable(e.target, e.source);
    }
  });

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
        const shiftInp = document.getElementById("sla-shift-input");
        if (eceInp) AppState.slaEceLimit = parseFloat(eceInp.value) || 0.10;
        if (stabInp) AppState.slaStabFloor = parseFloat(stabInp.value) || 0.75;
        if (shiftInp) AppState.slaShiftFloor = parseFloat(shiftInp.value) || 0.70;
        renderOverview();
        renderExplainabilityView();
      }
      dlg.returnValue = "";
    });
  }

  // Case study modal dynamic content
  const csBody = document.getElementById("case-study-body");
  if (csBody) {
    csBody.replaceChildren(
      el("p", {
        textContent: "Observation #test_042 demonstrates ModelLens Hypothesis H6 (Stable-Yet-Wrong): under shortcut reversal (rho_train = +0.90 -> rho_test = -0.90), MLPClassifier retains >95% confidence and high Spearman attribution stability while flipping to an erroneous prediction."
      }),
      el("pre", {
        className: "code-viewer",
        textContent: JSON.stringify({
          sample_id: "test_042",
          model: "MLPClassifier / RandomForest",
          predicted_prob: 0.965,
          ground_truth: 0,
          predicted_label: 1,
          spearman_stability: 0.942,
          spurious_attribution_ratio: 0.885,
          diagnosis: "High local attribution stability aligned exclusively on inverted spurious_1 & spurious_2 signals."
        }, null, 2)
      })
    );
  }

  const pre = document.getElementById("model-card-pre");
  let latestCard = { markdown: "", json: "{}" };
  const loadModelCard = async () => {
    try {
      const resp = await fetch(`/api/model-card?dataset=${encodeURIComponent(AppState.dataset)}`);
      if (resp.ok) latestCard = await resp.json();
      else throw new Error("offline");
    } catch {
      const sc = AppState.snapshot.scorecard;
      latestCard = {
        markdown: `# Model Card: ModelLens Suite (${AppState.dataset})\nTrust Index: ${sc.overall_score}/100 (${sc.grade}) — SLA: ${sc.sla_status}\n\nPillars:\n${JSON.stringify(sc.pillars, null, 2)}`,
        json: JSON.stringify({ schema: "modellens-eu-ai-act-card-v2", dataset: AppState.dataset, scorecard: sc, models: AppState.snapshot.models }, null, 2)
      };
    }
    if (pre) pre.textContent = latestCard.markdown;
  };
  document.getElementById("btn-export-card")?.addEventListener("click", loadModelCard);
  document.getElementById("btn-download-card-md")?.addEventListener("click", () => downloadTextFile(`modellens_card_${AppState.dataset}.md`, latestCard.markdown));
  document.getElementById("btn-download-card-json")?.addEventListener("click", () => downloadTextFile(`modellens_card_${AppState.dataset}.json`, latestCard.json, "application/json;charset=utf-8"));
}

function buildOfflineExecutiveHtml(snap) {
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;" }[ch]));
  const rowsHtml = snap.models.map(m =>
    `<tr><td>${esc(m.model)}</td><td>${m.accuracy_iid.toFixed(3)}</td><td>${m.accuracy_shift.toFixed(3)}</td><td>${m.ece_iid.toFixed(3)}</td><td>${(m.conformal_coverage * 100).toFixed(1)}%</td></tr>`
  ).join("");
  return `<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="color-scheme" content="light dark"><title>ModelLens Audit (${esc(snap.dataset)})</title><style>:root{color-scheme:light dark;font-family:system-ui,sans-serif;}body{max-inline-size:960px;margin:2rem auto;padding:0 1rem;}table{inline-size:100%;border-collapse:collapse;}th,td{padding:.6rem;border-bottom:1px solid #64748b44;text-align:start;}</style></head><body><h1>ModelLens Executive Audit Report (${esc(snap.dataset)})</h1><p><strong>Trust Index:</strong> ${snap.scorecard.overall_score}/100 (${esc(snap.scorecard.grade)}) — SLA: <strong>${esc(snap.scorecard.sla_status)}</strong></p><table><thead><tr><th>Model</th><th>IID Acc</th><th>Shift Acc</th><th>ECE</th><th>Conformal Cov</th></tr></thead><tbody>${rowsHtml}</tbody></table></body></html>`;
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

function updateConnectionBadge() {
  const badge = document.getElementById("connection-label");
  const pill = document.getElementById("connection-badge");
  if (badge) badge.textContent = AppState.apiConnected ? "Live Python API" : "Standalone Mode";
  if (pill) pill.setAttribute("data-status", AppState.apiConnected ? "online" : "offline");
}

async function bootstrap() {
  initThemeController();
  initTabs();
  initSortableTables();
  initDialogs();

  const dsSelect = document.getElementById("dataset-selector");
  await fetchSnapshot(dsSelect ? dsSelect.value : "synthetic_shortcut");
  updateConnectionBadge();
  renderAllViews();

  dsSelect?.addEventListener("change", async () => {
    const liveStatus = document.getElementById("live-status");
    if (liveStatus) liveStatus.textContent = `Loading domain diagnostics for ${dsSelect.value}...`;
    await fetchSnapshot(dsSelect.value, false);
    updateConnectionBadge();
    renderAllViews();
    if (liveStatus) liveStatus.textContent = `Switched Studio domain to ${dsSelect.value}`;
  });

  document.getElementById("btn-refresh-audit")?.addEventListener("click", async () => {
    const btn = document.getElementById("btn-refresh-audit");
    if (btn) btn.disabled = true;
    await fetchSnapshot(AppState.dataset, true);
    updateConnectionBadge();
    renderAllViews();
    if (btn) btn.disabled = false;
  });

  document.getElementById("btn-download-html-report")?.addEventListener("click", async () => {
    let htmlText = "";
    try {
      const resp = await fetch(`/api/report?dataset=${encodeURIComponent(AppState.dataset)}`);
      if (resp.ok) htmlText = (await resp.json()).html;
      else throw new Error("offline");
    } catch {
      htmlText = buildOfflineExecutiveHtml(AppState.snapshot);
    }
    downloadTextFile(`modellens_report_${AppState.dataset}.html`, htmlText, "text/html;charset=utf-8");
  });
}

bootstrap();
