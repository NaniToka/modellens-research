# EU AI Act & NIST AI RMF Governance Compliance Guide

ModelLens embeds automated technical auditing directly into both its CLI (`modellens audit`, `modellens report`) and ModelLens Studio (`Model Card` modal and `Export HTML Report`).

---

## 1. Enterprise Trustworthiness Scorecard (`reporting/trust_score.py`)

`TrustworthinessScorer` aggregates six reliability pillars into an interpretable `0–100` **Trust Index** paired with an SLA Grade (`A+` through `F`) and explicit pass/warn/fail gate checks:

| Pillar | Weight | Underlying Metric | Default SLA Gate |
|:---|---:|:---|:---|
| Predictive Accuracy | 20% | Held-out IID Accuracy | — |
| Probability Calibration | 20% | $1 - \text{ECE}$ | $\text{ECE} \le 0.100$ |
| Explanation Stability | 20% | Local Spearman Rank $\rho$ ($\sigma=0.05$) | $\rho \ge 0.750$ |
| Shift Robustness | 15% | $\text{Acc}_{\text{shift}} / \text{Acc}_{\text{IID}}$ | Retention $\ge 70\%$ |
| Error Detection | 15% | $2 \cdot (\text{AUROC}_{D7} - 0.5)$ | Complementary gain $> 0$ over D1 |
| Fairness Parity | 10% | $1 - \text{DP Diff}$ across subgroups | $\text{DP Diff} \le 0.150$ / EEOC $4/5$ths $\ge 0.80$ |

### Grading Scale & SLA Gate Logic
- `>= 90`: **Grade A+** | `>= 85`: **A** | `>= 80`: **B+** | `>= 72`: **B** | `>= 60`: **C** | `< 60`: **F**
- **`PASS`**: Zero SLA violations triggered.
- **`WARN`**: Exactly 1 violation and overall score $\ge 72$.
- **`FAIL`**: Two or more SLA violations or overall score $< 72$. Note that under severe shortcut reversal, high IID accuracy alone does **not** mask an SLA failure when shift retention collapses (`Rank B · SLA FAIL`).

---

## 2. Automated Model Card Schema (`reporting/model_card.py`)

`ModelCardGenerator` emits both human-readable Markdown and machine-readable JSON (`schema: "modellens-eu-ai-act-card-v2"`) containing:
- Framework provenance (`ModelLens v2.0.0`), UTC generation timestamp, evaluated dataset ID
- Complete 6-pillar scorecard breakdown and explicit SLA violation alerts
- Quantitative benchmark telemetry (`models_evaluated`, `mean_psi`, drift & conformal indicators)
- Mandatory responsible-use notices:
  1. **Non-Causal Attribution Disclaimer**: Post-hoc explanations quantify model sensitivity rather than real-world causal interventions.
  2. **Shortcut Reversal Warning**: Stable local explanations do not immunize models against inverted spurious features.
  3. **Human-in-the-Loop Abstention Protocol**: Predictions producing multi-label conformal sets (`|C(x)| > 1`) or high `D7` failure risk scores must be escalated to human domain reviewers.

---

## 3. Generating Compliance Artifacts

```bash
# Export EU AI Act Model Card (JSON or Markdown)
PYTHONPATH=src python3 -m modellens audit --dataset medical_triage --format md --output results/reports/model_card.md
PYTHONPATH=src python3 -m modellens audit --dataset credit_risk --format json --output results/reports/credit_risk_card.json

# Export Executive HTML Audit Report
PYTHONPATH=src python3 -m modellens report --dataset synthetic_shortcut --format html --output results/reports/executive_audit_report.html
```
