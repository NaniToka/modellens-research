"""Automated EU AI Act / NIST AI RMF Compliant Model Card Generator."""
import json
from datetime import datetime, timezone
from typing import Dict, Any
from .trust_score import TrustScorecard


class ModelCardGenerator:
    """Generates standardized Governance Model Cards in Markdown and JSON schemas."""

    def generate(
        self,
        model_name: str,
        dataset_name: str,
        scorecard: TrustScorecard,
        metrics: Dict[str, Any],
        intended_use: str = "Decision-support in supervised tabular classification with human-in-the-loop escalation.",
    ) -> Dict[str, str]:
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        payload = {
            "schema": "modellens-eu-ai-act-card-v2",
            "generated_at": timestamp,
            "model_details": {"name": model_name, "dataset": dataset_name, "framework": "ModelLens v2.0.0"},
            "trust_scorecard": {
                "overall_score": scorecard.overall_score,
                "grade": scorecard.grade,
                "sla_status": scorecard.sla_status,
                "pillars": scorecard.pillar_scores,
                "violations": scorecard.sla_violations,
            },
            "metrics": metrics,
            "ethical_and_limitations": {
                "intended_use": intended_use,
                "causal_disclaimer": "Post-hoc attributions reflect model behavior, not causal interventions.",
                "shortcut_risk_notice": "High explanation stability does not immunize predictions against shortcut reversal.",
            },
        }

        violations_md = "\n".join(f"- ⚠️ {v}" for v in scorecard.sla_violations) if scorecard.sla_violations else "- ✅ All reliability & fairness SLA checks passed."
        md = f"""# Model Card: {model_name}
**Generated**: {timestamp} | **Framework**: ModelLens v2.0.0 | **Dataset**: `{dataset_name}`

## Executive Trustworthiness Summary
- **Overall Trust Index**: **{scorecard.overall_score} / 100** (Grade: **{scorecard.grade}**)
- **Governance SLA Gate**: **{scorecard.sla_status}**

### Pillar Breakdown
| Reliability Pillar | Score (0–100) |
|:---|---:|
""" + "\n".join(f"| {k.replace('_', ' ').title()} | {v:.2f} |" for k, v in scorecard.pillar_scores.items()) + f"""

## SLA Audit Findings
{violations_md}

## Quantitative Metrics Snapshot
```json
{json.dumps(metrics, indent=2)}
```

## Intended Use & Governance Notices
- **Intended Use**: {intended_use}
- **Interpretability Disclaimer**: Feature attributions (SHAP, LIME, IG, TreeSHAP) explain computational dependencies rather than real-world causality.
- **Abstention Protocol**: Predictions flagged by the Secondary Reliability Detector or yielding multi-label Conformal Sets must be escalated for human expert review.
"""
        return {"markdown": md, "json": json.dumps(payload, indent=2)}
