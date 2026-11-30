"""Self-contained HTML Executive Audit Report and Markdown Summary Exporter."""
import html
from typing import Dict, Any
from .trust_score import TrustScorecard


def export_markdown_summary(title: str, scorecard: TrustScorecard, rows: list) -> str:
    lines = [
        f"# {title}",
        "",
        f"**Trust Index**: {scorecard.overall_score}/100 ({scorecard.grade}) — SLA Status: **{scorecard.sla_status}**",
        "",
        "| Model | Accuracy (IID) | Accuracy (Shift) | ECE | Stability | AUROC (Error Det.) |",
        "|:---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['acc_iid']:.3f} | {r['acc_shift']:.3f} | {r['ece']:.3f} | {r['stability']:.3f} | {r['det_auroc']:.3f} |"
        )
    return "\n".join(lines)


def export_html_executive_report(title: str, scorecard: TrustScorecard, rows: list) -> str:
    safe_title = html.escape(title)
    rows_html = []
    for r in rows:
        rows_html.append(
            f"<tr><td>{html.escape(str(r['model']))}</td>"
            f"<td>{r['acc_iid']:.3f}</td><td>{r['acc_shift']:.3f}</td>"
            f"<td>{r['ece']:.3f}</td><td>{r['stability']:.3f}</td><td>{r['det_auroc']:.3f}</td></tr>"
        )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="color-scheme" content="light dark">
  <title>{safe_title}</title>
  <style>
    :root {{ color-scheme: light dark; font-family: system-ui, -apple-system, sans-serif; }}
    body {{ max-inline-size: 960px; margin-inline: auto; padding: 2rem; line-height: 1.5; }}
    .banner {{ padding: 1.25rem; border-radius: 0.75rem; border: 1px solid currentColor; margin-block-end: 1.5rem; }}
    table {{ inline-size: 100%; border-collapse: collapse; }}
    th, td {{ padding: 0.65rem 0.75rem; border-block-end: 1px solid rgba(128,128,128,0.25); text-align: start; }}
  </style>
</head>
<body>
  <h1>{safe_title}</h1>
  <div class="banner">
    <strong>Trustworthiness Index:</strong> {scorecard.overall_score}/100 (Grade {html.escape(scorecard.grade)}) —
    <strong>SLA Gate:</strong> {html.escape(scorecard.sla_status)}
  </div>
  <table>
    <caption>Empirical Benchmark Matrix</caption>
    <thead><tr><th scope="col">Model</th><th scope="col">IID Acc</th><th scope="col">Shift Acc</th><th scope="col">ECE</th><th scope="col">Stability</th><th scope="col">Error AUROC</th></tr></thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
</body>
</html>"""
