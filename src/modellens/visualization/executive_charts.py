"""Executive SVG generators for Trust Radar, Conformal Coverage, and Drift Heatmaps."""
import math
from typing import Dict, List


def render_trust_radar_svg(pillar_scores: Dict[str, float], width: int = 440, height: int = 340) -> str:
    """Renders 6-axis Radar chart visualizing Trustworthiness Scorecard pillars."""
    cx, cy, radius = width // 2, height // 2 + 10, 110
    keys = list(pillar_scores.keys())
    n = max(3, len(keys))

    svg = [f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" style="background:#0b0f17; font-family:system-ui,sans-serif;">']
    svg.append('<text x="20" y="26" font-size="14" font-weight="700" fill="#e2e8f0">ModelLens Trustworthiness Radar</text>')

    for ring in (0.25, 0.50, 0.75, 1.0):
        pts = []
        for i in range(n):
            ang = -math.pi / 2.0 + (2.0 * math.pi * i) / n
            pts.append(f"{cx + radius * ring * math.cos(ang):.1f},{cy + radius * ring * math.sin(ang):.1f}")
        svg.append(f'<polygon points="{" ".join(pts)}" fill="none" stroke="#1e293b" stroke-width="1" />')

    poly_pts = []
    for i, k in enumerate(keys):
        ang = -math.pi / 2.0 + (2.0 * math.pi * i) / n
        ax_x = cx + radius * math.cos(ang)
        ax_y = cy + radius * math.sin(ang)
        svg.append(f'<line x1="{cx}" y1="{cy}" x2="{ax_x:.1f}" y2="{ax_y:.1f}" stroke="#334155" stroke-width="1" />')

        val = max(0.0, min(100.0, pillar_scores[k])) / 100.0
        px = cx + radius * val * math.cos(ang)
        py = cy + radius * val * math.sin(ang)
        poly_pts.append(f"{px:.1f},{py:.1f}")

        lx = cx + (radius + 24) * math.cos(ang)
        ly = cy + (radius + 18) * math.sin(ang)
        label = k.replace("_", " ").title()
        svg.append(f'<text x="{lx:.1f}" y="{ly:.1f}" font-size="10" fill="#94a3b8" text-anchor="middle">{label}</text>')

    svg.append(f'<polygon points="{" ".join(poly_pts)}" fill="#76b900" fill-opacity="0.28" stroke="#76b900" stroke-width="2.2" />')
    svg.append('</svg>')
    return "\n".join(svg)


def render_drift_heatmap_svg(feature_names: List[str], psi_values: List[float], width: int = 500, height: int = 280) -> str:
    """Renders SVG bar-heatmap of per-feature PSI drift values with SLA alert thresholds."""
    svg = [f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" style="background:#0b0f17; font-family:system-ui,sans-serif;">']
    svg.append('<text x="20" y="26" font-size="14" font-weight="700" fill="#e2e8f0">Feature Covariate Drift Monitor (PSI)</text>')
    max_psi = max(psi_values + [0.30])
    y = 50
    for name, psi in zip(feature_names[:8], psi_values[:8]):
        color = "#ef4444" if psi >= 0.25 else ("#f59e0b" if psi >= 0.10 else "#76b900")
        w = int((psi / max_psi) * 260)
        svg.append(f'<text x="20" y="{y + 13}" font-size="11" fill="#cbd5e1">{name}</text>')
        svg.append(f'<rect x="145" y="{y}" width="{max(4, w)}" height="16" fill="{color}" rx="3" />')
        svg.append(f'<text x="{155 + max(4, w)}" y="{y + 13}" font-size="11" fill="{color}">{psi:.3f}</text>')
        y += 26
    svg.append('</svg>')
    return "\n".join(svg)
