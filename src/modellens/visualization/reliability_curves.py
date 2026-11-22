"""SVG generation for selective risk-coverage curves and ROC curves."""
from typing import List

def render_risk_coverage_curve_svg(coverages: List[float], risks: List[float],
                                   width: int = 480, height: int = 300) -> str:
    """Renders SVG Selective Risk vs Coverage Trade-off curve."""
    ox, oy = 60, 240
    plot_w, plot_h = 380, 180
    
    svg = [f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:sans-serif;">']
    svg.append('<text x="20" y="25" font-size="15" font-weight="bold" fill="#0f172a">ModelLens: Selective Risk vs Coverage</text>')
    
    # Axes
    svg.append(f'<line x1="{ox}" y1="{oy}" x2="{ox + plot_w}" y2="{oy}" stroke="#94a3b8" stroke-width="1.5" />')
    svg.append(f'<line x1="{ox}" y1="{oy}" x2="{ox}" y2="{oy - plot_h}" stroke="#94a3b8" stroke-width="1.5" />')
    
    points = []
    for c, r in zip(coverages, risks):
        px = ox + int(c * plot_w)
        py = oy - int(min(1.0, r) * plot_h)
        points.append(f"{px},{py}")
        svg.append(f'<circle cx="{px}" cy="{py}" r="3" fill="#6366f1" />')
        
    svg.append(f'<polyline fill="none" stroke="#4f46e5" stroke-width="2.5" points="{" ".join(points)}" />')
    
    # Axis labels
    svg.append(f'<text x="{ox + plot_w // 2}" y="{oy + 35}" font-size="12" fill="#475569" text-anchor="middle">Coverage (Accepted Predictions Ratio)</text>')
    svg.append(f'<text x="18" y="{oy - plot_h // 2}" font-size="12" fill="#475569" transform="rotate(-90 18 {oy - plot_h // 2})" text-anchor="middle">Selective Risk (Error Rate)</text>')
    
    svg.append('</svg>')
    return "\n".join(svg)
