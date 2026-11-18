"""SVG visualization for explanation stability profiles."""
from typing import Dict, List

def render_stability_curve_svg(noise_levels: List[float], stability_scores: List[float],
                               metric_name: str = "Spearman Rank Correlation",
                               width: int = 500, height: int = 280) -> str:
    """Renders SVG curve showing explanation stability degradation vs perturbation noise."""
    svg = [f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:sans-serif;">']
    svg.append(f'<text x="20" y="25" font-size="15" font-weight="bold" fill="#0f172a">Explanation Stability vs Noise: {metric_name}</text>')
    
    # Coordinate box
    ox, oy = 60, 230
    plot_w, plot_h = 400, 170
    
    # Draw axes
    svg.append(f'<line x1="{ox}" y1="{oy}" x2="{ox + plot_w}" y2="{oy}" stroke="#94a3b8" stroke-width="1.5" />')
    svg.append(f'<line x1="{ox}" y1="{oy}" x2="{ox}" y2="{oy - plot_h}" stroke="#94a3b8" stroke-width="1.5" />')
    
    # Labels
    svg.append(f'<text x="{ox + plot_w // 2}" y="{oy + 35}" font-size="12" fill="#64748b" text-anchor="middle">Perturbation Noise (sigma)</text>')
    svg.append(f'<text x="15" y="{oy - plot_h // 2}" font-size="11" fill="#64748b" transform="rotate(-90 15 {oy - plot_h // 2})" text-anchor="middle">Stability</text>')
    
    if len(noise_levels) >= 2:
        max_noise = max(noise_levels) or 1.0
        points = []
        for nl, val in zip(noise_levels, stability_scores):
            px = ox + int((nl / max_noise) * plot_w)
            py = oy - int(val * plot_h)
            points.append((px, py))
            svg.append(f'<circle cx="{px}" cy="{py}" r="4" fill="#3b82f6" />')
            
        pts_str = " ".join(f"{x},{y}" for x, y in points)
        svg.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="{pts_str}" />')

    svg.append('</svg>')
    return "\n".join(svg)
