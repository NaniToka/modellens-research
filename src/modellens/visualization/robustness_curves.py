"""SVG generation for model degradation curves under shift."""
from typing import List

def render_degradation_curve_svg(noise_levels: List[float], accuracies: List[float],
                                 eces: List[float], width: int = 480, height: int = 300) -> str:
    """Renders dual SVG curves showing Accuracy dropping and ECE rising under shift."""
    ox, oy = 60, 240
    plot_w, plot_h = 380, 180
    
    svg = [f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:sans-serif;">']
    svg.append('<text x="20" y="25" font-size="15" font-weight="bold" fill="#0f172a">ModelLens: Robustness Degradation</text>')
    
    # Axes
    svg.append(f'<line x1="{ox}" y1="{oy}" x2="{ox + plot_w}" y2="{oy}" stroke="#94a3b8" stroke-width="1.5" />')
    svg.append(f'<line x1="{ox}" y1="{oy}" x2="{ox}" y2="{oy - plot_h}" stroke="#94a3b8" stroke-width="1.5" />')
    
    max_nl = max(noise_levels) or 1.0
    acc_pts, ece_pts = [], []
    for nl, acc, ece in zip(noise_levels, accuracies, eces):
        px = ox + int((nl / max_nl) * plot_w)
        py_acc = oy - int(acc * plot_h)
        py_ece = oy - int(min(1.0, ece) * plot_h)
        acc_pts.append(f"{px},{py_acc}")
        ece_pts.append(f"{px},{py_ece}")
        svg.append(f'<circle cx="{px}" cy="{py_acc}" r="3" fill="#10b981" />')
        svg.append(f'<circle cx="{px}" cy="{py_ece}" r="3" fill="#ef4444" />')
        
    svg.append(f'<polyline fill="none" stroke="#10b981" stroke-width="2" points="{" ".join(acc_pts)}" />')
    svg.append(f'<polyline fill="none" stroke="#ef4444" stroke-width="2" points="{" ".join(ece_pts)}" stroke-dasharray="3" />')
    
    # Legend
    svg.append(f'<text x="{ox + plot_w - 120}" y="45" font-size="11" fill="#10b981">― Accuracy</text>')
    svg.append(f'<text x="{ox + plot_w - 120}" y="60" font-size="11" fill="#ef4444">┄ ECE (Error)</text>')
    
    svg.append('</svg>')
    return "\n".join(svg)
