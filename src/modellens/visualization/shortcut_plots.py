"""SVG generation for shortcut reliance and silent failure diagnostics."""
from typing import Dict, Any

def render_shortcut_failure_svg(width: int = 500, height: int = 280) -> str:
    """Renders SVG comparison of IID accuracy vs Reversal accuracy and Silent Failure Rate."""
    svg = [f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:sans-serif;">']
    svg.append('<text x="20" y="25" font-size="15" font-weight="bold" fill="#0f172a">ModelLens: Shortcut Reversal Failure Analysis</text>')
    
    models = ["Logistic Reg", "Random Forest", "MLP Neural"]
    iid_acc = [0.965, 0.955, 0.970]
    rev_acc = [0.280, 0.340, 0.250]
    sfr = [0.640, 0.580, 0.710]
    
    ox, oy = 120, 70
    row_h = 60
    for idx, name in enumerate(models):
        y = oy + idx * row_h
        svg.append(f'<text x="20" y="{y + 20}" font-size="12" font-weight="600" fill="#334155">{name}</text>')
        # IID bar
        w_iid = int(iid_acc[idx] * 250)
        svg.append(f'<rect x="{ox}" y="{y}" width="{w_iid}" height="14" fill="#10b981" rx="2" />')
        svg.append(f'<text x="{ox + w_iid + 5}" y="{y + 11}" font-size="10" fill="#10b981">{iid_acc[idx]:.2f}</text>')
        
        # Reversal bar
        w_rev = int(rev_acc[idx] * 250)
        svg.append(f'<rect x="{ox}" y="{y + 18}" width="{w_rev}" height="14" fill="#ef4444" rx="2" />')
        svg.append(f'<text x="{ox + w_rev + 5}" y="{y + 29}" font-size="10" fill="#ef4444">{rev_acc[idx]:.2f}</text>')

    # Legend
    svg.append('<rect x="120" y="250" width="12" height="12" fill="#10b981" rx="2" />')
    svg.append('<text x="138" y="261" font-size="11" fill="#475569">IID Test Accuracy</text>')
    svg.append('<rect x="260" y="250" width="12" height="12" fill="#ef4444" rx="2" />')
    svg.append('<text x="278" y="261" font-size="11" fill="#475569">Reversal Accuracy (Collapse)</text>')
    
    svg.append('</svg>')
    return "\n".join(svg)
