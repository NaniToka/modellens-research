"""SVG generation for reliability diagrams and calibration curves."""
from typing import List

def render_reliability_diagram_svg(y_true: List[int], y_probs: List[float], n_bins: int = 10,
                                   width: int = 450, height: int = 400) -> str:
    """
    Renders standalone SVG reliability diagram with diagonal identity calibration
    and shaded calibration gap bars.
    """
    bin_boundaries = [i / float(n_bins) for i in range(n_bins + 1)]
    confs, accs, counts = [], [], []

    for m in range(n_bins):
        low, high = bin_boundaries[m], bin_boundaries[m + 1]
        indices = [i for i, p in enumerate(y_probs) if (p >= low and p < high) or (m == n_bins - 1 and p >= low and p <= high)]
        if indices:
            confs.append(sum(y_probs[i] for i in indices) / len(indices))
            accs.append(sum(y_true[i] for i in indices) / len(indices))
            counts.append(len(indices))
        else:
            confs.append((low + high) / 2.0)
            accs.append(0.0)
            counts.append(0)

    ox, oy = 60, 320
    plot_dim = 260
    
    svg = [f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:sans-serif;">']
    svg.append('<text x="20" y="30" font-size="16" font-weight="bold" fill="#0f172a">ModelLens: Reliability Diagram</text>')
    
    # Axes
    svg.append(f'<line x1="{ox}" y1="{oy}" x2="{ox + plot_dim}" y2="{oy}" stroke="#94a3b8" stroke-width="1.5" />')
    svg.append(f'<line x1="{ox}" y1="{oy}" x2="{ox}" y2="{oy - plot_dim}" stroke="#94a3b8" stroke-width="1.5" />')
    # Diagonal identity
    svg.append(f'<line x1="{ox}" y1="{oy}" x2="{ox + plot_dim}" y2="{oy - plot_dim}" stroke="#cbd5e1" stroke-width="1.5" stroke-dasharray="4" />')
    
    # Bars
    bar_w = plot_dim / float(n_bins)
    for m in range(n_bins):
        if counts[m] == 0:
            continue
        bx = ox + m * bar_w
        acc_h = accs[m] * plot_dim
        conf_h = confs[m] * plot_dim
        
        # Draw confidence gap
        gap_y = min(oy - acc_h, oy - conf_h)
        gap_h = abs(acc_h - conf_h)
        svg.append(f'<rect x="{bx + 2}" y="{gap_y}" width="{bar_w - 4}" height="{gap_h}" fill="#fca5a5" opacity="0.6" />')
        # Draw accuracy bar
        svg.append(f'<rect x="{bx + 2}" y="{oy - acc_h}" width="{bar_w - 4}" height="{acc_h}" fill="#3b82f6" opacity="0.8" rx="2" />')

    # Axis labels
    svg.append(f'<text x="{ox + plot_dim // 2}" y="{oy + 35}" font-size="12" fill="#475569" text-anchor="middle">Confidence</text>')
    svg.append(f'<text x="18" y="{oy - plot_dim // 2}" font-size="12" fill="#475569" transform="rotate(-90 18 {oy - plot_dim // 2})" text-anchor="middle">Observed Accuracy</text>')
    
    svg.append('</svg>')
    return "\n".join(svg)
