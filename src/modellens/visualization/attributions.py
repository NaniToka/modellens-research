"""SVG visualization generators for feature attributions."""
from typing import List, Tuple
from ..explainability.base import AttributionResult

def render_feature_importance_svg(ranked_features: List[Tuple[str, float]], width: int = 500, height: int = 300) -> str:
    """Generate crisp standalone SVG horizontal bar chart for global feature importance."""
    if not ranked_features:
        return "<svg></svg>"
    
    max_val = max(val for _, val in ranked_features) or 1.0
    bar_height = 20
    gap = 10
    start_y = 40
    
    svg = [f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:sans-serif;">']
    svg.append(f'<text x="20" y="25" font-size="16" font-weight="bold" fill="#1e293b">ModelLens: Global Feature Importance</text>')
    
    for idx, (name, val) in enumerate(ranked_features[:8]):
        y = start_y + idx * (bar_height + gap)
        w = int((val / max_val) * (width - 200))
        svg.append(f'<text x="20" y="{y + 15}" font-size="12" fill="#475569">{name}</text>')
        svg.append(f'<rect x="150" y="{y}" width="{w}" height="{bar_height}" fill="#2563eb" rx="3" />')
        svg.append(f'<text x="{160 + w}" y="{y + 15}" font-size="11" fill="#64748b">{val:.3f}</text>')
        
    svg.append('</svg>')
    return "\n".join(svg)

def render_waterfall_svg(result: AttributionResult, width: int = 500, height: int = 320) -> str:
    """Generate standalone SVG waterfall chart for an individual local explanation."""
    svg = [f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:sans-serif;">']
    svg.append(f'<text x="20" y="25" font-size="16" font-weight="bold" fill="#1e293b">ModelLens: Local Attribution Waterfall</text>')
    
    base_val = result.base_value
    pred_val = result.prediction_value
    svg.append(f'<text x="20" y="48" font-size="12" fill="#64748b">E[f(x)] = {base_val:.3f}  -->  f(x) = {pred_val:.3f}</text>')
    
    y = 70
    for name, attr in zip(result.feature_names[:6], result.attributions[:6]):
        fill = "#10b981" if attr >= 0 else "#ef4444"
        bar_w = min(150, int(abs(attr) * 200))
        svg.append(f'<text x="20" y="{y + 14}" font-size="12" fill="#334155">{name}</text>')
        svg.append(f'<rect x="140" y="{y}" width="{bar_w}" height="18" fill="{fill}" rx="2" />')
        sign = "+" if attr >= 0 else ""
        svg.append(f'<text x="{150 + bar_w}" y="{y + 14}" font-size="11" fill="#475569">{sign}{attr:.3f}</text>')
        y += 28
        
    svg.append('</svg>')
    return "\n".join(svg)
