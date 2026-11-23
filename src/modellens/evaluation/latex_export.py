"""Export utilities for LaTeX booktabs and Markdown tables."""
from typing import List

def export_latex_table(headers: List[str], rows: List[List[str]], caption: str = "", label: str = "") -> str:
    """Generates LaTeX booktabs formatted table."""
    cols_def = "l" + "c" * (len(headers) - 1)
    latex = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{cols_def}}}",
        "\\toprule",
        " & ".join(headers) + " \\\\",
        "\\midrule"
    ]
    for row in rows:
        latex.append(" & ".join(str(cell) for cell in row) + " \\\\")
    latex.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}"
    ])
    return "\n".join(latex)
