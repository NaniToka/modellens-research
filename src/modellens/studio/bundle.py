"""Single-file standalone distribution builder compiling ModelLens Studio assets into dashboard/index.html."""
import re
from pathlib import Path
from typing import Optional

WEB_DIR = Path(__file__).resolve().parent / "web"
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent.parent.parent / "dashboard" / "index.html"

_CSS_ORDER = ["tokens.css", "layout.css", "components.css"]
_JS_ORDER = [
    "state.js",
    "views_overview.js",
    "views_calibration.js",
    "views_explainability.js",
    "views_shortcut_drift.js",
    "views_reliability.js",
    "views_inspector.js",
    "views_telemetry.js",
    "app.js",
]


def _strip_es_module_syntax(js_source: str) -> str:
    """Strips ES module imports (single and multi-line) and export modifiers for standalone IIFE bundling."""
    cleaned = re.sub(
        r"^\s*import\s+(?:[\s\S]*?)\s+from\s+['\"][^'\"]+['\"]\s*;?[ \t]*\n?",
        "",
        js_source,
        flags=re.MULTILINE,
    )
    cleaned = re.sub(r"^export\s+(?=(async\s+function|function|const|let|var|class)\b)", "", cleaned, flags=re.MULTILINE)
    return cleaned.strip()


def build_standalone_dashboard(output_path: Optional[str] = None) -> Path:
    """Bundles Studio HTML, layered CSS tokens, and client JS modules into a single zero-server HTML file."""
    dest = Path(output_path) if output_path else DEFAULT_OUTPUT
    dest.parent.mkdir(parents=True, exist_ok=True)

    html_src = (WEB_DIR / "index.html").read_text(encoding="utf-8")

    css_chunks = []
    for css_name in _CSS_ORDER:
        css_text = (WEB_DIR / "styles" / css_name).read_text(encoding="utf-8").strip()
        css_chunks.append(f"/* --- {css_name} --- */\n{css_text}")
    inline_style = "<style>\n" + "\n\n".join(css_chunks) + "\n  </style>"

    # Remove existing external <link rel="stylesheet"> tags to styles/* and inject inline style once
    html_no_links = re.sub(
        r"\s*<link\s+rel=[\"']stylesheet[\"']\s+href=[\"']styles/[^\"']+[\"']\s*/?>\s*\n?",
        "\n",
        html_src,
    )
    html_with_css = html_no_links.replace("</head>", f"  {inline_style}\n</head>", 1)

    js_chunks = []
    for js_name in _JS_ORDER:
        raw_js = (WEB_DIR / "js" / js_name).read_text(encoding="utf-8")
        js_chunks.append(f"// --- {js_name} ---\n{_strip_es_module_syntax(raw_js)}")
    inline_script = "<script>\n(function() {\n\"use strict\";\n\n" + "\n\n".join(js_chunks) + "\n\n})();\n  </script>"

    bundled = re.sub(
        r"<script\s+type=[\"']module[\"']\s+src=[\"']js/app\.js[\"']\s*>\s*</script>",
        lambda _: inline_script,
        html_with_css,
    )
    dest.write_text(bundled, encoding="utf-8")
    return dest


if __name__ == "__main__":
    print(f"Built standalone dashboard: {build_standalone_dashboard()}")
