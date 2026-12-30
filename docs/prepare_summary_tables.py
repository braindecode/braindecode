"""Generate ``models_summary_table.html`` and ``models_analysis.html`` from CSV.

Uses only the Python standard library (``csv``, ``json``, ``html``) with an
mtime fast-path so incremental Sphinx builds skip regeneration when inputs are
unchanged and do not require ``pandas`` or ``plotly`` at build time.
"""

from __future__ import annotations

import ast
import csv
import html
import json
import math
import re
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

_DOCS_DIR = Path(__file__).resolve().parent
_PAPERS = _DOCS_DIR / "sphinxext/model_citations.json"
_HUBS = _DOCS_DIR / "sphinxext/model_hubs.json"
_DEFAULT_OUT_HTML = "_static/model/models_analysis.html"
_PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"
_FONT_FAMILY = (
    "Inter, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif"
)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and value != value:  # NaN check without math/pandas
        return True
    return str(value).strip() == ""


def _coerce_rows(rows_or_df: Any) -> list[dict[str, Any]]:
    if hasattr(rows_or_df, "to_dict"):
        return list(rows_or_df.to_dict("records"))
    return [dict(row) for row in rows_or_df]


def gen_models_visualization(
    rows_or_df: Iterable[dict[str, Any]],
    out_html: str = _DEFAULT_OUT_HTML,
    bar_color: str = "#2a527a",
) -> str:
    rows = _coerce_rows(rows_or_df)

    replace_pipeline = {
        "EEGNet": "EEGNet",
        "TSception": "TSception",
        "ShallowFBCSPNet": "ShallowNet",
        "AttentionBaseNet": "AttnBaseNet",
        "SleepStagerChambon2018": "SleepChambon2018",
        "SleepStagerBlanco2020": "SleepBlanco2020",
    }
    label_map = {
        "SignalJEPA_PostLocal": "sJEPA<sub>pos</sub>",
        "SignalJEPA_PreLocal": "sJEPA<sub>pre</sub>",
        "SignalJEPA_Contextual": "sJEPA<sub>con</sub>",
    }

    param_pairs: list[tuple[int | float, str]] = []
    app_counter: Counter[str] = Counter()

    for row in rows:
        raw_model = str(row.get("Model") or "").strip()
        model_label = replace_pipeline.get(raw_model, raw_model)

        raw_params = row.get("#Parameters")
        if not _is_missing(raw_params):
            try:
                num_val = float(str(raw_params).strip().replace(",", ""))
                param_val: int | float = (
                    int(num_val) if num_val.is_integer() else num_val
                )
                param_pairs.append((param_val, model_label))
            except ValueError:
                pass

        raw_app = row.get("Application")
        if not _is_missing(raw_app):
            for token in str(raw_app).split(","):
                cleaned = token.strip()
                if cleaned:
                    app_counter[cleaned] += 1

    param_pairs.sort(key=lambda item: item[0])
    param_x = [item[0] for item in param_pairs]
    param_y = [item[1] for item in param_pairs]

    sorted_apps = sorted(app_counter.items(), key=lambda kv: kv[1])
    app_y = [item[0] for item in sorted_apps]
    app_x = [item[1] for item in sorted_apps]
    par_alias = {p: p.replace(" ", "<br>") for p in app_y}

    row_px_left = 26
    row_px_right = 28
    dynamic_h = max(
        520, 120 + max(len(param_pairs) * row_px_left, len(sorted_apps) * row_px_right)
    )

    traces = [
        {
            "type": "bar",
            "x": param_x,
            "y": param_y,
            "orientation": "h",
            "marker": {"color": bar_color, "line": {"color": "#163350", "width": 0.8}},
            "hovertemplate": "<b>%{y}</b><br>#Params: %{x:,}<extra></extra>",
            "xaxis": "x",
            "yaxis": "y",
        },
        {
            "type": "bar",
            "x": app_x,
            "y": app_y,
            "orientation": "h",
            "text": app_x,
            "textposition": "auto",
            "insidetextfont": {"color": "#ffffff"},
            "marker": {"color": bar_color, "line": {"color": "#163350", "width": 0.8}},
            "hovertemplate": "%{y}: %{x}<extra></extra>",
            "xaxis": "x2",
            "yaxis": "y2",
        },
    ]

    # Match make_subplots(rows=1, cols=2, column_widths=[0.76, 0.24], horizontal_spacing=0.10):
    # usable width = 0.90 -> col 1 = [0.0, 0.684], col 2 = [0.784, 1.0].
    layout = {
        "height": dynamic_h,
        "bargap": 0.32,
        "margin": {"l": 140, "r": 30, "t": 60, "b": 50},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "showlegend": False,
        "font": {"family": _FONT_FAMILY, "size": 14, "color": "#121821"},
        "uniformtext": {"minsize": 10, "mode": "hide"},
        "xaxis": {
            "domain": [0.0, 0.684],
            "anchor": "y",
            "type": "log",
            "title": {"text": "#Parameters (log scale)"},
            "showline": True,
            "linecolor": "rgba(18,33,51,0.32)",
            "linewidth": 1,
            "showgrid": True,
            "gridcolor": "rgba(18,33,51,0.14)",
            "gridwidth": 1,
            "minor": {
                "showgrid": True,
                "dtick": "D1",
                "gridcolor": "rgba(18,33,51,0.07)",
                "griddash": "dot",
                "gridwidth": 0.5,
            },
            "tickformat": "~s",
            "ticks": "outside",
            "ticklen": 6,
        },
        "yaxis": {
            "domain": [0.0, 1.0],
            "anchor": "x",
            "title": {"text": "Model"},
            "showline": True,
            "linecolor": "rgba(18,33,51,0.32)",
            "linewidth": 1,
            "categoryorder": "array",
            "categoryarray": param_y,
            "labelalias": label_map,
            "automargin": True,
        },
        "xaxis2": {
            "domain": [0.784, 1.0],
            "anchor": "y2",
            "title": {"text": "Count"},
            "showline": True,
            "linecolor": "rgba(18,33,51,0.32)",
            "linewidth": 1,
            "showgrid": True,
            "gridcolor": "rgba(18,33,51,0.12)",
            "ticks": "outside",
            "ticklen": 6,
        },
        "yaxis2": {
            "domain": [0.0, 1.0],
            "anchor": "x2",
            "showline": True,
            "linecolor": "rgba(18,33,51,0.32)",
            "linewidth": 1,
            "labelalias": par_alias,
            "automargin": True,
        },
        "annotations": [
            {
                "text": "<b>a</b>  Model complexity (log₁₀ #parameters)",
                "x": 0.0,
                "y": 1.01,
                "xref": "paper",
                "yref": "paper",
                "xanchor": "left",
                "yanchor": "bottom",
                "showarrow": False,
                "font": {"size": 15, "color": "#121821", "family": _FONT_FAMILY},
            },
            {
                "text": "<b>b</b>  Models per application",
                "x": 0.784,
                "y": 1.01,
                "xref": "paper",
                "yref": "paper",
                "xanchor": "left",
                "yanchor": "bottom",
                "showarrow": False,
                "font": {"size": 15, "color": "#121821", "family": _FONT_FAMILY},
            },
        ],
    }

    config = {
        "responsive": True,
        "displaylogo": False,
        "modeBarButtonsToRemove": ["lasso2d", "select2d"],
    }

    if out_html == _DEFAULT_OUT_HTML:
        out_path = _DOCS_DIR / out_html
    else:
        out_path = Path(out_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    theme_sync_js = (
        "(function(){"
        'var el=document.getElementById("models-analysis");'
        "if(!el)return;"
        f"var traces={json.dumps(traces, ensure_ascii=False)};"
        f"var layout={json.dumps(layout, ensure_ascii=False)};"
        f"var config={json.dumps(config)};"
        "function themeSpec(dark){"
        "return dark?{"
        'ink:"#eef2f7",grid:"rgba(241,236,225,0.14)",minor:"rgba(241,236,225,0.06)",'
        'spine:"rgba(241,236,225,0.32)",bar:"#2d6da8",line:"#7db4e6"'
        "}:{"
        'ink:"#121821",grid:"rgba(18,33,51,0.14)",minor:"rgba(18,33,51,0.07)",'
        f'spine:"rgba(18,33,51,0.32)",bar:{json.dumps(bar_color)},line:"#163350"'
        "};}"
        "function applyToSpec(dark){"
        "var s=themeSpec(dark);"
        "layout.font.color=s.ink;"
        "layout.annotations[0].font.color=s.ink;"
        "layout.annotations[1].font.color=s.ink;"
        "layout.xaxis.gridcolor=s.grid;"
        "layout.xaxis.minor.gridcolor=s.minor;"
        "layout.xaxis.linecolor=s.spine;"
        "layout.yaxis.linecolor=s.spine;"
        "layout.xaxis2.gridcolor=s.grid;"
        "layout.xaxis2.linecolor=s.spine;"
        "layout.yaxis2.linecolor=s.spine;"
        "traces[0].marker={color:s.bar,line:{color:s.line,width:0.8}};"
        "traces[1].marker={color:s.bar,line:{color:s.line,width:0.8}};"
        "}"
        'applyToSpec(document.documentElement.dataset.theme==="dark");'
        'Plotly.newPlot("models-analysis", traces, layout, config);'
        "new MutationObserver(function(){"
        'var s=themeSpec(document.documentElement.dataset.theme==="dark");'
        "Plotly.relayout(el,{"
        '"font.color":s.ink,'
        '"annotations[0].font.color":s.ink,'
        '"annotations[1].font.color":s.ink,'
        '"xaxis.gridcolor":s.grid,'
        '"xaxis.minor.gridcolor":s.minor,'
        '"xaxis.linecolor":s.spine,'
        '"yaxis.linecolor":s.spine,'
        '"xaxis2.gridcolor":s.grid,'
        '"xaxis2.linecolor":s.spine,'
        '"yaxis2.linecolor":s.spine'
        "});"
        'Plotly.restyle(el,{"marker.color":s.bar,"marker.line.color":s.line});'
        '}).observe(document.documentElement,{attributes:true,attributeFilter:["data-theme"]});'
        "})();"
    )

    snippet = (
        "<div>"
        '<script type="text/javascript">'
        "window.PlotlyConfig = {MathJaxConfig: 'local'};"
        "</script>"
        f'<script charset="utf-8" src="{_PLOTLY_CDN}"></script>'
        f'<div id="models-analysis" class="plotly-graph-div" '
        f'style="height:{dynamic_h}px; width:100%;"></div>'
        f'<script type="text/javascript">{theme_sync_js}</script>'
        "</div>\n"
    )
    out_path.write_text(snippet, encoding="utf-8")
    return str(out_path)


def _render_summary_table(rows, sources):
    """Read the cited year from the model introduction without importing torch."""
    years = {}
    for path in sources:
        for node in ast.parse(path.read_bytes()).body:
            if isinstance(node, ast.ClassDef):
                intro = (ast.get_docstring(node) or "").partition("\n")[0]
                if match := re.search(r"\(((?:19|20)\d{2})\)", intro):
                    years[node.name] = match[1]

    papers = json.loads(_PAPERS.read_text(encoding="utf8"))
    hubs = json.loads(_HUBS.read_text(encoding="utf8"))
    filters = "".join(
        f'<select name="{key}" aria-label="{label}"><option value="">{label}</option></select>'
        for key, label in zip(
            ("app", "signal", "arch", "task"),
            ("Application", "Modality", "Architecture", "Task"),
        )
    )
    parts = [
        f"""
<section id="model-catalog" aria-label="Model catalogue">
<form hidden>
  <input type="search" name="model" aria-label="Search models" placeholder="Search models, papers, tasks…">
  <select name="sort" aria-label="Sort by">
    <option value="name">Name A–Z</option><option value="year">Newest first</option>
    <option value="cites">Most cited</option><option value="count">Smallest first</option>
    <option value="large">Largest first</option><option value="rate">Sampling rate</option>
  </select>
  <output aria-live="polite"></output><button type="reset">Reset</button>
  <div>{filters}<label><input type="checkbox" name="weights"> Pretrained</label></div>
</form>
<p hidden>No matches. Try another search or reset the filters.</p>
<table aria-label="Braindecode models">
<thead><tr><th>Model</th><th>Architecture</th><th>Year</th><th>Parameters <small>log scale</small></th><th>Citations</th><th aria-label="Details"></th></tr></thead>"""
    ]
    for row in sorted(rows, key=lambda r: r["Model"].casefold()):
        name = row["Model"]
        paper = papers.get(name, {})
        cited = paper.get("citations")
        source = "Semantic Scholar" if paper.get("source") == "s2" else "OpenAlex"
        reference = (
            f"{paper['paper']} · {source}, {paper['retrieved']}"
            if paper
            else "Citation data unavailable"
        )
        year = years.get(name, "")
        count = int(row["#Parameters"].replace(",", ""))
        r = {k: html.escape(v) for k, v in row.items()}
        model = r["Model"]
        arch = (
            r["Categorization"]
            .replace("Attention/Transformer", "Attention")
            .replace("Foundation Model", "Foundation")
            .replace(",", " · ")
        )
        weights = (
            f'<a href="https://huggingface.co/{html.escape(hubs[name])}">Weights ↗</a>'
            if name in hubs
            else ""
        )
        fields = "".join(
            f"<div><dt>{label}</dt><dd>{r[key]}</dd></div>"
            for label, key in (
                ("Required inputs", "Hyperparameters"),
                ("Output shape", "Output"),
                ("Time axis", "Time axis"),
                ("Channel axis", "Channel axis"),
                ("Cropped decoding", "Cropped decoding"),
            )
        )
        methods = ", ".join(
            k for k in ("adapt_input", "reset_head", "return_features") if r[k] == "yes"
        )
        setup = (
            "# Supply chs_info from your recording.\n"
            if "chs_info=chs_info" in r["get_#Parameters"]
            else ""
        )
        parts.append(f"""
<tbody data-count="{count}" data-rate="{r["Sampling Frequency (Hz)"]}" data-year="{year}" data-cites="{cited if cited is not None else ""}"
 data-app="{r["Application"]}" data-signal="{r["Modality"]}" data-arch="{r["Categorization"]}" data-task="{r["Type"]}">
<tr>
<th scope="row"><a href="../generated/braindecode.models.{model}.html">{model}</a><small>{r["Modality"]} · {r["Application"]}</small></th>
<td>{arch}</td><td>{year or "—"}</td>
<td>{count:,}<i style="--x:{100 * (math.log10(count) - 2) / 7:.2f}%"></i></td>
<td>{f"{cited:,}" if cited is not None else "—"}</td>
<td><details><summary aria-label="Details for {model}" aria-controls="info-{model}"></summary></details></td>
</tr><tr id="info-{model}"><td colspan="6">
<small>{arch} · {f"{cited:,} citations" if cited is not None else "Citations unavailable"}</small><strong>{r["Type"]} · {r["Sampling Frequency (Hz)"]} Hz</strong> {weights}
<dl>{fields}</dl>
<pre><code>from braindecode.models import {model}
{setup}model = {r["get_#Parameters"]}</code></pre>
{html.escape(reference)}<small>{"Methods · " + methods if methods else ""}</small>
</td></tr></tbody>""")
    return "".join(parts) + "</table></section>"


def main(
    source_dir: str,
    target_dir: str,
    out_html: str = _DEFAULT_OUT_HTML,
    force: bool = False,
) -> None:
    target_path = Path(target_dir)
    target_path.mkdir(parents=True, exist_ok=True)
    csv_files = sorted(Path(source_dir).glob("*.csv"))
    if not csv_files:
        return

    table_path = target_path / "models_summary_table.html"
    analysis_path = (
        _DOCS_DIR / out_html if out_html == _DEFAULT_OUT_HTML else Path(out_html)
    )

    sources = list(Path(source_dir).glob("*.py"))
    if not force and table_path.is_file() and analysis_path.is_file():
        newest_input = max(
            *(f.stat().st_mtime for f in [*csv_files, *sources, _PAPERS, _HUBS]),
            Path(__file__).stat().st_mtime,
        )
        oldest_output = min(table_path.stat().st_mtime, analysis_path.stat().st_mtime)
        if oldest_output >= newest_input:
            return

    for csv_path in csv_files:
        print(f"Processing {csv_path} -> {table_path}")
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh, skipinitialspace=True)
            rows = [
                {
                    k: (v.strip() if isinstance(v, str) else "")
                    for k, v in row.items()
                    if k
                }
                for row in reader
            ]
        gen_models_visualization(rows, out_html=str(analysis_path))
        table_path.write_text(_render_summary_table(rows, sources), encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("source_dir", type=str)
    parser.add_argument("target_dir", type=str)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    main(args.source_dir, args.target_dir, force=args.force)
    print(args.target_dir)
