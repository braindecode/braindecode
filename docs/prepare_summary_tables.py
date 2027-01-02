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


def _compact_params(count: int) -> str:
    """Round to one decimal and promote values like 999.99k to 1M."""
    value = float(count)
    for unit in ("", "k", "M", "B"):
        if round(value, 1) < 1000 or unit == "B":
            break
        value /= 1000
    return f"{value:.1f}".removesuffix(".0") + unit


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
    signals = Counter(
        value.strip() for row in rows for value in row["Modality"].split(",")
    )
    icons = {
        "": "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
        "EEG": "M2 12h3l2-6 3 14 4-17 3 13 2-4h3",
        "MEG": "M4 4v9a8 8 0 0 0 16 0V4h-5v9a3 3 0 0 1-6 0V4z M4 9h5 M15 9h5",
        "iEEG": "M4 4l16 16 M20 4 4 20 M3 3h3v3H3z M18 3h3v3h-3z M3 18h3v3H3z M18 18h3v3h-3z",
        "fNIRS": "M3 6h5v4H3z M16 6h5v4h-5z M5 10a7 9 0 0 0 14 0 M8 10a4 5 0 0 0 8 0",
        "sEMG": "M2 12h2 M7 8v8 M10 3v18 M13 7v10 M16 5v14 M19 10v4 M22 12h-1",
        "fMRI": "M12 2 2 7l10 5 10-5z M2 12l10 5 10-5 M2 17l10 5 10-5",
    }
    modalities = "".join(
        f'<label><input type="radio" name="signal" value="{html.escape(signal)}" {"checked" if not signal else ""}>'
        f'<svg viewBox="0 0 24 24" aria-hidden="true"><path d="{icons.get(signal, icons[""])}"/></svg>'
        f"<span>{html.escape(signal) or 'All <span>models</span>'}</span> <b>{count}</b></label>"
        for signal, count in [("", len(rows)), *signals.most_common()]
    )
    filters = "".join(
        f'<select name="{key}" aria-label="{label}"><option value="">{label}</option></select>'
        for key, label in (
            ("app", "Application"),
            ("arch", "Architecture"),
            ("task", "Task"),
        )
    )
    capabilities = {
        "adapt_input": "Adapt input",
        "reset_head": "Reset head",
        "return_features": "Features",
        "Cropped decoding": "Cropped",
    }
    headings = "".join(
        f'<th class="cap" data-method="{key}">{label}</th>'
        for key, label in capabilities.items()
    )
    parts = [
        f"""
<section id="model-catalog" aria-label="Model catalogue">
<form hidden>
  <div class="signals" role="group" aria-label="Signal type">{modalities}</div>
  <div class="filters">
    <input type="search" name="model" aria-label="Search models" placeholder="Search models or papers">
    <label class="refine"><input type="checkbox" name="refine">Filters</label>
    {filters}<label><input type="checkbox" name="weights"> Pretrained</label>
  </div>
  <div class="tools">
    <div class="views" role="group" aria-label="Compare models by">
      <label><input type="radio" name="view" checked>Overview</label>
      <label><input type="radio" name="view" value="capabilities">Capabilities</label>
    </div>
    <output aria-live="polite"></output><button type="reset" hidden>Reset</button>
    <select name="sort" aria-label="Sort by">
      <option value="name">Name A–Z</option><option value="year">Newest first</option>
      <option value="cites">Most cited</option><option value="count">Smallest first</option>
      <option value="large">Largest first</option><option value="rate">Sampling rate</option>
    </select>
  </div>
</form>
<details class="guide"><summary>Table guide</summary>
<p><strong>Overview.</strong> Select a model for its API or expand it for the example.
Hover over, focus or tap a parameter count to see the exact total for that example.
Bars use a log scale (100 to 1 billion). Years indicate when models were introduced.
Citations are dated snapshots. Weights links open listed checkpoints. A dash means no data.</p>
<p><strong>Capabilities.</strong> Window and Channels show whether the input length and
channel count are fixed or free to vary. Dense models give more predictions for longer inputs.
The remaining columns show support for input adaptation, head resets, feature extraction
and cropped decoding. Sampling rates sort by the lowest listed value.</p>
</details>
<p hidden>No models match. Try a different search or reset the filters.</p>
<table aria-label="Braindecode models">
<thead><tr><th>Model</th>
<th class="overview arch">Architecture</th><th class="overview task">Task</th>
<th class="overview year">Year</th><th class="rate">Hz</th>
<th class="overview size">Parameters</th><th class="overview cites">Citations</th>
<th class="overview weights">Weights</th>
<th class="cap axis">Window</th><th class="cap axis">Channels</th>{headings}</tr></thead>"""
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
            .split(",")
        )
        weights = (
            f'<a href="https://huggingface.co/{html.escape(hubs[name])}" aria-label="Hub weights for {model}">Hub ↗</a>'
            if name in hubs
            else "—"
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
        support = "".join(
            f'<td class="cap" data-method="{key}"><span data-support="{r[key]}">{r[key]}</span></td>'
            for key in capabilities
        )
        task = ", ".join(part.strip() for part in r["Type"].split(","))
        rate = r["Sampling Frequency (Hz)"]
        numeric_rates = []
        for token in rate.split(","):
            stripped = token.strip()
            try:
                numeric_rates.append((float(stripped), stripped))
            except ValueError:
                pass
        data_rate = min(numeric_rates)[1] if numeric_rates else ""
        rate_label = f"{rate} Hz" if numeric_rates else rate
        citations = f"{cited:,}" if cited is not None else "—"
        parts.append(f"""
<tbody data-count="{count}" data-rate="{data_rate}" data-year="{year}" data-cites="{cited if cited is not None else ""}"
 data-app="{r["Application"]}" data-signal="{r["Modality"]}" data-arch="{r["Categorization"]}" data-task="{r["Type"]}">
<tr>
<th scope="row">
  <details><summary aria-label="Details for {model}" aria-controls="info-{model}"></summary></details>
  <a href="../generated/braindecode.models.{model}.html">{model}</a>
  <small>{r["Modality"]} · {r["Application"]}</small>
</th>
<td class="overview arch">{", ".join(arch)}</td><td class="overview task">{task}</td>
<td class="overview year">{year or "—"}</td><td class="rate">{rate}</td>
<td class="overview size"><button type="button" aria-description="{count:,} parameters"
 style="--size:{100 * (math.log10(count) - 2) / 7:.2f}%">{_compact_params(count)}</button></td>
<td class="overview cites">{citations}</td><td class="overview weights">{weights}</td>
<td class="cap axis" data-label="Window">{r["Time axis"]}</td>
<td class="cap axis" data-label="Channels">{r["Channel axis"]}</td>{support}
</tr><tr id="info-{model}"><td colspan="14">
<strong>{task} · {rate_label} · {count:,} parameters</strong> {weights if name in hubs else ""}
<small>{" · ".join(arch)} · {year or "—"} · {citations} citations</small>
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
    source_path = Path(source_dir)
    csv_files = sorted(source_path.glob("*.csv"))

    table_path = target_path / "models_summary_table.html"
    analysis_path = (
        _DOCS_DIR / out_html if out_html == _DEFAULT_OUT_HTML else Path(out_html)
    )
    generated_csv = target_path / "summary.csv"

    sources = list(source_path.glob("*.py"))
    # Always keep generated/_models_api.inc in sync for Sphinx builds.
    try:
        from sphinxext.auto_model_api import write_generated_api_list
    except ImportError:
        import sys

        sys.path.insert(0, str(_DOCS_DIR / "sphinxext"))
        from auto_model_api import write_generated_api_list

    write_generated_api_list(target_path, models_dir=source_path)

    has_csv = bool(csv_files) or generated_csv.is_file()
    if not force and has_csv and table_path.is_file() and analysis_path.is_file():
        newest_input = max(
            *(f.stat().st_mtime for f in [*csv_files, *sources, _PAPERS, _HUBS]),
            Path(__file__).stat().st_mtime,
        )
        oldest_output = min(table_path.stat().st_mtime, analysis_path.stat().st_mtime)
        if oldest_output >= newest_input:
            return

    if not csv_files:
        from braindecode.models._summary import update_summary_csv

        update_summary_csv(csv_path=generated_csv)
        csv_files = [generated_csv]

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
