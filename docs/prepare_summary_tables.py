"""Generate ``models_summary_table.html`` and ``models_analysis.html`` from CSV.

Uses only the Python standard library (``csv``, ``json``, ``html``) with an
mtime fast-path so incremental Sphinx builds skip regeneration when inputs are
unchanged and do not require ``pandas`` or ``plotly`` at build time.
"""

from __future__ import annotations

import csv
import html
import json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

_DOCS_DIR = Path(__file__).resolve().parent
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


def _render_summary_table(rows: list[dict[str, str]]) -> str:
    """Render a browsable catalogue even when scripts are disabled."""
    columns = ("Model", "Application", "Modality", "Architecture", "Parameters")
    filters = ("Application", "Modality", "Architecture", "Task")
    controls = "".join(
        f'<label>{field}<select name="{field}"><option value="">All</option></select></label>'
        for field in filters
    )
    headings = "".join(f'<th scope="col">{col}</th>' for col in columns)
    parts = [
        f"""
<section id="model-catalog" aria-label="Model catalogue">
  <form hidden>
    <label class="mc-search">Search models<input type="search" name="model" placeholder="Name, task or keyword"></label>
    <label>Sort by<select name="sort">
      <option value="name">Name A–Z</option>
      <option value="small">Fewest parameters</option>
      <option value="large">Most parameters</option>
      <option value="rate">Sampling rate</option>
    </select></label>
    <button type="button" class="mc-toggle" aria-expanded="false" aria-controls="mc-filters">Filters</button>
    <div id="mc-filters">{controls}</div>
    <div class="mc-status"><output aria-live="polite"></output><button type="button">Clear filters</button></div>
  </form>
  <p hidden>No models match. Try a different term or clear the filters.</p>
  <table aria-label="Braindecode models">
    <thead><tr>{headings}<th scope="col"><span class="visually-hidden">Details</span></th></tr></thead>
"""
    ]
    details = {
        "Task": "Type",
        "Required inputs": "Hyperparameters",
        "Output shape": "Output",
        "Time axis": "Time axis",
        "Channel axis": "Channel axis",
        "Cropped decoding": "Cropped decoding",
        "Adapt input": "adapt_input",
        "Reset head": "reset_head",
        "Return features": "return_features",
    }
    for index, row in enumerate(sorted(rows, key=lambda r: r["Model"].casefold())):
        name = html.escape(row["Model"])
        count = int(row["#Parameters"].replace(",", ""))
        rate = html.escape(row["Sampling Frequency (Hz)"])
        cells = []
        for label, key in zip(
            columns[1:4], ("Application", "Modality", "Categorization")
        ):
            values = " ".join(
                f"<span>{html.escape(value.strip())}</span>"
                for value in row[key].split(",")
            )
            cells.append(f'<td data-label="{label}">{values}</td>')
        fields = "".join(
            f"<div><dt>{label}</dt><dd>{html.escape(row[key])}</dd></div>"
            for label, key in details.items()
        )
        parts.append(f"""
    <tbody data-count="{count}" data-rate="{rate}" data-task="{html.escape(row["Type"])}">
      <tr>
        <th scope="row"><a href="../generated/braindecode.models.{name}.html">{name}</a></th>
        {"".join(cells)}
        <td data-label="Parameters">{count:,}</td>
        <td><button type="button" hidden aria-label="Details for {name}" aria-expanded="true" aria-controls="mc-{index}"></button></td>
      </tr>
      <tr id="mc-{index}"><td colspan="6">
        <dl><div><dt>Sampling rate</dt><dd>{rate} Hz</dd></div>{fields}</dl>
        <code>{html.escape(row["get_#Parameters"])}</code>
      </td></tr>
    </tbody>""")
    parts.append("</table></section>")
    return "".join(parts)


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

    if not force and table_path.is_file() and analysis_path.is_file():
        newest_input = max(
            *(f.stat().st_mtime for f in csv_files),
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
        table_path.write_text(_render_summary_table(rows), encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("source_dir", type=str)
    parser.add_argument("target_dir", type=str)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    main(args.source_dir, args.target_dir, force=args.force)
    print(args.target_dir)
