"""Build-time SVG architecture and I/O flow diagram for every Braindecode model page.

Reads the deterministic registry metadata in ``braindecode/models/summary.csv`` and,
when present on the page, extracts the stage flow from the class docstring's
``Architecture Overview`` code block. Injects a theme-aware inline SVG card into
HTML model pages (``generated/braindecode.models.<Model>``) without replacing
existing paper figures or leaking raw HTML into Markdown builds.
"""

from __future__ import annotations

import csv
import html
import re
from pathlib import Path
from typing import Any

from docutils import nodes
from sphinx.util import logging

logger = logging.getLogger(__name__)

_MODEL_PAGE_PREFIX = "generated/braindecode.models."
_STEP_ARROW_RE = re.compile(r"^\s*(?:->|-->|──>|──▶|=>|→)\s*(.+)$")
_INLINE_ARROW_RE = re.compile(r"\s*(?:-->|──>|──▶|->|=>|→)\s*")
_SHAPE_PAREN_RE = re.compile(
    r"\([^)]*(?:batch|\bB\b|\bN\b)[^)]*\)", flags=re.IGNORECASE
)
_TABULAR_STEP_RE = re.compile(
    r"^(?P<label>.+?)\s{2,}\([^)]*(?:batch|\bB\b|\bN\b)[^)]*\).*$",
    flags=re.IGNORECASE,
)

_CAPABILITY_SPECS: tuple[tuple[str, str], ...] = (
    ("Cropped decoding", "Cropped"),
    ("adapt_input", "adapt_input"),
    ("reset_head", "reset_head"),
    ("return_features", "return_features"),
)


def load_summary_csv(csv_path: Path) -> dict[str, dict[str, str]]:
    """Parse ``braindecode/models/summary.csv`` keyed by model class name."""
    if not csv_path.is_file():
        logger.warning("model_flow: summary CSV not found at %s", csv_path)
        return {}
    models: dict[str, dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, skipinitialspace=True)
        for row in reader:
            name = (row.get("Model") or "").strip()
            if name:
                models[name] = {
                    k: (v or "").strip() for k, v in row.items() if k is not None
                }
    return models


def _format_params(raw: str) -> str:
    cleaned = (raw or "").strip().replace(",", "")
    try:
        count = int(cleaned)
    except ValueError:
        return (raw or "").strip()
    if count >= 1_000_000:
        val = f"{count / 1_000_000:.1f}".rstrip("0").rstrip(".")
        return f"{val}M params"
    if count >= 1_000:
        val = f"{count / 1_000:.1f}".rstrip("0").rstrip(".")
        return f"{val}K params"
    return f"{count:,} params"


def _truncate(text: str, limit: int) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if len(clean) <= limit:
        return clean
    return clean[: max(1, limit - 1)].rstrip(" ,;:-") + "…"


def extract_overview_stages(text: str, *, max_stages: int = 4) -> list[str]:
    """Extract concise architecture stage names from a docstring steps block."""
    if not text:
        return []

    raw_stages: list[str] = []
    tabular_stages: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = _STEP_ARROW_RE.match(stripped)
        if match:
            candidate = match.group(1)
            cleaned = _clean_stage_label(candidate)
            if cleaned:
                raw_stages.append(cleaned)
            continue
        if _INLINE_ARROW_RE.search(stripped):
            parts = _INLINE_ARROW_RE.split(stripped)
            # Skip the leading input line (e.g. "x (batch, n_chans, n_times)")
            for part in parts[1:]:
                cleaned = _clean_stage_label(part)
                if cleaned:
                    raw_stages.append(cleaned)
            continue
        tab = _TABULAR_STEP_RE.match(stripped)
        if tab:
            cleaned = _clean_stage_label(tab.group("label"))
            if cleaned:
                tabular_stages.append(cleaned)

    if not raw_stages and len(tabular_stages) >= 2:
        # Drop leading input row and keep the processing stages.
        raw_stages = tabular_stages[1:]

    # Deduplicate adjacent repeats and strip pure input/output endpoints already shown.
    stages: list[str] = []
    for stage in raw_stages:
        lower = stage.lower()
        if lower in {"x", "input", "output", "logits", "class logits"}:
            continue
        if not stages or stages[-1].lower() != lower:
            stages.append(stage)

    if len(stages) <= max_stages:
        return stages
    # Keep the first stages and the terminal head/readout stage.
    return [*stages[: max_stages - 1], stages[-1]]


def _clean_stage_label(raw: str) -> str:
    text = _SHAPE_PAREN_RE.sub("", raw or "")
    # Drop trailing shape annotations like "[B, C, T]" or ": (B, D)".
    text = re.sub(r"\[[^\]]*\]", "", text)
    text = re.sub(r"\s*:\s*$", "", text)
    text = re.sub(r"\s+", " ", text).strip(" |·-+")
    if not text:
        return ""
    return _truncate(text, 24)


def _find_overview_steps_in_doctree(doctree: nodes.document) -> list[str]:
    """Find the first literal block following an ``Architecture Overview`` rubric."""
    rubrics = list(doctree.findall(nodes.rubric))
    for rubric in rubrics:
        if rubric.astext().strip().lower() != "architecture overview":
            continue
        parent = rubric.parent
        if parent is None:
            continue
        children = list(parent.children)
        try:
            idx = children.index(rubric)
        except ValueError:
            continue
        for sibling in children[idx + 1 :]:
            if isinstance(sibling, nodes.rubric):
                break
            if isinstance(sibling, nodes.literal_block):
                stages = extract_overview_stages(sibling.astext())
                if stages:
                    return stages
            for block in sibling.findall(nodes.literal_block):
                stages = extract_overview_stages(block.astext())
                if stages:
                    return stages
    return []


def build_model_flow_svg(
    row: dict[str, str],
    *,
    stages: list[str] | None = None,
) -> str:
    """Render a theme-aware inline SVG dataflow diagram for one ``summary.csv`` row."""
    model_name = (row.get("Model") or "Model").strip()
    modality = (row.get("Modality") or "EEG").strip()
    time_axis = (row.get("Time axis") or "fixed").strip()
    chan_axis = (row.get("Channel axis") or "fixed").strip()
    output_shape = (row.get("Output") or "(batch, outputs)").strip()
    categories = [
        c.strip() for c in (row.get("Categorization") or "").split(",") if c.strip()
    ]
    model_type = _truncate(
        ", ".join(
            p.strip() for p in (row.get("Type") or "Prediction").split(",") if p.strip()
        ),
        28,
    )
    application = _truncate(row.get("Application") or "General", 28)

    center_items = [s for s in (stages or []) if s][:4]
    if not center_items:
        center_items = [_truncate(c, 20) for c in categories[:3]] or ["Architecture"]

    # Geometry (fixed responsive viewBox width 780, generous OUTPUT box for 3D shapes)
    width = 780
    height = 172
    box_y = 28
    box_h = 118

    in_x, in_w = 14, 184
    mid_x, mid_w = 232, 286
    out_x, out_w = 552, 214

    esc = html.escape
    title_text = (
        f"{model_name} data flow: input (B, C, T) with {chan_axis} channels and "
        f"{time_axis} time to {output_shape}"
    )

    # Render up to 4 compact stage chips inside the center architecture box
    chip_lines: list[str] = []
    n_items = len(center_items)
    if n_items <= 2:
        chip_w = (mid_w - 28 - (n_items - 1) * 10) / n_items
        chip_h = 34
        chip_y = box_y + 52
        for i, label in enumerate(center_items):
            cx = mid_x + 14 + i * (chip_w + 10)
            chip_lines.append(
                f'<rect class="bd-flow-chip" x="{cx:.1f}" y="{chip_y}" '
                f'width="{chip_w:.1f}" height="{chip_h}" rx="6" />'
                f'<text class="bd-flow-chip-text" x="{cx + chip_w / 2:.1f}" '
                f'y="{chip_y + 21}" text-anchor="middle">{esc(_truncate(label, 18))}</text>'
            )
    else:
        # 2x2 grid for 3 or 4 stages
        cols = 2
        chip_w = (mid_w - 28 - 10) / cols
        chip_h = 26
        for i, label in enumerate(center_items):
            r, c = divmod(i, cols)
            cx = mid_x + 14 + c * (chip_w + 10)
            cy = box_y + 44 + r * (chip_h + 8)
            chip_lines.append(
                f'<rect class="bd-flow-chip" x="{cx:.1f}" y="{cy}" '
                f'width="{chip_w:.1f}" height="{chip_h}" rx="5" />'
                f'<text class="bd-flow-chip-text" x="{cx + chip_w / 2:.1f}" '
                f'y="{cy + 17}" text-anchor="middle">{esc(_truncate(label, 17))}</text>'
            )

    mid_subtitle = "Stages" if stages else "Architecture"
    out_label = _truncate(output_shape, 25)
    out_shape_cls = (
        "bd-flow-shape bd-flow-shape--compact"
        if len(out_label) > 18
        else "bd-flow-shape"
    )
    mod_label = _truncate(modality, 22)

    arrow_y = box_y + box_h // 2
    marker_id = f"bd-flow-arrow-{re.sub(r'[^A-Za-z0-9_-]', '', model_name)}"

    return (
        f'<svg class="bd-flow-svg" xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{esc(title_text, quote=True)}">'
        f"<title>{esc(title_text)}</title>"
        "<defs>"
        f'<marker id="{marker_id}" viewBox="0 0 10 10" refX="8" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M 1 1.5 L 8.5 5 L 1 8.5 z" class="bd-flow-arrowhead" />'
        "</marker>"
        "</defs>"
        # Input node
        f'<rect class="bd-flow-node bd-flow-node--io" x="{in_x}" y="{box_y}" '
        f'width="{in_w}" height="{box_h}" rx="10" />'
        f'<text class="bd-flow-kicker" x="{in_x + 14}" y="{box_y + 22}">INPUT</text>'
        f'<text class="bd-flow-shape" x="{in_x + 14}" y="{box_y + 46}">(batch, C, T)</text>'
        f'<text class="bd-flow-meta" x="{in_x + 14}" y="{box_y + 68}">{esc(mod_label)}</text>'
        f'<rect class="bd-flow-tag" x="{in_x + 14}" y="{box_y + 82}" width="74" height="22" rx="4" />'
        f'<text class="bd-flow-tag-text" x="{in_x + 51}" y="{box_y + 97}" text-anchor="middle">'
        f"C: {esc(chan_axis)}</text>"
        f'<rect class="bd-flow-tag" x="{in_x + 96}" y="{box_y + 82}" width="76" height="22" rx="4" />'
        f'<text class="bd-flow-tag-text" x="{in_x + 134}" y="{box_y + 97}" text-anchor="middle">'
        f"T: {esc(time_axis)}</text>"
        # Connector 1 -> 2
        f'<line class="bd-flow-edge" x1="{in_x + in_w + 4}" y1="{arrow_y}" '
        f'x2="{mid_x - 6}" y2="{arrow_y}" marker-end="url(#{marker_id})" />'
        # Architecture core node
        f'<rect class="bd-flow-node bd-flow-node--core" x="{mid_x}" y="{box_y}" '
        f'width="{mid_w}" height="{box_h}" rx="10" />'
        f'<text class="bd-flow-kicker" x="{mid_x + 14}" y="{box_y + 22}">'
        f"{esc(_truncate(model_name, 22))}</text>"
        f'<text class="bd-flow-meta" x="{mid_x + mid_w - 14}" y="{box_y + 22}" '
        f'text-anchor="end">{esc(mid_subtitle)}</text>'
        + "".join(chip_lines)
        # Connector 2 -> 3
        + f'<line class="bd-flow-edge" x1="{mid_x + mid_w + 4}" y1="{arrow_y}" '
        f'x2="{out_x - 6}" y2="{arrow_y}" marker-end="url(#{marker_id})" />'
        # Output node
        f'<rect class="bd-flow-node bd-flow-node--out" x="{out_x}" y="{box_y}" '
        f'width="{out_w}" height="{box_h}" rx="10" />'
        f'<text class="bd-flow-kicker" x="{out_x + 14}" y="{box_y + 22}">OUTPUT</text>'
        f'<text class="{out_shape_cls}" x="{out_x + 14}" y="{box_y + 46}">{esc(out_label)}</text>'
        f'<text class="bd-flow-meta" x="{out_x + 14}" y="{box_y + 72}">{esc(model_type)}</text>'
        f'<text class="bd-flow-meta" x="{out_x + 14}" y="{box_y + 94}">{esc(application)}</text>'
        "</svg>"
    )


def build_model_flow_html(
    row: dict[str, str],
    *,
    stages: list[str] | None = None,
) -> str:
    """Wrap the model flow SVG in a semantic ``<figure>`` with capability pills."""
    esc = html.escape
    params = _format_params(row.get("#Parameters") or "")
    sfreq = (row.get("Sampling Frequency (Hz)") or "").strip()
    header_meta = [p for p in (params, f"{sfreq} Hz" if sfreq else "") if p]

    pills: list[str] = []
    for col, label in _CAPABILITY_SPECS:
        active = (row.get(col) or "").strip().lower() == "yes"
        state = "is-on" if active else "is-off"
        mark = "✓" if active else "–"
        pills.append(
            f'<span class="bd-flow-pill {state}">'
            f'<span aria-hidden="true">{mark}</span> {esc(label)}</span>'
        )

    svg = build_model_flow_svg(row, stages=stages)
    meta_html = (
        f'<span class="bd-flow-header-meta">{esc(" · ".join(header_meta))}</span>'
        if header_meta
        else ""
    )
    return (
        '<figure class="bd-model-flow">'
        '<div class="bd-flow-header">'
        '<span class="bd-flow-header-title">Signal &amp; Tensor Flow</span>'
        f"{meta_html}"
        "</div>"
        f"{svg}"
        '<figcaption class="bd-flow-caps">'
        f"{''.join(pills)}"
        "</figcaption>"
        "</figure>"
    )


def load_model_flow_data(app: Any) -> None:
    """Sphinx ``builder-inited`` hook loading ``summary.csv``."""
    configured_csv = getattr(app.config, "model_flow_summary_csv", None)
    if configured_csv:
        csv_path = Path(configured_csv)
    else:
        srcdir_candidate = (
            Path(app.srcdir).resolve().parent / "braindecode" / "models" / "summary.csv"
        )
        if srcdir_candidate.is_file():
            csv_path = srcdir_candidate
        else:
            csv_path = (
                Path(__file__).resolve().parents[2]
                / "braindecode"
                / "models"
                / "summary.csv"
            )
    app.env.model_flow_models = load_summary_csv(csv_path)


def inject_model_flow_diagram(app: Any, doctree: nodes.document, docname: str) -> None:
    """Sphinx ``doctree-resolved`` hook injecting the flow card on model HTML pages."""
    if getattr(app.builder, "format", "") != "html" or app.builder.name == "epub":
        return
    if not docname.startswith(_MODEL_PAGE_PREFIX):
        return

    model_name = docname.removeprefix(_MODEL_PAGE_PREFIX)
    models: dict[str, dict[str, str]] = getattr(app.env, "model_flow_models", {})
    row = models.get(model_name)
    if row is None:
        return

    stages = _find_overview_steps_in_doctree(doctree)
    card_html = build_model_flow_html(row, stages=stages)
    raw_node = nodes.raw("", card_html, format="html")

    # Place right after the page title so the flow diagram sits at the top of
    # the model page without displacing paper figures inside the docstring.
    sections = list(doctree.findall(nodes.section))
    if sections:
        section = sections[0]
        insert_at = (
            1
            if section.children and isinstance(section.children[0], nodes.title)
            else 0
        )
        section.insert(insert_at, raw_node)
    else:
        doctree.insert(0, raw_node)


def setup(app: Any) -> dict[str, Any]:
    app.add_config_value("model_flow_summary_csv", None, "html")
    app.connect("builder-inited", load_model_flow_data)
    app.connect("doctree-resolved", inject_model_flow_diagram)
    return {
        "version": "1.0",
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
