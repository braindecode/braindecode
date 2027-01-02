"""Sphinx extension that auto-populates model API listings and summary metadata at build time."""

from __future__ import annotations

import os
import re
from pathlib import Path

from braindecode.models._catalog import discover_models

_EXTRA_API_EXPORTS: tuple[str, ...] = ("TFMTokenizerOutput",)
_MODEL_LIST_RE = re.compile(
    r"\.\. start-model-list\n.*?\.\. end-model-list",
    re.DOTALL,
)


def render_models_api_rst(models_dir: Path | None = None) -> str:
    """Render the ``.. autosummary::`` directive listing all discovered Braindecode models."""
    discovered = discover_models(models_dir)
    names = sorted([*discovered, *_EXTRA_API_EXPORTS], key=str.casefold)
    listing = "\n".join(f"     {name}" for name in names)
    return (
        ".. currentmodule:: braindecode.models\n\n"
        ".. autosummary::\n"
        "    :toctree: generated/\n\n"
        f"{listing}\n"
    )


def write_generated_api_list(out_dir: Path, models_dir: Path | None = None) -> Path:
    """Write ``_models_api.inc`` into ``out_dir`` if missing or changed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "_models_api.inc"
    content = render_models_api_rst(models_dir)
    if not target.is_file() or target.read_text(encoding="utf-8") != content:
        target.write_text(content, encoding="utf-8")
    return target


def ensure_generated_summary_csv(out_dir: Path, models_dir: Path | None = None) -> Path:
    """Generate ``summary.csv`` inside ``out_dir`` when missing or older than model sources."""
    from braindecode.models._summary import update_summary_csv

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "summary.csv"
    src_dir = (
        models_dir
        if models_dir is not None
        else Path(__file__).resolve().parents[2] / "braindecode" / "models"
    )
    if csv_path.is_file():
        import csv

        newest_src = max(
            (p.stat().st_mtime for p in src_dir.glob("*.py")),
            default=0.0,
        )
        if csv_path.stat().st_mtime >= newest_src:
            with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
                existing = {
                    (row.get("Model") or "").strip()
                    for row in csv.DictReader(handle, skipinitialspace=True)
                    if (row.get("Model") or "").strip()
                }
            if existing == set(discover_models(src_dir)):
                return csv_path
    update_summary_csv(csv_path=csv_path)
    return csv_path


def _on_source_read(app, docname: str, source: list[str]) -> None:
    """Inject the auto-discovered model autosummary list into ``api.rst`` in memory."""
    if docname != "api":
        return
    models_dir = Path(app.srcdir).resolve().parent / "braindecode" / "models"
    src_dir = models_dir if models_dir.is_dir() else None
    rendered = render_models_api_rst(src_dir)
    replacement = f".. start-model-list\n\n{rendered}\n.. end-model-list"
    source[0] = _MODEL_LIST_RE.sub(replacement, source[0], count=1)


def _on_builder_inited(app) -> None:
    """Populate ``generated/_models_api.inc`` and ``generated/summary.csv`` before autosummary."""
    out_dir = Path(app.srcdir) / "generated"
    models_dir = Path(app.srcdir).resolve().parent / "braindecode" / "models"
    src_dir = models_dir if models_dir.is_dir() else None
    api_inc = write_generated_api_list(out_dir, models_dir=src_dir)
    ensure_generated_summary_csv(out_dir, models_dir=src_dir)

    # Ensure sphinx.ext.autosummary generates per-class stub pages in docs/generated/.
    if getattr(app.config, "autosummary_generate", False):
        from sphinx.ext.autosummary.generate import generate_autosummary_docs

        generate_autosummary_docs(
            [str(api_inc)],
            output_dir=os.fspath(out_dir),
            suffix=app.config.source_suffix[0]
            if isinstance(app.config.source_suffix, (list, tuple))
            else next(iter(app.config.source_suffix), ".rst"),
            base_path=app.srcdir,
            imported_members=getattr(app.config, "autosummary_imported_members", False),
            app=app,
        )


def setup(app):
    # Priority 100 runs BEFORE autosummary, zoo_data_gen, and model_seo (default 500).
    app.connect("builder-inited", _on_builder_inited, priority=100)
    app.connect("source-read", _on_source_read)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
