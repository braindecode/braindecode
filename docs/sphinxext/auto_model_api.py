"""Sphinx extension that auto-populates model API listings and summary metadata at build time."""

from __future__ import annotations

import csv
import os
import re
from pathlib import Path

from braindecode.models import _discover_models as discover_models

_EXTRA_API_EXPORTS: tuple[str, ...] = ("TFMTokenizerOutput",)
_MODEL_LIST_RE = re.compile(r"\.\. start-model-list\n.*?\.\. end-model-list", re.DOTALL)


def _models_dir_for(srcdir: str | Path) -> Path | None:
    candidate = Path(srcdir).resolve().parent / "braindecode" / "models"
    return candidate if candidate.is_dir() else None


def render_models_api_rst(models_dir: Path | None = None) -> str:
    """Render the ``.. autosummary::`` directive listing all discovered Braindecode models."""
    names = sorted(
        [*discover_models(models_dir), *_EXTRA_API_EXPORTS], key=str.casefold
    )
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
    """Generate ``summary.csv`` inside ``out_dir`` when missing or out of date."""
    from braindecode.models._summary import update_summary_csv

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "summary.csv"
    src_dir = (
        models_dir or Path(__file__).resolve().parents[2] / "braindecode" / "models"
    )
    if csv_path.is_file():
        newest = max((p.stat().st_mtime for p in src_dir.glob("*.py")), default=0.0)
        if csv_path.stat().st_mtime >= newest:
            with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
                existing = {
                    m
                    for row in csv.DictReader(handle, skipinitialspace=True)
                    if (m := (row.get("Model") or "").strip())
                }
            if existing == set(discover_models(src_dir)):
                return csv_path
    update_summary_csv(csv_path=csv_path)
    return csv_path


def _on_source_read(app, docname: str, source: list[str]) -> None:
    if docname != "api":
        return
    rendered = render_models_api_rst(_models_dir_for(app.srcdir))
    source[0] = _MODEL_LIST_RE.sub(
        f".. start-model-list\n\n{rendered}\n.. end-model-list", source[0], count=1
    )


def _on_builder_inited(app) -> None:
    out_dir = Path(app.srcdir) / "generated"
    src_dir = _models_dir_for(app.srcdir)
    api_inc = write_generated_api_list(out_dir, models_dir=src_dir)
    ensure_generated_summary_csv(out_dir, models_dir=src_dir)
    if getattr(app.config, "autosummary_generate", False):
        from sphinx.ext.autosummary.generate import generate_autosummary_docs

        suffix = (
            app.config.source_suffix[0]
            if isinstance(app.config.source_suffix, (list, tuple))
            else next(iter(app.config.source_suffix), ".rst")
        )
        generate_autosummary_docs(
            [str(api_inc)],
            output_dir=os.fspath(out_dir),
            suffix=suffix,
            base_path=app.srcdir,
            imported_members=getattr(app.config, "autosummary_imported_members", False),
            app=app,
        )


def setup(app):
    app.connect("builder-inited", _on_builder_inited, priority=100)
    app.connect("source-read", _on_source_read)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
