"""Unit tests for automatic model discovery, catalog parsing, and API generation."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from braindecode.models._catalog import (
    discover_catalog_metadata,
    discover_models,
    parse_catalog_fields,
    parse_categorization,
    parse_example_kwargs,
)
from braindecode.models._summary import get_summary_table

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_auto_model_api():
    spec = importlib.util.spec_from_file_location(
        "auto_model_api", REPO_ROOT / "docs" / "sphinxext" / "auto_model_api.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_discover_models_handles_multiline_and_ast_fallback(tmp_path):
    (tmp_path / "multi.py").write_text(
        'class FirstModel:\n'
        '    """First.\n\n'
        '    :bdg-success:`Convolution`\n'
        '    :Application: General\n'
        '    :Modality: EEG\n'
        '    :Task: Prediction\n'
        '    :Inputs: n_chans, n_outputs, n_times\n'
        '    """\n\n'
        'class SecondModel(FirstModel, meta={"k": 1}):\n'
        '    """Second with colon in header.\n\n'
        '    :bdg-info:`Attention/Transformer`\n'
        '    :Application: Sleep Staging\n'
        '    :Modality: EEG\n'
        '    :Task: Prediction\n'
        '    :Example: ``SecondModel(n_chans=4, n_outputs=5, n_times=100, sfreq=100)``\n'
        '    """\n',
        encoding="utf-8",
    )
    (tmp_path / "_private.py").write_text(
        'class Hidden:\n    """:Application: General"""\n', encoding="utf-8"
    )

    discovered = discover_models(tmp_path)
    assert discovered == {"FirstModel": "multi", "SecondModel": "multi"}

    meta = discover_catalog_metadata(tmp_path)
    assert meta["FirstModel"]["required_params"] == ["n_chans", "n_outputs", "n_times"]
    assert meta["SecondModel"]["required_params"] == [
        "n_chans",
        "n_outputs",
        "n_times",
        "sfreq",
    ]
    assert meta["SecondModel"]["Categorization"] == "Attention/Transformer"


def test_catalog_parsers_reject_invalid_metadata(tmp_path):
    with pytest.raises(ValueError, match="Duplicate catalogue field"):
        parse_catalog_fields(":Application: General\n:Application: Sleep\n")

    with pytest.raises(ValueError, match="Expected Foo"):
        parse_example_kwargs("Foo", "Bar(n_chans=4)")

    with pytest.raises(ValueError, match="Unknown channel fixture"):
        parse_example_kwargs("Foo", "Foo(n_chans=4, chs_info=bad_chs_info)")

    with pytest.raises(ValueError, match="needs n_chans before chs_info"):
        parse_example_kwargs("Foo", "Foo(chs_info=eeg_chs_info)")

    with pytest.raises(ValueError, match="no categorization badges"):
        parse_categorization("Foo", "No badges here.")

    (tmp_path / "a.py").write_text(
        'class Dup:\n    """:Application: General"""\n', encoding="utf-8"
    )
    (tmp_path / "b.py").write_text(
        'class Dup:\n    """:Application: General"""\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Duplicate model Dup"):
        discover_models(tmp_path)

    bad_dir = tmp_path / "bad_mod"
    bad_dir.mkdir()
    (bad_dir / "bad-name.py").write_text(
        'class Good:\n    """:Application: General"""\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Invalid model module name"):
        discover_models(bad_dir)


def test_get_summary_table_explicit_missing_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        get_summary_table(tmp_path)


def test_auto_model_api_source_read_and_write(tmp_path):
    auto_api = _load_auto_model_api()
    out_dir = tmp_path / "generated"
    written = auto_api.write_generated_api_list(
        out_dir, models_dir=REPO_ROOT / "braindecode" / "models"
    )
    assert written.name == "_models_api.inc"
    text = written.read_text(encoding="utf-8")
    assert ".. currentmodule:: braindecode.models" in text
    assert "     EEGNet\n" in text
    assert "     TFMTokenizerOutput\n" in text

    # Idempotent rewrite check
    assert (
        auto_api.write_generated_api_list(
            out_dir, models_dir=REPO_ROOT / "braindecode" / "models"
        )
        == written
    )

    # source-read hook injects list into api.rst only
    app = SimpleNamespace(srcdir=str(REPO_ROOT / "docs"))
    src = ["Header\n.. start-model-list\n.. end-model-list\nFooter\n"]
    auto_api._on_source_read(app, "api", src)
    assert "     EEGNet\n" in src[0]

    other = [".. start-model-list\n.. end-model-list\n"]
    auto_api._on_source_read(app, "index", other)
    assert "EEGNet" not in other[0]
