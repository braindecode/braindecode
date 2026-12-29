"""Offline unit and Sphinx integration tests for ``docs/sphinxext/model_flow.py``."""

from __future__ import annotations

import importlib.util
import xml.etree.ElementTree as ET
from io import StringIO
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOCS_DIR.parent

_SPEC = importlib.util.spec_from_file_location(
    "model_flow", DOCS_DIR / "sphinxext" / "model_flow.py"
)
model_flow = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(model_flow)


def test_every_summary_csv_model_renders_valid_svg():
    csv_path = REPO_ROOT / "braindecode" / "models" / "summary.csv"
    models = model_flow.load_summary_csv(csv_path)
    assert len(models) >= 100

    for name, row in models.items():
        svg = model_flow.build_model_flow_svg(row)
        root = ET.fromstring(svg)
        assert root.tag.endswith("svg"), name
        assert name in svg or name[:20] in svg
        assert row["Time axis"] in svg
        assert row["Channel axis"] in svg

        card = model_flow.build_model_flow_html(row)
        assert '<figure class="bd-model-flow">' in card
        assert "bd-flow-pill" in card


def test_extract_overview_stages_supports_multiline_and_inline_arrows():
    multiline = (
        "x (batch, n_chans, n_times)\n"
        "  -> tokenizer (batch, n_places, n_patches, embed_dim)\n"
        "  -> + position, sensor, time and modality embeddings\n"
        "  -> n_layers pre-norm transformer layers\n"
        "  -> registers (batch, n_registers * embed_dim)\n"
        "  -> final_layer (batch, n_outputs)\n"
    )
    stages = model_flow.extract_overview_stages(multiline, max_stages=4)
    assert len(stages) == 4
    assert stages[0] == "tokenizer"
    assert stages[-1] == "final_layer"

    inline = "x (B, C, T) -> Temporal Conv -> Spatial Conv -> Linear Head"
    assert model_flow.extract_overview_stages(inline) == [
        "Temporal Conv",
        "Spatial Conv",
        "Linear Head",
    ]

    tabular = (
        "Input at 100 Hz               (B, C, E * 3000)\n"
        "Log power density             (B, E, C, 29, 129)\n"
        "Epoch LSTM                    (B * E, 29, 128)\n"
        "Sequence GRU                  (B, E, 128)\n"
        "Class logits                  (B, n_outputs, E)\n"
    )
    assert model_flow.extract_overview_stages(tabular) == [
        "Log power density",
        "Epoch LSTM",
        "Sequence GRU",
    ]


def test_sphinx_html_and_markdown_integration(tmp_path):
    from sphinx.application import Sphinx

    source = tmp_path / "source"
    html_out = tmp_path / "html"
    md_out = tmp_path / "markdown"
    doctrees = tmp_path / "doctrees"
    (source / "generated").mkdir(parents=True)

    ext_dir = str(DOCS_DIR / "sphinxext")
    csv_path = str(REPO_ROOT / "braindecode" / "models" / "summary.csv")
    (source / "conf.py").write_text(
        f"import sys\nsys.path.insert(0, {ext_dir!r})\n"
        'project = "Braindecode"\n'
        'extensions = ["sphinx_markdown_builder", "agent_markdown", "model_flow"]\n'
        f"model_flow_summary_csv = {csv_path!r}\n",
        encoding="utf-8",
    )

    (source / "index.rst").write_text(
        "Braindecode\n===========\n\n.. toctree::\n\n"
        "   generated/braindecode.models.EEGNet\n"
        "   generated/braindecode.models.UniversalBrainModel\n",
        encoding="utf-8",
    )

    # Model without an Architecture Overview code block (falls back to summary categories)
    (source / "generated" / "braindecode.models.EEGNet.rst").write_text(
        "braindecode.models.EEGNet\n"
        "=========================\n\n"
        "Compact convolutional network.\n",
        encoding="utf-8",
    )

    # Model with an Architecture Overview steps code block
    (source / "generated" / "braindecode.models.UniversalBrainModel.rst").write_text(
        "braindecode.models.UniversalBrainModel\n"
        "======================================\n\n"
        ".. rubric:: Architecture Overview\n\n"
        ".. code-block:: text\n\n"
        "    x (batch, n_chans, n_times)\n"
        "      -> tokenizer (batch, n_places, n_patches, embed_dim)\n"
        "      -> transformer layers\n"
        "      -> final_layer (batch, n_outputs)\n",
        encoding="utf-8",
    )

    for builder, out_dir in (("html", html_out), ("markdown", md_out)):
        warnings = StringIO()
        app = Sphinx(
            str(source),
            str(source),
            str(out_dir),
            str(doctrees),
            builder,
            status=StringIO(),
            warning=warnings,
            freshenv=(builder == "html"),
        )
        app.build()
        assert app.statuscode == 0, warnings.getvalue()
        assert "unknown node type" not in warnings.getvalue()

    index_html = (html_out / "index.html").read_text(encoding="utf-8")
    assert "bd-model-flow" not in index_html

    eegnet_html = (html_out / "generated" / "braindecode.models.EEGNet.html").read_text(
        encoding="utf-8"
    )
    assert '<figure class="bd-model-flow">' in eegnet_html
    assert "T: dense" in eegnet_html
    assert "Cropped" in eegnet_html
    assert "Convolution" in eegnet_html

    ubm_html = (
        html_out / "generated" / "braindecode.models.UniversalBrainModel.html"
    ).read_text(encoding="utf-8")
    assert '<figure class="bd-model-flow">' in ubm_html
    assert "tokenizer" in ubm_html
    assert "transformer layers" in ubm_html
    assert "final_layer" in ubm_html

    # Markdown output must not leak raw HTML SVG markup
    ubm_md = (
        md_out / "generated" / "braindecode.models.UniversalBrainModel.md"
    ).read_text(encoding="utf-8")
    assert "<svg" not in ubm_md
    assert "bd-model-flow" not in ubm_md


def test_conf_registers_model_flow_extension():
    conf_text = (DOCS_DIR / "conf.py").read_text(encoding="utf-8")
    assert '"model_flow"' in conf_text
