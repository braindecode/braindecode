# Authors: Bhargav Kowshik <bhargav.kowshik@gmail.com>
#
# License: BSD-3

"""Test that every model has a valid Modality entry in its docstring metadata."""

import pytest

from braindecode.models._catalog import discover_catalog_metadata
from braindecode.models.util import models_dict

all_models_dict = dict(models_dict)

# Controlled vocabulary for the "Modality" field. Keep this in
# sync with the column definition in docs/models/models_table.rst. Add a new
# token here (and document it) before using it in a model docstring.
ALLOWED_MODALITIES = {"EEG", "MEG", "iEEG", "ECoG", "sEMG", "fNIRS", "fMRI", "Spikes"}


def load_model_modalities():
    """Load model modalities from docstring catalog metadata."""
    model_modalities = {}
    for name, info in discover_catalog_metadata().items():
        raw = info.get("Modality", "") or ""
        model_modalities[name] = [m.strip() for m in raw.split(",") if m.strip()]
    return model_modalities


MODEL_MODALITIES = load_model_modalities()


@pytest.mark.parametrize("model_name", sorted(all_models_dict.keys()))
def test_model_has_valid_modality(model_name):
    """Every model has at least one modality, all from the allowed vocabulary."""
    modalities = MODEL_MODALITIES.get(model_name, [])

    assert len(modalities) > 0, (
        f"{model_name} has no Modality defined in summary.csv. "
        f"Add one of {sorted(ALLOWED_MODALITIES)}."
    )

    for modality in modalities:
        assert modality in ALLOWED_MODALITIES, (
            f"{model_name} has unknown modality '{modality}'. "
            f"Allowed values are {sorted(ALLOWED_MODALITIES)}. "
            f"If this is a new modality, add it to ALLOWED_MODALITIES and "
            f"document it in docs/models/models_table.rst."
        )
