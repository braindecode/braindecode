import pytest
import torch
from huggingface_hub import hf_hub_download

from braindecode.models.universal_brain import (
    UniversalBrainBaseEEG,
    _EEGPatchProjection,
)


def test_patch_padding():
    projection = _EEGPatchProjection()
    x = torch.ones(1, 2, 101)
    torch.testing.assert_close(
        projection(x), projection(torch.nn.functional.pad(x, (0, 99)))
    )
    with pytest.raises(ValueError, match="one sample"):
        projection(x[..., :0])


@pytest.mark.network
@pytest.mark.huggingface
def test_base_eeg_matches_neuraltrain():
    model = UniversalBrainBaseEEG.from_base_checkpoint(
        hf_hub_download(
            "facebook/universal-brain-base",
            "model.safetensors",
            revision="13bd400448a5805f33934b1a6b75c422bdb9c5ce",
        ),
        n_chans=3,
        n_outputs=2,
    )
    x = torch.arange(606, dtype=torch.float32).reshape(2, 3, 101).remainder(17) / 17
    positions = torch.tensor(
        [
            [[0.02, -0.03, 0.05], [0, 0, 0], [-0.1, -0.1, -0.1]],
            [[0, 0, 0], [-0.04, 0.05, 0.03], [0.05, -0.02, 0.02]],
        ]
    )
    x[0, -1] = float("nan")  # padding must never contaminate valid tokens
    with torch.inference_mode():
        tokens, registers = model.encode(x, positions)
        real, real_registers = model.encode(x[:1, :2], positions[:1, :2])
    assert tokens.shape == (2, 6, 768)
    assert registers.shape == (2, 4, 768)
    assert tokens[0, 4:].count_nonzero() == 0
    torch.testing.assert_close(real, tokens[:1, :4], atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(real_registers, registers[:1], atol=2e-5, rtol=1e-5)
    # NeuralTrain Base encoder at neuroai revision d275466 with the same windows.
    torch.testing.assert_close(
        tokens[0, 2, ::192],
        torch.tensor([-0.8276017, -0.3304369, 0.0666786, 0.4819801]),
        atol=2e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        registers[1, -1, ::192],
        torch.tensor([0.1162897, -0.2067593, -0.1194144, -1.5193408]),
        atol=2e-5,
        rtol=1e-5,
    )


def test_classifier_trains_by_model_name():
    import numpy as np

    from braindecode import EEGClassifier

    x = np.random.default_rng(0).standard_normal((6, 3, 101)).astype("float32")
    y = np.array([0, 1, 0, 1, 0, 1])
    clf = EEGClassifier(
        "UniversalBrainBaseEEG",
        module__n_layers=1,
        max_epochs=1,
        batch_size=3,
        train_split=None,
        verbose=0,
    )
    clf.fit(x, y)
    probabilities = clf.predict_proba(x)
    assert probabilities.shape == (6, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
