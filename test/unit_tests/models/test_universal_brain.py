import pytest
import torch
from huggingface_hub import hf_hub_download

from braindecode.models.universal_brain import (
    UniversalBrainBaseEEG,
    _EEGPatchProjection,
)


def test_patch_padding():
    projection = _EEGPatchProjection(100)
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
        absent, _ = model.encode(torch.zeros_like(x), positions)
        real, real_registers = model.encode(x[:1, :2], positions[:1, :2])
    assert absent.count_nonzero() == 0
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


@pytest.mark.network
@pytest.mark.huggingface
@pytest.mark.parametrize(
    "modality,channels,samples,gold_patch,gold_register",
    [
        (
            "meg",
            4,
            203,
            [-1.249468, 0.1605722, -0.3817618, -1.1082795],
            [-0.2590724, -0.0045160, -0.1798890, -2.0988941],
        ),
        (
            "ieeg",
            4,
            505,
            [-1.3404601, -0.7260676, -2.7225409, 0.8896997],
            [-0.0898208, 0.0159685, -0.2505397, -2.5487378],
        ),
        (
            "fnirs",
            6,
            21,
            [-0.2049545, 0.9452574, -0.7211426, -0.6864370],
            [0.2360680, 1.0851451, -1.2215223, -1.1131291],
        ),
        (
            "fmri",
            91282,
            3,
            [0.3859585, 0.3127220, 0.1337497, 0.0928637],
            [0.9048977, -0.3064581, 0.8429922, -0.2169322],
        ),
    ],
)
def test_released_modalities_match_neuraltrain(
    modality, channels, samples, gold_patch, gold_register
):
    from braindecode.models import UniversalBrainBase

    atlas = None
    if modality == "fmri":
        pytest.importorskip("neuraltrain.pretrain.device_patching")
    if modality == "ieeg":
        regions = torch.full((105, 3), torch.nan)
        regions[3] = torch.tensor([-0.02691412, -0.34105712, 0.08726436])
        atlas = {"region_centroids": regions}
    checkpoint = hf_hub_download(
        "facebook/universal-brain-base",
        "model.safetensors",
        revision="13bd400448a5805f33934b1a6b75c422bdb9c5ce",
    )
    model = UniversalBrainBase.from_base_checkpoint(
        checkpoint, modality, 2, atlas=atlas
    )
    x = torch.randn(1, channels, samples, generator=torch.Generator().manual_seed(16))
    positions = None
    if modality != "fmri":
        positions = torch.zeros(1, channels, 8 if modality == "meg" else 6)
        positions[..., :3] = torch.arange(channels).view(1, -1, 1) * 0.01
        if modality == "meg":
            positions[..., 5:7] = 1
        else:
            positions[..., 3:] = torch.tensor([3, -0.1, 2])
        if modality == "ieeg":
            positions[:, 0, :3] = -0.1
        if modality == "fnirs":
            positions[:, 1::2] = positions[:, ::2].clone()
        positions[:, -(2 if modality == "fnirs" else 1) :] = -0.1
    with torch.inference_mode():
        tokens, registers = model.encode(x, positions)
    # From NeuralTrain at d275466, including a partial final patch.
    torch.testing.assert_close(
        tokens[0, 0, ::192], torch.tensor(gold_patch), atol=2e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        registers[0, -1, ::192], torch.tensor(gold_register), atol=2e-5, rtol=1e-5
    )
