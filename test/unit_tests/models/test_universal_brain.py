import pytest
import torch

from braindecode.models.universal_brain import (
    UniversalBrainBase,
    _EEGPatchProjection,
)

REVISIONS = {
    "eeg": "46b7951d725c0ec5fdbd1011e0d34a1745942927",
    "meg": "878e5bc325a21b5ccb260f0073aad82d83362e97",
    "ieeg": "505c4538e68c7cf945630da8c3809eee2416b15f",
    "fnirs": "6df167c762ba03e56524555dd851dac2885fa169",
    "fmri": "a537cf50f27dab82a5a4ad4da0db50cf6498100f",
}


def _released_model(modality, **kwargs):
    model = UniversalBrainBase.from_pretrained(
        f"braindecode/universal-brain-base-{modality}",
        revision=REVISIONS[modality],
        strict=True,
        **kwargs,
    )
    model.reset_head(2)
    return model.eval()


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
    model = _released_model("eeg", n_chans=3)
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
        "UniversalBrainBase",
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
    model = _released_model(modality)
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


def test_meg_classifier_and_native_round_trip(tmp_path):
    import numpy as np

    from braindecode import EEGClassifier

    inputs = {"x": torch.randn(4, 2, 101), "channel_positions": torch.zeros(4, 2, 8)}
    inputs["channel_positions"][..., 5:7] = 1
    clf = EEGClassifier(
        "UniversalBrainBase",
        module__modality="meg",
        module__n_layers=1,
        module__n_chans=2,
        module__n_outputs=2,
        train_split=None,
        classes=[0, 1],
        max_epochs=1,
        batch_size=2,
        verbose=0,
    )
    clf.fit(inputs, np.array([0, 1, 0, 1]))
    model = clf.module_.eval()
    model.save_pretrained(tmp_path)
    restored = UniversalBrainBase.from_pretrained(tmp_path, strict=True).eval()
    with torch.inference_mode():
        torch.testing.assert_close(restored(**inputs), model(**inputs), atol=0, rtol=0)
        features = restored(**inputs, return_features=True)["features"]
        restored.reset_head(3)
        torch.testing.assert_close(restored(**inputs), restored.final_layer(features))
        assert restored(**inputs).shape == (4, 3)
        assert restored.get_output_shape() == (1, 3)
