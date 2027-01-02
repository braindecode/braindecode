import copy

import mne
import pytest
import torch

from braindecode.models import UniversalBrainModel

MODALITIES = ("eeg", "meg", "ieeg", "fnirs", "fmri")


def _case(modality, **kwargs):
    """A one-layer model, a window whose last channels are padding, and its inputs."""
    torch.manual_seed(0)
    model = UniversalBrainModel(
        modality=modality, size="xtiny", n_layers=1, **{"n_outputs": 2, **kwargs}
    ).eval()
    if modality == "fmri":
        # parcel i holds grayordinate i; the last volume is padding
        indices = torch.full((407, 839), 91282)
        indices[:, 0] = torch.arange(407)
        model.set_atlas({"indices": indices, "centroids": torch.rand(407, 3) * 0.1})
        times = torch.tensor([[[0.0, 1], [1, 1], [2, 1], [0, 0]]])
        x = torch.zeros(1, 59412, 4)
        x[:, :407] = torch.randn(1, 407, 4)
        return model, x, {"sample_times": times}
    x = torch.randn(1, 4, 60)
    rows = torch.rand(1, 4, {"eeg": 3, "meg": 8}.get(modality, 6)) * 0.1
    if modality in ("ieeg", "fnirs"):
        rows[..., 3:] = torch.tensor([3, -0.1, 2])
        rows[:, 1::2] = rows[:, ::2].clone()
    rows[:, 2:] = -0.1
    return model, x, {"channel_positions": rows}


def _corrupt_padding(modality, x):
    """The same window with NaN in the padding."""
    x = x.clone()
    x[(..., -1) if modality == "fmri" else (slice(None), slice(2, None))] = torch.nan
    return x


# Values sampled from the authors' CPU load_encoder output and final registers.
RELEASE_CASES = [
    (
        "xtiny",
        "eeg",
        "2ae52cbf5de17df0305ebe69c2f0e052e1dfaa0b",
        (-1.8376322, 0.0657076, -0.378857, 1.6455137),
        (0.2420988, 0.0489869, 1.5992261, -0.0095127),
    ),
    (
        "xtiny",
        "meg",
        "0045ca6d65cb75c09af05ebaa900d1b32e06dc13",
        (-0.0005132, 0.1801289, 1.6533039, 0.6703427),
        (0.2619967, -0.0836406, 1.5427428, -0.1085339),
    ),
    (
        "xtiny",
        "ieeg",
        "b932851b788c33612829a1522db4ad008a0818e5",
        (0.661274, 0.9191933, -0.2103974, -0.300831),
        (0.2787264, 0.2147569, 1.0545382, 0.0201975),
    ),
    (
        "xtiny",
        "fnirs",
        "b0ba45daa92a844c242af45cbcff051f73f94e09",
        (0.9492885, 1.965076, 2.2821872, -0.3424412),
        (0.2261048, 0.9365443, 2.2441738, 0.0946831),
    ),
    (
        "xtiny",
        "fmri",
        "d4b2bdcda0e1d3555ca0e706d72f22b4d8ee5e99",
        (-0.6505823, -0.1779672, 1.0487658, 0.4707991),
        (0.4011746, 0.1652796, 1.4757663, 0.0019859),
    ),
    (
        "tiny",
        "eeg",
        "e23c1e066efd5303606abd9cbfd8bdf6a4922c45",
        (-0.5176597, 2.0299037, 0.1179053, 1.8092498),
        (1.6196821, 0.447507, -0.1706567, 2.9817812),
    ),
    (
        "tiny",
        "meg",
        "8a328ce9a0a52d1a12fb3be94fa2c0fd6fd196ca",
        (-0.817471, -0.6145431, -0.4329721, -0.7880118),
        (1.738573, 0.6761689, -0.2704742, 1.9150217),
    ),
    (
        "tiny",
        "ieeg",
        "ce300ed189c1991b5739f67ca87de63a0eac59ad",
        (-1.2714067, 0.7078653, -1.0271282, 2.9391582),
        (1.5222784, 1.1455649, 0.5246373, 1.3344289),
    ),
    (
        "tiny",
        "fnirs",
        "a275dac3da0fb6e96aefd51f36b6a846030db3c9",
        (-1.4423046, 0.7568774, 0.8479962, 0.8592591),
        (1.7111793, 0.1205348, -0.5430213, 2.1764419),
    ),
    (
        "tiny",
        "fmri",
        "72d275f79da31beb48e15f4aec5f10c32634f5ef",
        (-1.5218333, 2.1868918, 1.0726371, -1.540123),
        (1.1905589, -0.0271339, 0.6983561, 2.0035253),
    ),
    (
        "small",
        "eeg",
        "35eca2f040eb6a82a01270a83fdc7aecfd628351",
        (-1.4633371, -0.450345, -1.436982, 1.6287966),
        (-0.5265613, -1.7945127, 2.1855001, -0.1886835),
    ),
    (
        "small",
        "meg",
        "4eb4c80ef0dde5ae09e4d4e16938fa3c3a20a9d5",
        (-1.3886968, 0.6657522, -0.5021734, 0.5587664),
        (-0.176788, -2.891398, 0.5458934, -1.1468974),
    ),
    (
        "small",
        "ieeg",
        "226df3db50618a39bc989aa2162a1a59493eda6c",
        (0.9618105, 0.5340695, -0.9131516, 0.8834544),
        (-0.6605149, 0.4790613, -0.8315891, -0.5456924),
    ),
    (
        "small",
        "fnirs",
        "e05d462c7d2ef88c1569b40d3888489bc0c964e9",
        (-0.6023077, 0.3887208, 2.2903104, -0.3600537),
        (0.592876, 0.120446, 0.9542708, -0.0350433),
    ),
    (
        "small",
        "fmri",
        "ec4726ea6db582fd5c04501c886d64d6490fce8e",
        (-0.0435026, -0.0417559, 4.1433225, 0.1749269),
        (0.6971203, 0.951776, 1.827487, -0.5737273),
    ),
    (
        "base",
        "eeg",
        "34db2f19398923fa3c092f2ba5a401969c8ee87f",
        (-1.552636, -0.201192, 0.3164804, 1.0154557),
        (-0.6735229, -0.7377917, 0.931258, -0.8939372),
    ),
    (
        "base",
        "meg",
        "05656e8831d6642c50bbefd504d6ee0bac27ae44",
        (-1.249468, 0.1605722, -0.3817618, -1.1082795),
        (-0.2590724, -0.004516, -0.179889, -2.0988941),
    ),
    (
        "base",
        "ieeg",
        "d5e382f7acd83706566b4b97999a78ae39eba306",
        (-1.3404601, -0.7260676, -2.7225409, 0.8896997),
        (-0.0898208, 0.0159685, -0.2505397, -2.5487378),
    ),
    (
        "base",
        "fnirs",
        "1444a6e4133016d936f8014ded09282c5414af39",
        (-0.2049545, 0.9452574, -0.7211426, -0.686437),
        (0.236068, 1.0851451, -1.2215223, -1.1131291),
    ),
    (
        "base",
        "fmri",
        "b3f54fb34b2084e98ed5009107ab5d7970ad80cf",
        (0.3859585, 0.312722, 0.1337497, 0.0928637),
        (0.9048977, -0.3064581, 0.8429922, -0.2169322),
    ),
]


def test_from_release(monkeypatch):
    """Every named release selects the revision checked against the authors."""
    from unittest.mock import Mock

    load = Mock()
    monkeypatch.setattr(UniversalBrainModel, "from_pretrained", load)
    for size, modality, revision, *_ in RELEASE_CASES:
        model = UniversalBrainModel.from_release(size, modality=modality, n_outputs=3)
        load.assert_called_once_with(
            f"braindecode/universal-brain-base-{modality}",
            revision=revision,
            n_outputs=3,
        )
        assert model is load.return_value
        load.reset_mock()
    with pytest.raises(ValueError, match="No Universal Brain release"):
        UniversalBrainModel.from_release("unknown", modality="meg")
    load.assert_not_called()


def _released_model(modality, revision, **kwargs):
    model = UniversalBrainModel.from_pretrained(
        f"braindecode/universal-brain-base-{modality}",
        revision=revision,
        strict=True,
        **kwargs,
    )
    model.reset_head(2)
    return model.eval()


@pytest.mark.parametrize("modality", MODALITIES)
def test_padding_never_reaches_the_output(modality):
    model, x, inputs = _case(modality)
    corrupted = _corrupt_padding(modality, x)
    key = "sample_times" if modality == "fmri" else "channel_positions"
    with torch.inference_mode():
        expected = model(x, **inputs)
        assert torch.equal(model(corrupted, **inputs), expected)
        # -0.1 in float32 is not -0.1 in float64, nor in float16
        double = {key: inputs[key].double()}
        assert torch.equal(model(corrupted, **double), expected)
        assert model(corrupted, **{key: inputs[key].half()}).isfinite().all()
        double_model = copy.deepcopy(model).double()
        torch.testing.assert_close(
            double_model(corrupted.double(), **inputs),
            expected.double(),
            atol=1e-5,
            rtol=1e-5,
        )
        # a last patch cut short equals one padded with zeros
        if modality != "fmri":
            longer = torch.nn.functional.pad(x, (0, -x.size(-1) % 250))
            n_patches = model.encode(x, **inputs)[0].size(1)
            if n_patches == model.encode(longer, **inputs)[0].size(1):
                torch.testing.assert_close(model(longer, **inputs), expected)


@pytest.mark.parametrize("modality", MODALITIES)
def test_ch_mask_equals_leaving_the_channels_out(modality):
    model, x, inputs = _case(modality)
    ch_mask = torch.ones(x.shape[:2], dtype=torch.bool)
    with torch.inference_mode():
        if modality == "fmri":
            ch_mask[:, 100:110] = False  # parcels 100 to 109, cortical
            tokens, _ = model.encode(x, ch_mask=ch_mask, **inputs)
            used = tokens.unflatten(1, (407, -1))[0, :, 0].ne(0).any(-1)
            assert (~used).nonzero().flatten().tolist() == list(range(100, 110))
            return
        rows = inputs["channel_positions"]
        rows[:, 2:] = rows[:, :2]  # valid metadata: only ch_mask drops them
        ch_mask[:, 2:] = False
        masked = model(_corrupt_padding(modality, x), ch_mask=ch_mask, **inputs)
        alone = model(x[:, :2], channel_positions=rows[:, :2])
        torch.testing.assert_close(masked, alone)
        # a silent recording stays silent whatever its padding holds
        silent = torch.zeros_like(x)
        silent[:, 2:] = 5
        tokens, _ = model.encode(silent, ch_mask=ch_mask, **inputs)
        assert tokens.count_nonzero() == 0


@pytest.mark.parametrize("modality", MODALITIES)
def test_half_precision_keeps_position_and_time_embeddings(modality):
    model, _, inputs = _case(modality)
    tables = {k: v for k, v in model.named_buffers() if v.is_floating_point()}
    for cast in (torch.nn.Module.half, torch.nn.Module.bfloat16):
        converted = cast(copy.deepcopy(model))
        for name, table in tables.items():
            assert torch.equal(converted.get_buffer(name), table)
    assert converted.final_layer.weight.dtype == torch.bfloat16


@pytest.mark.parametrize("modality", MODALITIES)
def test_export_script_and_summary(modality):
    model, x, inputs = _case(modality)
    if modality == "fmri":
        inputs["sample_times"] = inputs["sample_times"][:, :3]
        x = x[..., :3]
    with torch.no_grad():
        expected = model(x, **inputs)
        exported = torch.export.export(model, (x,), inputs).module()
        torch.testing.assert_close(exported(x, **inputs), expected)
        if torch.__version__ < "2.16":
            torch.testing.assert_close(torch.jit.script(model)(x, **inputs), expected)
    assert "final_layer" in str(model)
    assert model.get_output_shape() == (1, 2)


@pytest.mark.parametrize("modality", MODALITIES)
def test_reset_parameters_draws_every_weight(modality):
    model, _, _ = _case(modality)
    with torch.no_grad():
        for weight in model.parameters():
            weight.fill_(7)
    model.reset_parameters()
    assert [k for k, v in model.named_parameters() if (v == 7).all()] == []


def _montage(*names):
    info = mne.create_info(list(names), 200.0, "eeg")
    return info.set_montage("colin27_1020", on_missing="ignore")["chs"]


def test_eeg_patch_order_and_register_readout():
    """The head sees flattened registers, and each electrode owns four patches."""
    model, _, _ = _case("eeg", chs_info=_montage("C3", "Cz", "C4"))
    x = torch.randn(2, 3, 400)
    keep = torch.tensor([[True, True, True], [True, True, False]])
    with torch.inference_mode():
        tokens, registers = model.encode(x, ch_mask=keep)
        out = model(x, ch_mask=keep, return_features=True)
        logits = model(x, ch_mask=keep)

        assert tokens.shape == (2, 12, 128)
        assert registers.shape == (2, 4, 128)
        torch.testing.assert_close(out["tokens"], tokens.reshape(2, 3, 4, 128))
        torch.testing.assert_close(out["features"], registers.flatten(1))
        torch.testing.assert_close(logits, model.final_layer(out["features"]))
        assert out["cls_token"] is None
        assert tokens.ne(0).any(-1).equal(keep.repeat_interleave(4, dim=1))


def test_encode_follows_adapt_input_and_refuses_positions():
    chs_info = _montage("Fz", "Cz", "Pz", "Oz")
    model, x, _ = _case("eeg", chs_info=chs_info)
    with torch.inference_mode():
        tokens, registers = model.encode(x)
        model.adapt_input(chs_info=chs_info[::-1], channel_strategy="exact")
        mapped_tokens, mapped_registers = model.encode(x.flip(1))
        torch.testing.assert_close(mapped_tokens, tokens)
        torch.testing.assert_close(mapped_registers, registers)
        with pytest.raises(ValueError, match="channel layer"):
            model(x, channel_positions=torch.zeros(1, 4, 3))


def test_eeg_zero_coordinates_in_montage_and_forward():
    """A zero location in a partial montage drops a row, explicit zeros keep it."""
    chs_info = _montage("Fz", "Cz")
    chs_info[1]["loc"][:3] = 0
    model, x, _ = _case("eeg", chs_info=chs_info)
    x = x[:, :2]
    x[:, 1] = 0  # One silent electrode in an otherwise active window.
    with torch.inference_mode():
        montage, _ = model.encode(x)
        positions = torch.tensor([[[0.0, 0.04, 0.08], [0.0, 0.0, 0.0]]])
        explicit, _ = model.encode(x, channel_positions=positions)
    assert montage.ne(0).any(-1).tolist() == [[True, False]]
    assert explicit.ne(0).any(-1).tolist() == [[True, True]]


def test_eeg_montage_with_missing_positions():
    model, x, _ = _case("eeg", chs_info=_montage("Fz", "Cz", "aux", "Oz"))
    ch_mask = torch.tensor([[True, True, False, True]])
    with torch.inference_mode():  # as in the release, aux is left out
        assert torch.equal(model(x), model(x, ch_mask=ch_mask))
        unknown, _, _ = _case("eeg", chs_info=_montage("a", "b", "c", "d"))
        zeros = unknown(x, channel_positions=torch.zeros(1, 4, 3))
        assert torch.equal(unknown(x), zeros)
    # the strategy's target montage sets the positions, not n_chans
    model, _, _ = _case(
        "eeg",
        n_chans=6,
        chs_info=_montage("Fz", "Cz", "Oz"),
        channel_strategy="nearest",
    )
    assert model.encoder.positions.shape == (3, 3)


def test_fnirs_pair_with_one_bad_channel_is_left_out():
    model, x, inputs = _case("fnirs")
    rows = inputs["channel_positions"]
    rows[:, 2:] = rows[:, :2]
    ch_mask = torch.tensor([[True, True, True, False]])
    with torch.inference_mode():
        torch.testing.assert_close(
            model(x, ch_mask=ch_mask, channel_positions=rows),
            model(x[:, :2], channel_positions=rows[:, :2]),
        )


@pytest.mark.network
@pytest.mark.huggingface
def test_base_eeg_matches_neuraltrain():
    model = _released_model(
        "eeg", "34db2f19398923fa3c092f2ba5a401969c8ee87f", n_chans=3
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
        "UniversalBrainModel",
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
    "size,modality,revision,gold_patch,gold_register", RELEASE_CASES
)
def test_released_models_match_authors(
    size, modality, revision, gold_patch, gold_register
):
    model = _released_model(modality, revision)
    assert model.size == size
    channels, samples = {
        "eeg": (4, 250),
        "meg": (4, 203),
        "ieeg": (4, 505),
        "fnirs": (6, 21),
        "fmri": (91282, 3),
    }[modality]
    batch = 2 if modality == "eeg" else 1
    seed = 33 if modality == "eeg" else 16
    x = torch.randn(
        batch, channels, samples, generator=torch.Generator().manual_seed(seed)
    )
    inputs = {}
    if modality == "eeg":
        inputs["channel_positions"] = torch.tensor(
            [
                [-0.04, 0.04, 0.08],
                [0.04, 0.04, 0.08],
                [-0.04, -0.04, 0.08],
                [0.04, -0.04, 0.08],
            ]
        ).expand(batch, -1, -1)
    elif modality != "fmri":
        rows = torch.zeros(1, channels, 8 if modality == "meg" else 6)
        rows[..., :3] = torch.arange(channels).view(1, -1, 1) * 0.01
        if modality == "meg":
            rows[..., 5:7] = 1
        else:
            rows[..., 3:] = torch.tensor([3, -0.1, 2])
        if modality == "ieeg":
            rows[:, 0, :3] = -0.1
        if modality == "fnirs":
            rows[:, 1::2] = rows[:, ::2].clone()
        rows[:, -(2 if modality == "fnirs" else 1) :] = -0.1
        inputs["channel_positions"] = rows
        if modality in ("fnirs", "ieeg"):
            inputs["channel_positions"] = rows[..., :3]
            codes = rows[..., 3:].masked_fill(rows[..., 3:] == -0.1, -1).long()
            inputs["channel_regions"] = codes[..., :2]
            inputs["channel_types"] = codes[..., 2]
    with torch.inference_mode():
        tokens, registers = model.encode(x, **inputs)
        if modality in ("ieeg", "fnirs"):
            packed, packed_registers = model.encode(x, rows)
            torch.testing.assert_close(tokens, packed)
            torch.testing.assert_close(registers, packed_registers)
    width = {"xtiny": 128, "tiny": 192, "small": 384, "base": 768}[size]
    assert registers.shape == (batch, 4, width)
    # Every window has a partial final patch.
    torch.testing.assert_close(
        tokens[0, 0, :: width // 4], torch.tensor(gold_patch), atol=2e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        registers[0, -1, :: width // 4],
        torch.tensor(gold_register),
        atol=2e-5,
        rtol=1e-5,
    )


def test_meg_classifier_and_native_round_trip(tmp_path):
    import numpy as np

    from braindecode import EEGClassifier

    inputs = {"x": torch.randn(4, 2, 101), "channel_positions": torch.zeros(4, 2, 8)}
    inputs["channel_positions"][..., 5:7] = 1
    clf = EEGClassifier(
        "UniversalBrainModel",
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
    restored = UniversalBrainModel.from_pretrained(tmp_path, strict=True).eval()
    with torch.inference_mode():
        torch.testing.assert_close(restored(**inputs), model(**inputs), atol=0, rtol=0)
        features = restored(**inputs, return_features=True)["features"]
        restored.reset_head(3)
        torch.testing.assert_close(restored(**inputs), restored.final_layer(features))
        assert restored(**inputs).shape == (4, 3)
        assert restored.get_output_shape() == (1, 3)


def test_ieeg_from_scratch_with_separate_metadata():
    model = UniversalBrainModel(size="xtiny", modality="ieeg", n_layers=1, n_outputs=2)
    x = torch.randn(1, 3, 251)
    positions = torch.full((1, 3, 3), 0.03)
    # The authors allow codes for a leading subset of the contacts.
    regions = torch.tensor([[[3, -1]]])
    types = torch.tensor([[2, -1]])
    packed = torch.nn.functional.pad(positions, (0, 3), value=-0.1)
    packed[0, 0, 3] = 3
    packed[0, 0, 5] = 2
    with torch.inference_mode():
        torch.testing.assert_close(
            model(
                x,
                channel_positions=positions,
                channel_regions=regions,
                channel_types=types,
            ),
            model(x, channel_positions=packed),
        )
    with pytest.raises(ValueError, match="DKT centroids"):
        model(x, channel_positions=positions.zero_(), channel_regions=regions)
    with pytest.raises(ValueError, match="codes for 4 channels"):
        model(x, channel_positions=positions, channel_regions=torch.ones(1, 4, 2))


def test_fmri_cortical_and_time_padding_offline():
    model = UniversalBrainModel(modality="fmri", size="xtiny", n_layers=1, n_outputs=2)
    x = torch.zeros(1, 59412, 3)
    x[0, 0, :2] = torch.tensor([1.0, 2.0])
    # Only cortical parcels have a member within this cortical-only signal.
    indices = torch.full((407, 839), 91282, dtype=torch.long)
    indices[:360, 0] = 0
    indices[360:, 0] = 59412
    atlas = {"centroids": torch.zeros(407, 3), "indices": indices}
    with pytest.raises(ValueError, match="needs its parcels"):
        model(x)
    with pytest.raises(ValueError, match="indices"):
        model.set_atlas({**atlas, "indices": indices.float()})
    model.set_atlas(atlas)
    with torch.inference_mode():
        times = torch.tensor([[[3.0, 1.0], [4.0, 1.0], [0.0, 0.0]]])
        tokens, registers = model.encode(x, sample_times=times)
        whole = torch.nn.functional.pad(x, (0, 0, 0, 91282 - x.size(1)))
        padded, padded_regs = model.encode(whole, sample_times=times)
        torch.testing.assert_close(tokens, padded)
        torch.testing.assert_close(registers, padded_regs)
        patches = tokens.unflatten(1, (407, 2))
        assert patches[:, :360, 0].count_nonzero() > 0
        assert patches[:, 360:].count_nonzero() == 0
        assert patches[:, :, 1].count_nonzero() == 0
        assert model(x, ch_mask=torch.ones(1, 59412, dtype=torch.bool)).shape == (1, 2)
    with pytest.raises(ValueError, match="grayordinates"):
        model(x[:, :2])
    with pytest.raises(ValueError, match="sample_times"):
        model(x, sample_times=times[..., 0])
    with pytest.raises(ValueError, match="0 or 1"):
        model(x, sample_times=times + 1)
    with pytest.raises(ValueError, match="no channel_positions"):
        model(x, channel_positions=torch.zeros(1, 1, 3))


def test_ieeg_centroid_matches_explicit_contact_offline():
    model = UniversalBrainModel(modality="ieeg", size="xtiny", n_layers=1, n_outputs=2)
    centroids = torch.full((105, 3), float("nan"))
    centroids[3] = torch.tensor([0.03, -0.05, 0.02])
    with pytest.raises(ValueError, match="region_centroids"):
        model.set_atlas({"region_centroids": centroids[:2]})
    model.set_atlas({"region_centroids": centroids})
    x = torch.ones(1, 1, 250)
    rows = torch.tensor([[[0.0, 0.0, 0.0, 3.0, -0.1, 2.0]]])
    with torch.inference_mode():
        inferred = model(x, channel_positions=rows)
        rows[..., :3] = centroids[3]
        torch.testing.assert_close(model(x, channel_positions=rows), inferred)
    rows[..., 3] = 999
    with pytest.raises(ValueError, match="Invalid region"):
        model(x, channel_positions=rows)


def test_fnirs_pairs_and_padding_offline():
    model = UniversalBrainModel(modality="fnirs", size="xtiny", n_layers=1, n_outputs=2)
    x = torch.randn(1, 4, 11)
    rows = torch.zeros(1, 4, 3)
    with torch.inference_mode():
        single, regs = model.encode(x[:, :2], rows[:, :2])
        padded, padded_regs = model.encode(
            x, rows, ch_mask=torch.tensor([[True, True, False, False]])
        )
        torch.testing.assert_close(padded[:, :2], single)
        torch.testing.assert_close(padded_regs, regs)
        assert padded[:, 2:].count_nonzero() == 0
    with pytest.raises(ValueError, match="groups of 2"):
        model(x[:, :3], channel_positions=rows[:, :3])
    with pytest.raises(ValueError, match="HbO and HbR"):
        model(x, channel_positions=torch.arange(4.0).view(1, 4, 1).expand(1, 4, 3))
    with pytest.raises(ValueError, match="sample_times"):
        model(x, channel_positions=rows, sample_times=torch.ones(1))
    with pytest.raises(ValueError, match="channel_positions"):
        model(x)
    with pytest.raises(ValueError, match="metadata columns"):
        model(x, channel_positions=rows[..., :2])
    with pytest.raises(ValueError, match="finite"):
        model(x, channel_positions=rows.fill_(float("nan")))
    with pytest.raises(ValueError, match="at least 1"):
        model.encode(x[..., :0], channel_positions=torch.zeros_like(rows))
    with pytest.raises(ValueError, match="anatomical tables"):
        model.set_atlas({})


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"head_dim": 100}, "head_dim"),
        ({"conv_groups": 3}, "conv_groups"),
        ({"conv_kernel_sizes": (9, 7, 3)}, "same length"),
        ({"modality": "fmri", "n_chans": 60}, "n_chans=60"),
        ({"modality": "fnirs", "n_chans": 3}, "n_chans=3"),
        ({"modality": "meg", "channel_strategy": "nearest"}, "channel_strategy"),
    ],
)
def test_invalid_configuration(kwargs, message):
    with pytest.raises(ValueError, match=message):
        UniversalBrainModel(**kwargs)
