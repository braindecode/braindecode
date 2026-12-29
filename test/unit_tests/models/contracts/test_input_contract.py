"""Contract tests for declared input axes, minimum length, and length-grid snapping."""

import copy
import inspect
import json
import warnings

import numpy as np
import pytest
import torch
from torch import nn

import braindecode.models.base as base_mod
from braindecode.datasets import pad_channels_collate
from braindecode.models import (
    AXON,
    BDTCN,
    CORTEG,
    DIVER1,
    LUNA,
    BrainBERT,
    CBraMod,
    CodeBrain,
    DeepSOZ,
    EEGConformer,
    EEGNet,
    FBCNet,
    FBMSNet,
    IFNet,
    SeizureTransformer,
    SensingDynamics,
    TinyMyo,
    USleep,
)
from braindecode.models.util import (
    _draw_chs_info,
    models_dict,
    models_mandatory_parameters,
)
from braindecode.modules import Ensure4d
from braindecode.modules.channels import STRATEGIES, ChannelLayer
from test.unit_tests.models._fixtures import (
    _TOKENIZERS,
    PARAMS,
    _build_case,
    _get_signal_params,
    _materialize,
    _shapes,
    _summary_row,
    _tensor_leaves,
    non_classification_models,
)

# channel_tokens is an upper-bound table (1 <= n_chans_in <= n_chans); see #1542.
_UPPER_BOUND_CHANNEL_MODELS = {"BIOT"}


def _matches_free_time(out, ref, *, longer: bool) -> bool:
    if _shapes(out) == _shapes(ref):
        return True
    out_leaves = list(_tensor_leaves(out))
    ref_leaves = list(_tensor_leaves(ref))
    if len(out_leaves) != len(ref_leaves):
        return False
    for lo, lr in zip(out_leaves, ref_leaves):
        if lo.ndim != lr.ndim or lo.ndim < 3 or lo.shape[0] != lr.shape[0]:
            return False
        diffs = [d for d in range(1, lo.ndim) if lo.shape[d] != lr.shape[d]]
        if len(diffs) > 1:
            return False
        if diffs:
            d = diffs[0]
            if longer and lo.shape[d] <= lr.shape[d]:
                return False
    return True


def _matches_free_channels(out, ref, n_chans: int) -> bool:
    if _shapes(out) == _shapes(ref):
        return True
    out_leaves = list(_tensor_leaves(out))
    ref_leaves = list(_tensor_leaves(ref))
    if len(out_leaves) != len(ref_leaves):
        return False
    for lo, lr in zip(out_leaves, ref_leaves):
        if lo.ndim != lr.ndim or lo.ndim < 3:
            return False
        if (
            lo.shape[0] != lr.shape[0]
            or lo.shape[1] != n_chans
            or lo.shape[2:] != lr.shape[2:]
        ):
            return False
    return True


def test_every_registered_model_declares_axes_in_own_class_body():
    for name, cls in models_dict.items():
        assert cls.__dict__.get("_time_axis") in {"fixed", "free", "dense"}, name
        assert cls.__dict__.get("_channel_axis") in {"fixed", "free"}, name


@PARAMS
def test_time_axis_matches_forward(model_name, required_params, signal_params):
    model, x = _build_case(model_name, required_params, signal_params)
    _materialize(model, x)
    C, T = x.shape[1:]
    calls = []
    model.register_forward_pre_hook(lambda m, a: calls.append(1))
    with torch.no_grad():
        ref = model(x)
        calls.clear()
        if model._time_axis == "fixed":
            with pytest.raises(
                ValueError, match=rf"built for n_times={T} and got {2 * T} samples"
            ):
                model(torch.randn(2, C, 2 * T))
            assert calls == []
        elif model._time_axis == "free":
            lengths = [2 * T, T + max(1, model._n_times_step)]
            if model._min_n_times is not None and T // 2 >= model._min_n_times:
                lengths.append(T // 2)
            for t in lengths:
                out = model(torch.randn(2, C, t))
                if model_name in non_classification_models:
                    assert _matches_free_time(out, ref, longer=(t == 2 * T))
                else:
                    assert _shapes(out) == _shapes(ref)
        else:
            longer = model(torch.randn(2, C, 2 * T))
            assert (
                next(_tensor_leaves(longer)).numel() > next(_tensor_leaves(ref)).numel()
            )


@PARAMS
def test_min_n_times_runs_and_one_less_refuses(
    model_name, required_params, signal_params
):
    model, x = _build_case(model_name, required_params, signal_params)
    if model._time_axis == "fixed":
        pytest.skip("fixed length")
    _materialize(model, x)
    m = model._min_n_times
    assert isinstance(m, int) and m >= 1
    with torch.no_grad():
        model(torch.randn(2, x.shape[1], m))
    if m > 1:
        calls = []
        model.register_forward_pre_hook(lambda mod, a: calls.append(1))
        with pytest.raises(ValueError, match=rf"needs at least {m} time samples"):
            model(torch.randn(2, x.shape[1], m - 1))
        assert calls == []


def test_lazy_model_keeps_channel_count_of_first_call():
    model = CBraMod(n_outputs=2, n_times=400).eval()  # no n_chans: lazy head
    with torch.no_grad():
        model(torch.randn(2, 3, 400))
        with pytest.raises(ValueError, match="built for n_chans=3 and got 4"):
            model(torch.randn(2, 4, 400))


def test_fixed_snap_reaches_signal_arg_not_named_x():
    # CodeBrain's signal argument is `inputs`, not `x`: the within-cap length
    # snap must still replace it instead of only warning about the snap.
    model = CodeBrain(n_chans=4, n_outputs=2, n_times=2000, sfreq=200).eval()
    with torch.no_grad(), pytest.warns(UserWarning, match="snapped"):
        out = model(torch.randn(2, 4, 1990))
    assert out.shape == (2, 2)


def test_get_output_shape_snaps_probe_to_patch_grid():
    model = DeepSOZ(n_chans=3, n_outputs=2, n_times=1000, patch_size=32, num_heads=4)
    assert model.get_output_shape()[0] == 1


def test_reset_head_keeps_materialized_geometry():
    model = CBraMod(n_outputs=2, n_times=400).eval()  # no n_chans: lazy head
    with torch.no_grad():
        model(torch.randn(2, 3, 400))
    model.reset_head(3)
    assert model.n_chans == 3
    with (
        torch.no_grad(),
        pytest.raises(ValueError, match="built for n_chans=3 and got 4"),
    ):
        model(torch.randn(2, 4, 400))


@pytest.mark.parametrize(
    "model_name",
    ["DeepSOZ", "EEGX", "Guetschel2026", "SAMBA", "STEEGFormer", "TinyMyo"],
)
def test_scripted_model_rejects_wrong_channel_count(model_name):
    # TorchScript never reaches EEGModuleMixin.__call__, so these models
    # repeat the channel check in forward under scripting; without it a
    # wrong channel count silently broadcasts or reads the wrong token.
    required, signal = next(
        (rp, sp) for name, rp, sp in models_mandatory_parameters if name == model_name
    )
    model, x = _build_case(model_name, required, signal)
    _materialize(model, x)
    scripted = torch.jit.script(model.eval())
    with torch.no_grad():
        scripted(x)
        with pytest.raises(Exception, match="channels"):
            scripted(torch.randn(2, 1, x.shape[2]))


def test_vemg2pose_accepts_one_sample_past_left_context():
    required, signal = next(
        (rp, sp) for name, rp, sp in models_mandatory_parameters if name == "VEMG2Pose"
    )
    model, x = _build_case("VEMG2Pose", required, signal)
    _materialize(model, x)
    assert model._min_n_times == model.left_context + 1
    with torch.no_grad():
        out = model(torch.randn(1, x.shape[1], model.left_context + 5))
    assert out.shape[0] == 1


def test_length_grid_snaps_within_cap_and_warns_once():
    model = EEGConformer(n_chans=3, n_outputs=2, n_times=1000).eval()
    with pytest.warns(UserWarning, match="snapped"):
        out = model(torch.randn(2, 3, 1001))
    assert out.shape == (2, 2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_pad = model(torch.randn(2, 3, 999))
    assert out_pad.shape == (2, 2)
    assert not [w for w in caught if "snapped" in str(w.message)]
    with pytest.raises(ValueError, match="built for n_times=1000"):
        model(torch.randn(2, 3, 1020))

    strict = EEGConformer(n_chans=3, n_outputs=2, n_times=1000).eval()
    strict.on_non_divisible = "error"
    with pytest.raises(ValueError, match="built for n_times=1000"):
        strict(torch.randn(2, 3, 1001))

    luna = LUNA(n_chans=3, n_outputs=2, n_times=1000).eval()
    with pytest.warns(UserWarning, match=r"LUNA snapped input length 1 to 40"):
        assert luna(torch.randn(2, 3, 1)).shape == (2, 2)


@PARAMS
def test_channel_axis_matches_forward(model_name, required_params, signal_params):
    model, x = _build_case(model_name, required_params, signal_params)
    _materialize(model, x)
    C, T = x.shape[1:]
    calls = []
    model.register_forward_pre_hook(lambda m, a: calls.append(1))
    with torch.no_grad():
        ref = model(x)
        calls.clear()
        candidates = [C + 1] + ([C - 1] if C > 1 else [])
        if model._channel_axis == "fixed":
            for c in candidates:
                if model_name in _UPPER_BOUND_CHANNEL_MODELS and c <= C:
                    assert _shapes(model(torch.randn(2, c, T))) == _shapes(ref)
                    continue
                calls.clear()
                with pytest.raises(
                    ValueError,
                    match=rf"built for n_chans={C} and got {c} channels",
                ):
                    model(torch.randn(2, c, T))
                assert calls == []
        else:
            for c in candidates:
                out = model(torch.randn(2, c, T))
                if model_name in _TOKENIZERS:
                    assert _matches_free_channels(out, ref, c)
                else:
                    assert _shapes(out) == _shapes(ref)


@PARAMS
def test_forward_takes_x_first(model_name, required_params, signal_params):
    first = list(inspect.signature(models_dict[model_name].forward).parameters)[1]
    assert first == "x", f"{model_name}.forward takes {first!r} instead of 'x'"


def test_jung_mae_accepts_ch_mask_from_pad_channels_collate():
    from braindecode.models import JungMAE

    model = JungMAE(
        n_chans=4,
        n_outputs=2,
        n_times=60,
        depth=1,
        num_heads=4,
        embed_dim=64,
        channel_order="interleaved",
    ).eval()
    w0 = torch.randn(4, 60).numpy()
    w1 = torch.randn(2, 60).numpy()
    X, _, _, mask = pad_channels_collate([(w0, 0, [0, 0, 60]), (w1, 1, [0, 0, 60])])
    # Overwrite padded slots with finite garbage to verify ch_mask masks them as NaN.
    X_dirty = X.clone()
    X_dirty[~mask] = 999.0
    X_nan = X.clone()
    X_nan[~mask] = float("nan")
    with torch.no_grad():
        out_masked = model(X_dirty, ch_mask=mask)
        out_nan = model(X_nan)
        feat_masked = model(X_dirty, return_features=True, ch_mask=mask)["features"]
        feat_alone = model(X[1:2, :2], return_features=True)["features"]
    torch.testing.assert_close(out_masked, out_nan, rtol=0, atol=0)
    # batch of two vs one: float32 round-off only
    torch.testing.assert_close(feat_masked[1:2, : feat_alone.shape[1]], feat_alone)


@PARAMS
def test_check_reads_keyword_input(model_name, required_params, signal_params):
    model, x = _build_case(model_name, required_params, signal_params)
    _materialize(model, x)
    C, T = x.shape[1:]
    name = list(inspect.signature(type(model).forward).parameters)[1]
    if model._channel_axis == "fixed":
        calls = []
        model.register_forward_pre_hook(lambda m, a: calls.append(1))
        with pytest.raises(ValueError, match="channels"):
            model(**{name: torch.randn(2, C + 1, T)})
        assert calls == []
    with torch.no_grad():
        assert _shapes(model(**{name: x})) == _shapes(model(x))


def test_padded_batch_passes_channel_check():
    tested = 0
    for model_name, required_params, signal_params in models_mandatory_parameters:
        cls = models_dict[model_name]
        if cls._channel_axis != "free":
            continue
        if "ch_mask" not in inspect.signature(cls.forward).parameters:
            continue
        model, x = _build_case(model_name, required_params, signal_params)
        _materialize(model, x)
        C, T = x.shape[1:]
        c_short = max(1, C - 2)
        windows = [
            (torch.randn(C, T).numpy(), 0, [0, 0, T]),
            (torch.randn(c_short, T).numpy(), 1, [0, 0, T]),
        ]
        X, _, _, mask = pad_channels_collate(windows)
        with torch.no_grad():
            out = model(X, ch_mask=mask)
        leaves = list(_tensor_leaves(out))
        assert leaves, model_name
        for leaf in leaves:
            assert torch.isfinite(leaf).all(), model_name
        tested += 1
    assert tested >= 5


@PARAMS
def test_eval_is_deterministic_and_batch_independent(
    model_name, required_params, signal_params
):
    model, x = _build_case(model_name, required_params, signal_params)
    _materialize(model, x)
    with torch.no_grad():
        a = model(x)
        b = model(x)
        one = model(x[:1])
    a_leaves = list(_tensor_leaves(a))
    b_leaves = list(_tensor_leaves(b))
    one_leaves = list(_tensor_leaves(one))
    assert len(a_leaves) == len(b_leaves) == len(one_leaves)
    for la, lb in zip(a_leaves, b_leaves):
        assert torch.equal(la, lb)
    for la, l1 in zip(a_leaves, one_leaves):
        if la.ndim >= 1 and la.shape[0] == x.shape[0] and l1.shape[0] == 1:
            tol = 1e-4 * max(1.0, l1.abs().max().item())
            torch.testing.assert_close(la[:1], l1, rtol=1e-4, atol=tol)


def test_no_hf_hub_backfill_and_diver1_on_non_divisible(monkeypatch):
    seeg_chs = [
        {
            "ch_name": f"A{i + 1}",
            "kind": "seeg",
            "loc": np.array([0.01 * (i + 1), 0.02, -0.01, *([0.0] * 9)]),
        }
        for i in range(3)
    ]
    orig_eeg_init = base_mod.EEGModuleMixin.__init__
    had_hub_config = []

    def _init_without_hub_config(self, *args, **kwargs):
        self.__dict__.pop("_hub_mixin_config", None)
        had_hub_config.append(getattr(self, "_hub_mixin_config", None))
        return orig_eeg_init(self, *args, **kwargs)

    monkeypatch.setattr(base_mod, "HAS_HF_HUB", False)
    monkeypatch.setattr(base_mod.EEGModuleMixin, "__init__", _init_without_hub_config)

    luna = LUNA(
        n_chans=3, n_outputs=2, n_times=1000, embed_dim=16, depth=1, num_heads=2
    ).eval()
    assert had_hub_config == [None]
    assert luna.on_non_divisible == "pad"
    assert luna._min_n_times == 1
    with torch.no_grad(), pytest.warns(UserWarning, match="LUNA snapped"):
        assert luna(torch.randn(2, 3, 1)).shape == (2, 2)

    tinymyo = TinyMyo(
        n_chans=3, n_outputs=2, n_times=100, embed_dim=24, depth=1, num_heads=2
    ).eval()
    assert tinymyo.on_non_divisible == "pad"
    assert tinymyo._min_n_times == 1
    with torch.no_grad(), pytest.warns(UserWarning, match="TinyMyo snapped"):
        assert tinymyo(torch.randn(2, 3, 1)).shape == (2, 2)

    brainbert = BrainBERT(
        n_chans=2,
        n_outputs=2,
        n_times=2048,
        hidden_dim=32,
        ffn_dim=64,
        n_layers=1,
        n_heads=2,
    ).eval()
    assert brainbert.on_non_divisible == "pad"
    assert brainbert._min_n_times == 1

    diver = DIVER1(
        chs_info=seeg_chs,
        n_outputs=2,
        n_times=1000,
        sfreq=500.0,
        d_model=64,
        n_layers=1,
    ).eval()
    assert diver.on_non_divisible == "pad"


def test_axon_crop_suppresses_warning_and_pad_snaps_patches():
    chs_info = [
        {"ch_name": name, "kind": "eeg", "loc": np.zeros(12)}
        for name in ("Fz", "Cz", "Pz")
    ]
    axon = AXON(
        chs_info=chs_info,
        n_outputs=2,
        n_times=None,
        embed_dim=32,
        depth=1,
        num_heads=2,
    ).eval()
    x = torch.randn(2, 3, 1000)
    with torch.no_grad(), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        crop_out = axon(x, return_features=True)
    assert not [w for w in caught if "snapped" in str(w.message)]
    assert crop_out["tokens"].shape == (2, 3, 5, 32)

    axon.on_non_divisible = "pad"
    with (
        torch.no_grad(),
        pytest.warns(UserWarning, match=r"AXON snapped input length 1000 to 1100"),
    ):
        pad_out = axon(x, return_features=True)
    assert pad_out["tokens"].shape == (2, 3, 6, 32)


def test_secondary_time_inputs_snap_positional_and_keyword():
    ecog_chs = [
        {
            "ch_name": f"G{i + 1}",
            "kind": "ecog",
            "loc": np.array([0.02 * (i + 1), 0.03, 0.05, *([0.0] * 9)]),
        }
        for i in range(2)
    ]
    corteg = CORTEG(
        chs_info=ecog_chs,
        n_outputs=2,
        n_times=64,
        embed_dim=32,
        depth=2,
        num_heads=2,
        n_merge_blocks=1,
        knn_k=2,
        on_non_divisible="pad",
    ).eval()
    seen_corteg = []
    corteg.register_forward_pre_hook(
        lambda _m, a, kw: seen_corteg.append((a, kw)), with_kwargs=True
    )
    x = torch.randn(2, 2, 30)
    x_hi = torch.randn(2, 2, 48)
    with torch.no_grad():
        out_pos = corteg(x, x_hi)
        out_kw = corteg(x=x, x_hi=x_hi)
    assert seen_corteg[0][0][0].shape == (2, 2, 32)
    assert seen_corteg[0][0][1].shape == (2, 2, 50)
    assert seen_corteg[1][1]["x"].shape == (2, 2, 32)
    assert seen_corteg[1][1]["x_hi"].shape == (2, 2, 50)
    torch.testing.assert_close(out_pos, out_kw)

    sd = SensingDynamics(
        n_chans=16,
        n_outputs=3,
        n_times=200,
        sfreq=2000.0,
        temporal_channels=8,
        mid_channels=8,
        spatial_channels=8,
        mlp_hidden=16,
    ).eval()
    sd._time_axis = "fixed"
    seen_sd = []
    sd.register_forward_pre_hook(
        lambda _m, a, kw: seen_sd.append((a, kw)), with_kwargs=True
    )
    x_emg = torch.randn(2, 16, 201)
    x_lp = torch.randn(2, 16, 201)
    with (
        torch.no_grad(),
        pytest.warns(
            UserWarning,
            match=r"SensingDynamics snapped input length 201 to n_times=200",
        ),
    ):
        sd_pos = sd(x_emg, x_lp)
    with torch.no_grad():
        sd_kw = sd(x=x_emg, x_lowpass=x_lp)
    assert seen_sd[0][0][0].shape == (2, 16, 200)
    assert seen_sd[0][0][1].shape == (2, 16, 200)
    assert seen_sd[1][1]["x"].shape == (2, 16, 200)
    assert seen_sd[1][1]["x_lowpass"].shape == (2, 16, 200)
    torch.testing.assert_close(sd_pos, sd_kw)


@pytest.mark.parametrize("cls,stride_factor", [(FBCNet, 4), (FBMSNet, 4), (IFNet, 8)])
def test_filterbank_models_pad_after_convs_and_script_dynamic_lengths(
    cls, stride_factor
):
    model_nondiv = cls(
        n_chans=3, n_outputs=2, n_times=1003, stride_factor=stride_factor, sfreq=250
    ).eval()
    x_1003 = torch.randn(2, 3, 1003)
    with torch.no_grad():
        assert torch.equal(model_nondiv(x_1003), model_nondiv.forward(x_1003))

    model_div = cls(
        n_chans=3, n_outputs=2, n_times=1000, stride_factor=stride_factor, sfreq=250
    ).eval()
    scripted = torch.jit.script(model_div)
    x_1001 = torch.randn(2, 3, 1001)
    with torch.no_grad(), pytest.warns(UserWarning, match="snapped"):
        eager_out = model_div(x_1001)
    with torch.no_grad():
        torch.testing.assert_close(scripted(x_1001), eager_out, atol=0, rtol=0)
    model_div.on_non_divisible = "crop"
    with torch.no_grad():
        # IFNet's 0.01-std init hides the trailing samples at unit scale
        crop_out = model_div(100.0 * x_1001)
        crop_scripted = torch.jit.script(model_div)(100.0 * x_1001)
    assert crop_out.shape == (2, 2)
    torch.testing.assert_close(crop_scripted, crop_out, atol=0, rtol=0)


_VALID_OUTPUT_TAGS = {
    "(batch, outputs)",
    "(batch, outputs, time)",
    "(batch, time, outputs)",
    "reconstruction",
    "(batch, tokens, dim)",
}


def test_summary_csv_matches_generator():
    from braindecode.models._summary import check_summary_csv

    diffs = check_summary_csv()
    assert diffs == [], "\n".join(diffs)


def test_summary_csv_declares_axes():
    for name, cls in models_dict.items():
        row = _summary_row(name)
        assert row["Time axis"] == cls._time_axis, name
        assert row["Channel axis"] == cls._channel_axis, name
        if name == "MSED":
            assert row["Output"] == "(batch, anchors, outputs), (batch, anchors, 2)"
        else:
            assert row["Output"] in _VALID_OUTPUT_TAGS, name
        for cap_col in (
            "Cropped decoding",
            "adapt_input",
            "reset_head",
            "return_features",
        ):
            assert row[cap_col] in {"yes", "no"}, (name, cap_col)


def test_summary_generator_subset_and_cli(tmp_path):
    import shutil

    from braindecode.models._summary import (
        SUMMARY_CSV_PATH,
        check_summary_csv,
        generate_summary_rows,
        main,
    )

    rows = generate_summary_rows(names=["EEGNet"])
    assert len(rows) == 1
    assert rows[0]["Model"] == "EEGNet"
    assert int(rows[0]["#Parameters"]) > 0
    assert rows[0]["Time axis"] == models_dict["EEGNet"]._time_axis

    temp_csv = tmp_path / "summary.csv"
    shutil.copyfile(SUMMARY_CSV_PATH, temp_csv)
    assert main(["--check", "--csv", str(temp_csv)]) == 0

    text = temp_csv.read_text(encoding="utf-8")
    corrupted = text.replace(f",{rows[0]['#Parameters']},", ",999999,", 1)
    temp_csv.write_text(corrupted, encoding="utf-8")

    diffs = check_summary_csv(temp_csv)
    assert any(d.startswith("-EEGNet,") and "999999" in d for d in diffs)
    assert main(["--check", "--csv", str(temp_csv)]) == 1
    assert (
        main(["--files", "braindecode/models/eegnet.py", "--csv", str(temp_csv)]) == 0
    )
    assert check_summary_csv(temp_csv) == []

    missing_editorial_csv = tmp_path / "missing_editorial.csv"
    missing_editorial_csv.write_text(
        "\n".join(
            line
            for line in temp_csv.read_text(encoding="utf-8").splitlines()
            if not line.startswith("EEGNet,")
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match="EEGNet is missing editorial column 'Application'"
    ):
        generate_summary_rows(names=["EEGNet"], csv_path=missing_editorial_csv)

    # TFMTokenizer's hand-written 200 Hz is blank; the constructor default fills it.
    blank_sfreq_csv = tmp_path / "blank_sfreq.csv"
    blank_sfreq_csv.write_text(
        text.replace(
            'TFMTokenizer,General,"Pretraining, Tokenization",200,',
            'TFMTokenizer,General,"Pretraining, Tokenization",,',
            1,
        ),
        encoding="utf-8",
    )
    (row,) = generate_summary_rows(names=["TFMTokenizer"], csv_path=blank_sfreq_csv)
    assert row["Sampling Frequency (Hz)"] == "200"


@PARAMS
def test_dense_conversion_contract(model_name, required_params, signal_params):
    model, x = _build_case(model_name, required_params, signal_params)
    _materialize(model, x)
    T = x.shape[-1]
    dense = copy.deepcopy(model)
    if _summary_row(model_name)["Cropped decoding"] == "no":
        with pytest.raises(ValueError, match="cannot give dense predictions"):
            dense.to_dense_prediction_model()
        return
    dense.to_dense_prediction_model()
    if model_name == "NeuroPose":
        return  # its dense forward on 3 * n_times takes about 24 GB and 3 minutes
    long = torch.randn(2, x.shape[1], 3 * T)
    with torch.no_grad():
        out = dense(long)
        assert out.numel() > dense(long[..., : 2 * T]).numel()
        window = model(long[..., :T])
        # master's converter does not handle EEGNet's average pooling (see its docstring)
        if window.ndim == 2 and model_name != "EEGNet":
            torch.testing.assert_close(out[..., 0], window, atol=1e-5, rtol=1e-4)


def test_dense_conversion_opt_in_and_refusal_reasons():
    assert {n for n, c in models_dict.items() if c._dense_conversion} == {
        "Deep4Net",
        "EEGNet",
        "EMG2QwertyNet",
        "NeuroPose",
        "ShallowFBCSPNet",
    }
    for mdl, reason in (
        (USleep(n_chans=2, sfreq=128, n_times=3840, n_outputs=5), "it already gives"),
        (SeizureTransformer(n_chans=2, n_outputs=1, n_times=1000), "it already gives"),
        (EEGConformer(n_chans=3, n_outputs=2, n_times=1000), "it pools, tokenizes"),
        (BDTCN(n_chans=3, n_outputs=2, n_times=1000), "it pools, tokenizes"),
    ):
        with pytest.raises(
            ValueError,
            match=rf"^{type(mdl).__name__} cannot give dense predictions: {reason}",
        ):
            mdl.to_dense_prediction_model()


def test_dense_eegnet_matches_master_and_scripts():
    torch.manual_seed(0)
    model = EEGNet(n_chans=4, n_outputs=2, n_times=1000).eval()
    model.to_dense_prediction_model()
    x = torch.randn(2, 4, 1500)
    with torch.no_grad():
        out = model(x)
        # master's converter gives 487 steps for this input
        assert out.shape == (2, 2, 487)
        torch.testing.assert_close(torch.jit.script(model)(x), out)


def test_barista_refuses_out_of_range_spatial_indices():
    # Only indices passed to forward are range-checked there; the defaults
    # are checked at construction.
    case = next(c for c in models_mandatory_parameters if c[0] == "BaRISTA")
    model, x = _build_case(*case)
    indices = model.spatial_emb.default_indices.clone()
    indices[0] = -1
    with pytest.raises(ValueError, match="spatial_indices must contain integers"):
        model.eval()(x, spatial_indices=indices)


# adapt_input(chs_info=...) refuses MEG, fNIRS and sEMG models, and CORTEG,
# whose second per-channel input (x_hi) the channel layer does not map.
# The registry models whose constructor takes channel_strategy (SleepFM and
# SleepFMStager take only "native").
STRATEGY_MODELS = [
    name
    for name, _, _ in models_mandatory_parameters
    if "channel_strategy" in inspect.signature(models_dict[name].__init__).parameters
    and name not in {"SleepFM", "SleepFMStager"}
]


def _eegnet():
    chs = _draw_chs_info(5, np.random.default_rng(5))
    return EEGNet(chs_info=chs, n_outputs=2, n_times=1000, sfreq=250).eval(), chs


@PARAMS
def test_adapt_input_maps_a_permuted_montage(
    model_name, required_params, signal_params
):
    sp = _get_signal_params(signal_params)
    chs = sp["chs_info"]
    kw = _get_signal_params(signal_params, required_params)
    kw.pop("n_chans", None)  # built with the fixture montage
    model = models_dict[model_name](**{**kw, "chs_info": chs}).eval()
    x = torch.randn(2, len(chs), sp["n_times"])
    _materialize(model, x)
    # the summary.csv column and adapt_input apply the same rule
    if _summary_row(model_name)["adapt_input"] == "no":
        with pytest.raises(ValueError, match="cannot map channels"):
            copy.deepcopy(model).adapt_input(chs_info=chs)
        return
    perm = list(reversed(range(len(chs))))
    adapted = copy.deepcopy(model).adapt_input(chs_info=[chs[i] for i in perm])
    with torch.no_grad():
        got, want = _tensor_leaves(adapted(x[:, perm])), _tensor_leaves(model(x))
        for g, w in zip(got, want, strict=True):
            torch.testing.assert_close(g, w)


def test_adapt_input_mixed_montage_batch():
    model, chs = _eegnet()
    adapted = copy.deepcopy(model).adapt_input(channel_strategy="spline")
    pos = np.array([c["loc"][:3] for c in chs], dtype=np.float32)
    windows = [  # two samples with C and C - 1 channels
        (np.random.randn(5, 1000), 0, [0, 0, 1000], pos),
        (np.random.randn(4, 1000), 1, [0, 0, 1000], pos[:-1]),
    ]
    X, _, _, pos, ch_mask = pad_channels_collate(windows)
    with torch.no_grad():
        out = adapted(X.float(), pos=pos, ch_mask=ch_mask)
    assert out.shape == (2, 2) and torch.isfinite(out).all()


@PARAMS
def test_adapt_input_resamples(model_name, required_params, signal_params):
    model, x = _build_case(model_name, required_params, signal_params)
    _materialize(model, x)
    sfreq = model._signal_param("sfreq")
    if sfreq is None:
        with pytest.raises(ValueError, match="sampling rate the model was built"):
            copy.deepcopy(model).adapt_input(sfreq=500)
        return
    if sfreq != round(sfreq):
        pytest.skip("non-integer fixture sfreq")
    C, T = x.shape[1:]
    with pytest.warns(UserWarning, match="resampled inside the model"):
        adapted = copy.deepcopy(model).adapt_input(sfreq=2 * sfreq)
    with torch.no_grad():
        assert _shapes(adapted(torch.randn(2, C, 2 * T))) == _shapes(model(x))
    if model._time_axis == "fixed":
        with pytest.raises(ValueError, match="after resampling from"):
            adapted(torch.randn(2, C, 2 * T + max(40, 2 * (T // 100 + 2))))


def test_adapt_input_resamples_sequential_model():
    # EEGNet's forward is nn.Sequential.forward: the input_resample module
    # that adapt_input adds must not run again on the model output.
    model = EEGNet(n_chans=3, n_outputs=2, n_times=1000, sfreq=250).eval()
    with torch.no_grad(), pytest.warns(UserWarning, match="resampled inside"):
        adapted = copy.deepcopy(model).adapt_input(sfreq=500)
        assert _shapes(adapted(torch.randn(2, 3, 2000))) == [(2, 2)]


def test_adapt_input_keeps_state_dict_keys():
    from braindecode.models._adapt import _ADAPT_STRATEGIES

    model, chs = _eegnet()
    keys = set(model.state_dict())
    for strategy in _ADAPT_STRATEGIES:
        adapted = copy.deepcopy(model).adapt_input(
            chs_info=chs, channel_strategy=strategy
        )
        assert set(adapted.state_dict()) == keys
    for strategy in set(STRATEGIES) - set(_ADAPT_STRATEGIES):
        with pytest.raises(ValueError, match="adds learned or fitted state"):
            copy.deepcopy(model).adapt_input(chs_info=chs, channel_strategy=strategy)
    with pytest.raises(ValueError, match="adds learned or fitted state"):
        copy.deepcopy(model).adapt_input(
            chs_info=chs,
            channel_strategy="source",
            channel_strategy_kwargs={"trainable": True},
        )


def test_adapt_input_twice_and_reload(tmp_path):  # D4
    model, chs = _eegnet()
    chs_b = chs[1:] + chs[:1]
    adapted = copy.deepcopy(model).adapt_input(chs_info=chs[::-1])
    with pytest.warns(UserWarning, match="resampled inside the model"):
        adapted.adapt_input(chs_info=chs_b, sfreq=500)
    assert adapted.channel_layer.chs_info == chs_b  # the second call replaced the first
    copy.deepcopy(model).load_state_dict(adapted.state_dict(), strict=True)
    assert "input_adaptation" not in model.get_config()
    config = json.loads(json.dumps(adapted.get_config()))
    with pytest.warns(UserWarning, match="resampled inside the model"):
        rebuilt = EEGNet.from_config(config).eval()
    rebuilt.load_state_dict(adapted.state_dict(), strict=True)
    adapted.save_pretrained(tmp_path)
    with pytest.warns(UserWarning, match="resampled inside the model"):
        loaded = EEGNet.from_pretrained(tmp_path).eval()
    x2 = torch.randn(2, 5, 2000)
    with torch.no_grad():
        torch.testing.assert_close(rebuilt(x2), adapted(x2))
        torch.testing.assert_close(loaded(x2), adapted(x2))


def test_adapt_input_bfloat16():
    model, chs = _eegnet()
    with pytest.warns(UserWarning, match="resampled inside the model"):
        adapted = copy.deepcopy(model).adapt_input(
            chs_info=chs[1:] + chs[:1], sfreq=500
        )
    out = adapted.to(torch.bfloat16)(torch.randn(2, 5, 2000, dtype=torch.bfloat16))
    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()


def test_adapt_input_needs_the_build_montage():
    chs = _draw_chs_info(3, np.random.default_rng(3))
    with pytest.raises(ValueError, match="needs the montage the model was built with"):
        EEGNet(n_chans=3, n_outputs=2, n_times=1000).adapt_input(chs_info=chs)


def _adapted_eegnet():
    model, chs = _eegnet()
    with pytest.warns(UserWarning, match="resampled inside the model"):
        adapted = copy.deepcopy(model).adapt_input(chs_info=chs[::-1], sfreq=500)
    return model, adapted, torch.randn(2, 5, 2000)


def test_adapt_input_layers_stay_out_of_the_sequential_children():
    model, adapted, x = _adapted_eegnet()
    assert list(dict(adapted.named_children())) == list(dict(model.named_children()))
    with torch.no_grad():
        want = adapted(x)
        torch.testing.assert_close(adapted(input=x), want)  # keyword call
        torch.testing.assert_close(adapted.forward(x), want)  # direct forward call


def test_adapt_input_layers_are_not_the_classifier_of_a_maxnorm_callback():
    from types import SimpleNamespace

    from braindecode.training.callbacks import MaxNormConstraintCallback

    model, adapted, _ = _adapted_eegnet()
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(10)  # row norms above both max norms
    adapted.load_state_dict(model.state_dict())
    with pytest.warns(FutureWarning):
        callback = MaxNormConstraintCallback()
    for net in (model, adapted):
        callback.on_batch_end(SimpleNamespace(module_=net), training=True)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(adapted.state_dict()[key], value)


def test_adapt_input_resamples_the_time_axis_of_4d_inputs():
    _, adapted, x = _adapted_eegnet()
    with torch.no_grad():
        torch.testing.assert_close(adapted(x[..., None]), adapted(x))


def test_adapt_input_builds_on_the_model_device_and_dtype():
    model, chs = _eegnet()
    with pytest.warns(UserWarning, match="resampled inside the model"):
        adapted = (
            copy.deepcopy(model)
            .to(torch.bfloat16)
            .adapt_input(chs_info=chs[::-1], sfreq=500)
        )
    out = adapted(torch.randn(2, 5, 2000, dtype=torch.bfloat16))
    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()
    with pytest.warns(UserWarning, match="resampled inside the model"):
        meta = copy.deepcopy(model).to("meta").adapt_input(chs_info=chs, sfreq=500)
    assert meta.input_resample.kernel.is_meta and meta.channel_layer.weight.is_meta


def test_adapted_model_refuses_torchscript():
    _, adapted, _ = _adapted_eegnet()
    with pytest.raises(NotImplementedError, match="TorchScript does not compile"):
        torch.jit.script(adapted)


def test_adapt_input_keeps_the_stored_channel_strategy():
    model, chs = _eegnet()
    adapted = copy.deepcopy(model).adapt_input(
        chs_info=chs, channel_strategy="spline", channel_strategy_kwargs={"reg": 0.1}
    )
    adapted.adapt_input(chs_info=chs[::-1])
    assert adapted.channel_layer.strategy == "spline"
    options = adapted.get_config()["input_adaptation"]["channel_strategy_kwargs"]
    assert options == {"reg": 0.1}
    options["reg"] = 1.0  # a copy, not the model's own config
    assert adapted._adapt_config["channel_strategy_kwargs"] == {"reg": 0.1}


def test_adapt_input_saves_numpy_strategy_options():
    model, chs = _eegnet()
    adapted = copy.deepcopy(model).adapt_input(
        chs_info=chs,
        channel_strategy="spline",
        channel_strategy_kwargs={"reg": np.float32(0.5)},
    )
    options = json.loads(json.dumps(adapted.get_config()))["input_adaptation"]
    assert options["channel_strategy_kwargs"] == {"reg": 0.5}


@pytest.mark.parametrize("chs_info", [[], ["Fz", "Cz"]])
def test_adapt_input_refuses_a_montage_without_channel_dicts(chs_info):
    model, _ = _eegnet()
    with pytest.raises(ValueError, match="non-empty list of channel dicts"):
        model.adapt_input(chs_info=chs_info)


def test_adapt_input_leaves_the_model_unchanged_when_it_raises():
    model, chs = _eegnet()
    with pytest.raises(ValueError, match="integer rates only"):
        model.adapt_input(chs_info=chs[::-1], sfreq=333.5)
    assert "channel_layer" not in model.__dict__ and model._adapt_config is None
    model.adapt_input(chs_info=chs[::-1])  # not refused as a channel_strategy build


@pytest.mark.parametrize("sfreq", [0, -500, float("nan"), float("inf")])
def test_adapt_input_refuses_a_non_positive_sfreq(sfreq):
    model, _ = _eegnet()
    with pytest.raises(ValueError, match="needs a finite sfreq > 0"):
        model.adapt_input(sfreq=sfreq)


def test_adapt_input_records_the_lazy_length_at_model_sfreq():
    model = CBraMod(n_chans=4, n_outputs=2, sfreq=200, on_non_divisible="crop")
    with pytest.warns(UserWarning, match="resampled inside the model"):
        model.adapt_input(sfreq=400)
    with torch.no_grad():
        model(torch.randn(2, 4, 1700))  # 850 samples at 200 Hz, cropped to 800
        assert model.n_times == 800
        model(torch.randn(2, 4, 1600))


def test_lazy_length_is_recorded_on_the_length_grid():
    model = CBraMod(n_chans=4, n_outputs=2, sfreq=200, on_non_divisible="crop")
    with torch.no_grad():
        model(torch.randn(2, 4, 850))  # weights are built from 800
        assert model.n_times == 800
        model(torch.randn(2, 4, 800))


class _Lazy4d(base_mod.EEGModuleMixin, nn.Module):
    """Lazy head, fixed axes, (batch, n_chans, n_times, 1) input."""

    _time_axis = "fixed"
    _channel_axis = "fixed"

    def __init__(self):
        super().__init__(n_outputs=2)
        self.ensure4d = Ensure4d()
        self.final_layer = nn.LazyLinear(2)

    def forward(self, x):
        return self.final_layer(self.ensure4d(x).flatten(1))


class _Lazy4dChannelsOnAxis2(_Lazy4d):
    """The (batch, 1, n_chans, n_times) layout of SleepStagerChambon2018."""

    def _input_chans_and_times(self, x):
        return x.shape[2], x.shape[3], True


@pytest.mark.parametrize(
    "model_cls, shape",
    [(_Lazy4d, (2, 3, 50, 1)), (_Lazy4dChannelsOnAxis2, (2, 1, 3, 50))],
)
def test_lazy_build_records_the_axes_the_shape_check_reads(model_cls, shape):
    model = model_cls().eval()
    with torch.no_grad():
        model(torch.randn(*shape))
        assert (model.n_chans, model.n_times) == (3, 50)
        model(torch.randn(*shape))


def test_adapt_input_refuses_intracranial_models():
    from braindecode.models._summary import _capabilities

    assert _capabilities("BrainBERT", BrainBERT, "iEEG")["adapt_input"] == "no"
    assert _capabilities("EEGNet", EEGNet, "iEEG,EEG")["adapt_input"] == "yes"
    chs = _draw_chs_info(4, np.random.default_rng(4))
    model = BrainBERT(chs_info=chs, n_outputs=2, n_times=1000, sfreq=250)
    with pytest.raises(ValueError, match="cannot map channels"):
        model.adapt_input(chs_info=chs[::-1])


def test_adapt_input_refuses_strategy_options_that_are_not_json():
    model, chs = _eegnet()
    with pytest.raises(ValueError, match=r"not JSON: \['reg'\]"):
        model.adapt_input(
            chs_info=chs,
            channel_strategy="spline",
            channel_strategy_kwargs={"reg": torch.tensor(0.1)},
        )


def test_adapt_input_reads_summary_csv_once(monkeypatch):
    from braindecode.models import util as model_util

    model, chs = _eegnet()
    model_util._summary_table  # noqa: B018  # read once, before the patch

    def reread(*args, **kwargs):
        raise AssertionError("summary.csv read again")

    monkeypatch.setattr(model_util, "get_summary_table", reread)
    monkeypatch.setattr(base_mod, "get_summary_table", reread, raising=False)
    model.adapt_input(chs_info=chs[::-1])


@pytest.mark.parametrize("model_name", STRATEGY_MODELS)
def test_identity_mapping_matches_native(model_name):
    cls = models_dict[model_name]
    _, required, signal = next(
        case for case in models_mandatory_parameters if case[0] == model_name
    )
    sp = _get_signal_params(signal)
    kw = _get_signal_params(signal, required)
    target = cls._channel_target or sp["chs_info"]
    # The positions the channel layer gives the backbone.
    from braindecode.models._adapt import _channel_dicts

    kw["chs_info"] = ChannelLayer(_channel_dicts(target), "nearest").target
    kw.pop("n_chans", None)
    x = torch.randn(2, len(target), sp["n_times"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        native = cls(**kw).eval()
        mapped = cls(**kw, channel_strategy="nearest").eval()
        _materialize(native, x)
        _materialize(mapped, x)
    mapped.load_state_dict(native.state_dict(), strict=True)
    with torch.no_grad():
        got, want = _tensor_leaves(mapped(x)), _tensor_leaves(native(x))
        for g, w in zip(got, want, strict=True):
            torch.testing.assert_close(g, w)
    with pytest.raises(ValueError, match="maps any montage already"):
        mapped.adapt_input(chs_info=kw["chs_info"])


# Free-length models whose export still fixes the time axis: model name to the
# first line of the export error. Shrink only.
_EXPORT_STATIC_TIME: dict[str, str] = {
    "ATCNet": "Constraints violated (time)",
    "AXON": "Constraints violated (time)",
    "BBL": "Constraints violated (time)",
    "BENDR": "Constraints violated (time)",
    "BIOT": "Constraints violated (time)",
    "BrainBERT": "Constraints violated (time)",
    "BrainOmni": "Cannot create Dim with inconsistent min and max",
    "BrainTokenizer": "Constraints violated (time)",
    "CareSleepNet": "Constraints violated (time)",
    "ContraWR": "Constraints violated (time)",
    "CORTEG": "Constraints violated (time)",
    "DANCE": "Constraints violated (time)",
    "DeepSOZ": "Constraints violated (time)",
    "EEGDINO": "Constraints violated (time)",
    "EEGInceptionMI": "Constraints violated (time)",
    "EEGSimpleConv": "Constraints violated (time)",
    "EEGX": "Constraints violated (time)",
    "EMG2QwertyNet": "Constraints violated (time)",
    "FBCNet": "Cannot create Dim with inconsistent min and max",
    "FBMSNet": "Cannot create Dim with inconsistent min and max",
    "FNIRSCNN1D": "Constraints violated (time)",
    "GCNsNet": "Attempted to use an uninitialized parameter",
    "IFNet": "Cannot create Dim with inconsistent min and max",
    "Labram": "Constraints violated (time)",
    "LUNA": "Constraints violated (time)",
    "MAPA": "Could not extract specialized integer from data-dependent expression u2",
    "MEGGPT": "Constraints violated (time)",
    "MEGXL": "Constraints violated (time)",
    "MetaNeuromotorHand": "Constraints violated (time)",
    "MIRepNet": "Constraints violated (time)",
    "MSCFormer": "Constraints violated (time)",
    "MtReNIRS": "Constraints violated (time)",
    "MVPFormer": "Constraints violated (time)",
    "NeuroPose": "Constraints violated (time)",
    "NeuroRVQTokenizer": "Could not guard on data-dependent expression zuf0",
    "Pratibha2": "Constraints violated (time)",
    "SAMBA": "Constraints violated (time)",
    "SeizureTransformer": "Constraints violated (time)",
    "SensingDynamics": "Constraints violated (time)",
    "SignalJEPA": "Constraints violated (time)",
    "SleepFM": "Constraints violated (time)",
    "SleepFMStager": "Constraints violated (time)",
    "SPARCNet": "Constraints violated (time)",
    "STEEGFormer": "Constraints violated (time)",
    "TCFormer": "Constraints violated (time)",
    "TFMTokenizer": "Constraints violated (time)",
    "TinyMyo": "Constraints violated (time)",
    "USleep": "Constraints violated (time)",
    "VEMG2Pose": "Constraints violated (time)",
}


@PARAMS
def test_export_with_dynamic_time(model_name, required_params, signal_params, request):
    model, x = _build_case(model_name, required_params, signal_params)
    if model._time_axis == "fixed":
        pytest.skip("fixed length")
    if model_name == "BBL":
        # Its export fails as the others do, but only after about ten minutes.
        pytest.skip("export takes longer than the CI timeout")
    if model_name in _EXPORT_STATIC_TIME:
        request.applymarker(
            pytest.mark.xfail(reason=_EXPORT_STATIC_TIME[model_name], strict=True)
        )
    # From twice the build length: a dense model drops its time axis at the build
    # length only, so its output keeps one rank over the exported range.
    C, T = x.shape[1:]
    x = torch.randn(2, C, 2 * T)
    time = torch.export.Dim("time", min=2 * T, max=4 * T)
    program = torch.export.export(model, (x,), dynamic_shapes=({2: time},))
    longer = torch.randn(2, C, 4 * T)
    torch.testing.assert_close(program.module()(longer), model(longer))
