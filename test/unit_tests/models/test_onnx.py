"""Public ONNX export and runtime parity checks."""

import os
import stat
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import partialmethod
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
from scipy.signal import lfilter
from torch import nn
from torch.onnx import export as torch_export

from braindecode import models
from braindecode.models import export_onnx, util
from braindecode.models._summary import _TOKENIZERS, _resolve_kwargs
from braindecode.modules import FilterBankLayer
from test.unit_tests.models import _onnx
from test.unit_tests.models._fixtures import (
    _architecture_kwargs,
    _build_case,
    _get_signal_params,
    _tensor_leaves,
)
from test.unit_tests.models._onnx import NEEDS_FIT, check_onnx, requires_onnx_export


@pytest.fixture(autouse=True)
def _seed():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(42)
        yield


@pytest.fixture
def path(tmp_path):
    return tmp_path / "model.onnx"


@pytest.fixture
def model():
    net = models.EEGNet(
        n_chans=3, n_times=1000, n_outputs=2, final_layer_with_constraint=True
    )
    net.train().final_layer.eval()
    return net


def _state(model):
    weights = {
        k: None if nn.parameter.is_lazy(v) else v.clone()
        for k, v in model.state_dict().items()
    }
    return weights, [m.training for m in model.modules()], torch.get_rng_state()


@contextmanager
def _unchanged(model):
    before = _state(model)
    yield
    torch.testing.assert_close(_state(model), before, atol=0, rtol=0)


@pytest.fixture
def previous(path):
    path.write_bytes(b"previous")
    yield path
    assert path.read_bytes() == b"previous"
    assert list(path.parent.iterdir()) == [path]


def _fail_capture(model, args, **kwargs):
    model(*args)
    torch.rand(1)
    args[0].zero_()
    raise RuntimeError("injected capture failure")


def _fail_after_save(*args, **kwargs):
    torch_export(*args, **kwargs)
    raise RuntimeError("injected save failure")


def _force_external(*args, **kwargs):
    kwargs["external_data"] = True
    return torch_export(*args, **kwargs)


def _fail_publication(source, graph, destination):
    if destination == graph:
        raise RuntimeError("injected publication failure")
    return Path.replace(source, destination)


@pytest.mark.parametrize(
    "failure, message",
    [
        (_fail_capture, "injected capture"),
        pytest.param(_fail_after_save, "injected save", marks=requires_onnx_export),
        pytest.param(_force_external, "external_data=True", marks=requires_onnx_export),
        (None, "did not return an ONNX program"),
    ],
)
def test_export_failure(model, previous, failure, message, monkeypatch):
    x = torch.randn(2, 3, 1000)
    original = x.clone()
    monkeypatch.setattr(torch.onnx, "export", failure or Mock(return_value=None))
    external = failure is not _force_external
    error = RuntimeError if external else ValueError
    with _unchanged(model), pytest.raises(error, match=message):
        export_onnx(model, previous, x, external_data=external)
    assert torch.equal(x, original)


@requires_onnx_export
def test_publication_failure(model, previous):
    fail = partialmethod(_fail_publication, previous)
    with (
        patch.object(type(previous), "replace", fail),
        pytest.raises(RuntimeError, match="injected publication"),
    ):
        export_onnx(model, previous, external_data=True)


def test_protobuf_limit(model, previous, monkeypatch):
    limit = ValueError("The proto size is larger than the 2 GB limit.")
    monkeypatch.setattr(torch.onnx, "export", Mock(side_effect=limit))
    with pytest.raises(ValueError) as exc:
        export_onnx(model, previous)
    assert exc.value is limit


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"f": "other.onnx"}, "use path"),
        ({"dynamo": False}, "dynamo=True"),
        ({"export_params": False}, "keep_initializers_as_inputs"),
    ],
)
def test_export_onnx_invalid_options(model, previous, kwargs, message):
    with pytest.raises(ValueError, match=message):
        export_onnx(model, previous, **kwargs)


@pytest.mark.parametrize("model_cls", [models.TCN, models.BDTCN])
def test_export_onnx_needs_example(model_cls, path):
    _reject(model_cls(n_chans=3, n_outputs=2), path, None, "example_input")


@pytest.mark.parametrize("package", ["onnx", "onnxscript"])
def test_export_onnx_missing_packages(model, path, monkeypatch, package):
    monkeypatch.setitem(sys.modules, package, None)
    with pytest.raises(ImportError, match="pip install onnx onnxscript"):
        export_onnx(model, path)


def test_onnx_comparison():
    a, b = torch.tensor([[1.0, 2.0]]), torch.tensor([[20000, 20001]])
    expected = {"features": a, "indices": (b,)}
    x, y = a.numpy(), b.numpy()
    _onnx.assert_outputs([x, y], expected)
    for bad in ([x], [y, x], [x.astype(float), y], [x.ravel(), y], [x, y + 1]):
        with pytest.raises(AssertionError):
            _onnx.assert_outputs(bad, expected)
    a.fill_(torch.inf)
    with pytest.raises(AssertionError):
        _onnx.assert_outputs([x, y], expected)


def _small_case(name):
    from test.unit_tests.models import test_brainomni, test_models

    if name == "GCNsNet":
        model = models.GCNsNet(n_chans=3, n_times=32, n_outputs=2)
    elif name == "BrainOmni":
        model = test_brainomni._small_brainomni()
    elif name == "BrainTokenizer":
        model = test_brainomni._small_tokenizer()
    elif name == "NeuroRVQTokenizer":
        model = test_models._small_neurorvq_tokenizer(statistic_code_usage=True)
    else:
        assert name == "TFMTokenizer"
        model = test_models._small_tfm_tokenizer(n_chans=3, n_times=500)
    return model.eval(), torch.randn(2, model.n_chans, model.n_times)


def _reject(model, path, example, message):
    with _unchanged(model), pytest.raises(ValueError, match=message):
        export_onnx(model, path, example)
    assert not path.exists()


@pytest.mark.parametrize("name", NEEDS_FIT)
def test_onnx_cold_state(name, path):
    model, x = _small_case(name)
    for example in (x, None):
        _reject(model, path, example, "fit_graph|initialize|checkpoint")
    if name == "GCNsNet":
        model.fit_graph(torch.randn_like(x))
        assert any(nn.parameter.is_lazy(p) for p in model.parameters())
        _reject(model, path, x, "uninitialized.*forward")


class _Outputs(nn.Sequential):
    def forward(self, x):
        if hasattr(self[0], "tokenize"):
            return self[0].tokenize(x)
        out = self[0](x, return_features=True)
        keys = ("features", "embedding", "cls_token", "tokens")
        return tuple(out[key] for key in keys if out.get(key) is not None)


@pytest.fixture
def eegnet():
    return _build_case("EEGNet", ["n_outputs", "n_times", "chs_info", "sfreq"], None)


def test_onnx_capture_does_not_leak_to_training(monkeypatch):
    # Simulate the process-global flag while a separate thread runs an export.
    monkeypatch.setattr(torch.onnx, "is_in_onnx_export", Mock(return_value=True))
    model, x = _small_case("NeuroRVQTokenizer")
    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(model.tokenize, x).result()
    state = model.state_dict()
    codebooks = [k.removesuffix(".initted") for k in state if k.endswith(".initted")]
    assert codebooks
    for prefix in codebooks:
        assert state[prefix + ".initted"].item() == 1
        assert state[prefix + ".weight"].count_nonzero() > 0


_BANK = dict(n_chans=3, sfreq=200.0, band_filters=[(4, 8)], verbose=False)


@pytest.fixture
def signal():
    # Silence, impulses at both boundaries, and noise.
    x = torch.randn(4, 3, 1000)
    x[:3].zero_()
    x[1, :, 0] = x[2, :, -1] = 1
    return x


_FIR = "forward causal zero zero-double minimum minimum-half".split()
_IIR = {
    0: ("forward", "zero"),
    1: ("causal", "zero-double"),
    2: ("forward", "zero-double"),
    4: ("causal", "zero"),
}


@requires_onnx_export
class TestONNX:
    @pytest.mark.parametrize("name", sorted(set(NEEDS_FIT) | _TOKENIZERS))
    def test_fitted_state(self, name, path):
        model, x = _small_case(name)
        _onnx.prepare_onnx_case(model, torch.randn(128, *x.shape[1:]))
        with (
            patch.object(torch.onnx, "export", _fail_after_save),
            _unchanged(model),
            pytest.raises(RuntimeError, match="injected save"),
        ):
            export_onnx(model, path, x)
        assert not path.exists()
        with _unchanged(model):
            program = export_onnx(model, path, x)
        _onnx.check_predictions(path, model, x)
        if name == "NeuroRVQTokenizer":
            captured = program.exported_program.module()
            with _unchanged(captured):
                captured(x)
            target, reconstruction = model(x)
            assert target.shape == reconstruction.shape

    @pytest.mark.parametrize("name", ["EEGNet", "Labram", *sorted(_TOKENIZERS)])
    def test_outputs(self, name, tmp_path):
        if name in _TOKENIZERS:
            model, x = _small_case(name)
            if name in NEEDS_FIT:
                model.tokenize(torch.randn(128, *x.shape[1:]))
        else:
            kwargs = None
            if name == "Labram":
                kwargs = dict(
                    chs_info=util._get_labram_chs_info(), n_times=200, num_layers=1
                )
            model, x = _build_case(name, ["n_outputs", "n_times", "chs_info"], kwargs)
        wrapper = _Outputs(model).eval()
        outputs = list(_tensor_leaves(wrapper(x)))
        if name in _TOKENIZERS:
            assert any(t.dtype == torch.long for t in outputs)
        else:
            assert len(outputs) == (4 if name == "Labram" else 2)
        check_onnx(wrapper, x, tmp_path)

    def test_dynamic_batch(self, eegnet, tmp_path):
        model, x = eegnet
        dynamic = ({0: torch.export.Dim("batch")},)
        probes = [torch.randn(n, *x.shape[1:]) for n in (3, 1)]
        check_onnx(model, x, tmp_path, dynamic_shapes=dynamic, probes=probes)

    def test_adapt_input(self, eegnet, tmp_path):
        model, x = eegnet
        model.adapt_input(chs_info=model.chs_info[::-1], sfreq=500)
        _reject(model, tmp_path / "model.onnx", None, "example_input")
        check_onnx(model, torch.randn(*x.shape[:-1], 2 * x.shape[-1]), tmp_path)

    @pytest.mark.parametrize("device", ["cuda", "mps", "xpu", "hpu"])
    def test_accelerator(self, device, eegnet, tmp_path):
        backend = getattr(torch, device, None)
        if backend is None or not backend.is_available():
            pytest.skip(f"{device} is unavailable")
        model, x = eegnet
        check_onnx(model.to(device), x.to(device), tmp_path)
        assert next(model.parameters()).device.type == device

    @pytest.mark.slow
    @pytest.mark.parametrize(
        "name,required,signal",
        [
            pytest.param(name, required, signal, id=name)
            for name, required, signal in util.models_mandatory_parameters
            if _architecture_kwargs(name)
        ],
    )
    def test_full_size(self, name, required, signal, tmp_path):
        kwargs, _, shape = _resolve_kwargs(name, required, signal)
        if name == "MEGXL":
            # Keep the registry window to fit all eight layers in memory.
            kwargs = _get_signal_params(signal, required)
            kwargs.pop("num_layers")
            shape = len(kwargs["chs_info"]), kwargs["n_times"]
        assert _architecture_kwargs(name).keys().isdisjoint(kwargs)
        model = util.models_dict[name](**kwargs).eval()
        x = torch.randn(2, *shape)
        _onnx.prepare_onnx_case(model, torch.randn_like(x))
        check_onnx(model, x, tmp_path, external_data=True)

    @pytest.mark.parametrize("external_data", [False, True])
    def test_replacement(self, model, path, external_data):
        import onnx

        path.touch(mode=0o600)
        x = (
            torch.randn(*model.input_shape)
            if external_data
            else torch.randn(2, 3, 1000)
        )
        example = None if external_data else x
        with _unchanged(model):
            export_onnx(model, path, example, external_data=external_data)
        _onnx.check_predictions(path, model, x)
        files = list(path.parent.iterdir())
        assert len(files) == (2 if external_data else 1)
        if os.name == "posix":
            assert all(stat.S_IMODE(file.stat().st_mode) == 0o600 for file in files)
        graph = onnx.load(path, load_external_data=False).graph
        assert any(t.external_data for t in graph.initializer) == external_data

    def test_inferred_input(self, model, path):
        import onnx

        model.double().cpu()
        with _unchanged(model):
            program = export_onnx(model, path, input_names=["eeg"])
        assert isinstance(program, torch.onnx.ONNXProgram)
        (signal,) = onnx.load(path).graph.input
        assert signal.name == "eeg"
        assert signal.type.tensor_type.elem_type == onnx.TensorProto.DOUBLE
        assert [d.dim_value for d in signal.type.tensor_type.shape.dim] == [1, 3, 1000]
        assert list(path.parent.iterdir()) == [path]

    def test_syncnet_negative_beta(self, tmp_path):
        model = models.SyncNet(
            n_chans=3, n_times=1000, n_outputs=2, beta_init_values=(-0.001, -0.001)
        )
        x = torch.randn(2, 3, 1000)
        _reject(model, tmp_path / "model.onnx", x, "beta.*eval")

        model.eval()(x)
        check_onnx(model, x, tmp_path)

    def test_explicit_weight_inputs(self, path):
        linear = torch.nn.Linear(3, 2)
        x = torch.randn(2, 3)
        opts = dict(export_params=False, keep_initializers_as_inputs=True)
        export_onnx(linear, path, x, input_names=["x"], **opts)
        session = _onnx.load_onnx(path)
        feed = {k: v.numpy() for k, v in linear.state_dict().items()}
        _onnx.assert_outputs(session.run(None, {"x": x.numpy(), **feed}), linear(x))

    @pytest.mark.parametrize("name", ["FBCNet", "FBMSNet", "FBLightConvNet", "IFNet"])
    def test_iir_predictions(self, name, tmp_path):
        # The catalog already exports each of these models with its default FIR bank.
        params = dict(sfreq=200.0, filter_parameters=dict(method="iir"))
        model, x = _build_case(name, ["n_chans", "n_times", "n_outputs"], params)
        check_onnx(model, x, tmp_path)

    @pytest.mark.parametrize(
        "phase,order",
        [(phase, None) for phase in _FIR]
        + [(phase, order) for order, phases in _IIR.items() for phase in phases],
    )
    def test_filter_response(self, phase, order, signal, tmp_path):
        if order is None:
            layer = FilterBankLayer(**_BANK, phase=phase)
        else:
            params = dict(ftype="butter", order=order)
            layer = FilterBankLayer(
                **_BANK, phase=phase, method="iir", iir_params=params
            )
            a, b = layer.a_list[0].numpy(), layer.b_list[0].numpy()
            reference = lfilter(b, a, signal.double().numpy())
            if phase.startswith("zero"):
                reference = lfilter(b, a, reference[..., ::-1])[..., ::-1].copy()
            expected = torch.from_numpy(reference).to(signal)
            torch.testing.assert_close(
                layer(signal)[:, 0], expected, atol=1e-4, rtol=1e-4
            )
        check_onnx(layer, signal, tmp_path, probes=[signal, torch.randn_like(signal)])

    def test_iir_missing_scan(self, signal, tmp_path, monkeypatch):
        layer = FilterBankLayer(**_BANK, method="iir")
        monkeypatch.setitem(sys.modules, "torch._higher_order_ops.scan", None)
        with pytest.raises(RuntimeError, match="IIR.*PyTorch.*Scan"):
            export_onnx(layer, tmp_path / "model.onnx", signal)

    @pytest.mark.parametrize("batch", [1, 2])
    def test_luna_spectral_phase(self, batch, tmp_path):
        size = 40
        model, x = _build_case(
            "LUNA",
            ["n_chans", "n_outputs"],
            dict(n_times=4 * size, patch_size=size, embed_dim=32, depth=1, num_heads=4),
        )
        x = x[:batch]
        patches = torch.randn_like(x).unflatten(-1, (-1, size))
        centered = (patches - patches.mean(dim=-1, keepdim=True)).flatten(-2)
        angles = 2 * torch.pi * torch.arange(x.size(-1)) / size
        harmonics = (3 * angles + 0.1).sin() - (6 * angles).cos()
        period_four = x.new_tensor([0, 1, 0, -1]).repeat(size)
        waves = (period_four, harmonics[:size].repeat(4), harmonics)
        gain = torch.arange(1, batch * 3 + 1).reshape(batch, 3, 1) / 4
        probes = [torch.randn_like(x), centered, *(gain * wave for wave in waves)]
        check_onnx(model, x, tmp_path, probes=probes)


def _ill_conditioned_signals(x, extra=()):
    periodic = x.new_tensor([0, 1, 0, -1]).repeat(x.size(-1) // 4).expand_as(x)
    channels = (
        0,
        x[:, 1] * 0.01,
        1,
        periodic[:, 1],
        x[:, 0],
        x[:, 0] + 1e-5 * torch.randn_like(x[:, 1]),
        *extra,
    )
    yield torch.ones_like(x)
    yield periodic
    for channel in channels:
        signal = x.clone()
        signal[:, 1] = channel
        yield signal


@pytest.fixture
def hand():
    model = models.MetaNeuromotorHand(n_times=32000).eval()
    return model, torch.randn(*model.input_shape)


@pytest.mark.parametrize("portable", [False, True])
def test_onnx_hand_emissions(hand, tmp_path, portable):
    _onnx.require_onnx_loop()
    model, x = hand
    model.portable_matrix_log = portable
    assert model(x).shape == (1, 38, 100)
    probes = [torch.randn_like(x), torch.zeros_like(x), x * 1e-6]
    if portable:
        # Cross the numerical rank boundary within this window.
        gain = x[:, 1] * torch.linspace(0.01, 0.2, x.size(-1))
        probes.extend(_ill_conditioned_signals(x, (gain, x[:, 0] + 0.01 * x[:, 1])))
    with nullcontext() if portable else pytest.warns(UserWarning, match="collinear"):
        check_onnx(model, x, tmp_path, probes=probes)


def test_onnx_hand_odd_channels(tmp_path):
    _onnx.require_onnx_loop()
    model = models.MetaNeuromotorHand(
        n_chans=3, num_adjacent_cov=1, n_times=32000, portable_matrix_log=True
    ).eval()
    check_onnx(model, torch.randn(*model.input_shape), tmp_path)


@requires_onnx_export
def test_onnx_hand_ill_conditioned_emissions(hand, tmp_path):
    model, x = hand
    model.log_softmax = True
    tail = nn.Sequential(*list(model.children())[1:], nn.LogSoftmax(-1)).eval()
    probes = []
    for signal in _ill_conditioned_signals(x):
        features = model.featurizer(signal)
        torch.testing.assert_close(tail(features), model(signal), atol=0, rtol=0)
        probes.append(features)
    check_onnx(tail, model.featurizer(x), tmp_path, probes=probes)


def test_hand_portable_matrix_log_toggle(hand):
    model, x = hand
    x[:, 1] = 0
    released = model(x)
    # Older whole-model pickles lack the mode flag.
    del model.featurizer.portable_matrix_log
    model._hub_mixin_config.pop("portable_matrix_log", None)
    assert torch.equal(model(x), released)
    model.portable_matrix_log = True
    restored = models.MetaNeuromotorHand.from_config(model.get_config())
    assert restored.portable_matrix_log is True
    assert not torch.allclose(model(x), released, rtol=1e-4, atol=1e-4)
    model.portable_matrix_log = False
    assert torch.equal(model(x), released)


def test_hand_portable_matrix_log_requires_bool():
    with pytest.raises(ValueError, match="portable_matrix_log"):
        models.MetaNeuromotorHand(portable_matrix_log="False")
