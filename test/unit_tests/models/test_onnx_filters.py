"""Compare ONNX filter responses and model predictions with eager outputs."""

import sys

import pytest
import torch
from scipy.signal import lfilter

from braindecode.models import FBCNet, FBLightConvNet, FBMSNet, IFNet, export_onnx
from braindecode.modules import FilterBankLayer
from test.unit_tests.models._onnx import check_onnx, requires_onnx_export

pytestmark = requires_onnx_export


@pytest.mark.parametrize("model_cls", [FBCNet, FBMSNet, FBLightConvNet, IFNet])
@pytest.mark.parametrize(
    "filter_parameters", [{"method": "iir"}, {}], ids=["iir", "fir"]
)
def test_onnx_filter_predictions(model_cls, filter_parameters, tmp_path):
    torch.manual_seed(42)
    model = model_cls(
        n_chans=3,
        n_times=1000,
        n_outputs=2,
        sfreq=200.0,
        filter_parameters=filter_parameters,
    ).eval()
    check_onnx(model, torch.randn(2, 3, 1000), tmp_path)


@pytest.fixture
def signal():
    x = torch.randn(4, 3, 1000, generator=torch.Generator().manual_seed(42))
    x[:3].zero_()
    x[1, :, 0] = x[2, :, -1] = 1
    return x


@pytest.mark.parametrize(
    "phase", ["forward", "causal", "zero", "zero-double", "minimum", "minimum-half"]
)
def test_onnx_fir_filter_response(phase, signal, tmp_path):
    layer = FilterBankLayer(
        n_chans=3, sfreq=200.0, band_filters=[(4, 8)], phase=phase, verbose=False
    )
    check_onnx(layer, signal, tmp_path, probes=[signal, torch.randn_like(signal)])


@pytest.mark.parametrize("phase", ["forward", "causal", "zero", "zero-double"])
@pytest.mark.parametrize("order", [0, 1, 2, 4])
def test_onnx_iir_filter_response(phase, order, signal, tmp_path):
    layer = FilterBankLayer(
        n_chans=3,
        sfreq=200.0,
        band_filters=[(4, 8)],
        method="iir",
        phase=phase,
        iir_params=dict(ftype="butter", output="ba", order=order),
        verbose=False,
    )
    a, b = layer.a_list[0].numpy(), layer.b_list[0].numpy()
    reference = lfilter(b, a, signal.double().numpy())
    if phase in ("zero", "zero-double"):
        reference = lfilter(b, a, reference[..., ::-1])[..., ::-1].copy()
    torch.testing.assert_close(
        layer(signal)[:, 0],
        torch.from_numpy(reference).to(signal),
        atol=1e-4,
        rtol=1e-4,
    )
    check_onnx(layer, signal, tmp_path, probes=[signal, torch.randn_like(signal)])


def test_onnx_iir_missing_scan(signal, tmp_path, monkeypatch):
    layer = FilterBankLayer(
        n_chans=3,
        sfreq=200.0,
        band_filters=[(4, 8)],
        method="iir",
        verbose=False,
    )
    monkeypatch.setitem(sys.modules, "torch._higher_order_ops.scan", None)
    with pytest.raises(RuntimeError, match="IIR.*PyTorch.*Scan"):
        export_onnx(layer, tmp_path / "model.onnx", signal)
