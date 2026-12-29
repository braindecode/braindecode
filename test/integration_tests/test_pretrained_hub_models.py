"""
Integration tests for pre-trained models on Hugging Face Hub.

These tests verify that all pre-trained models can be loaded from the Hub
and perform forward passes successfully.

Weights are cached in the MNE data directory (~/mne_data/braindecode_hub)
to optimize storage and avoid redundant downloads.
"""

from pathlib import Path

import pytest
import torch


def get_hub_cache_dir():
    """Get the cache directory for Hugging Face Hub models.

    Uses the MNE data directory if available, otherwise falls back to
    ~/mne_data/braindecode_hub.

    Returns
    -------
    str
        Path to the cache directory for Hub models.
    """
    try:
        import mne

        mne_data = mne.get_config("MNE_DATA")
        if mne_data:
            cache_dir = Path(mne_data) / "braindecode_hub"
        else:
            cache_dir = Path.home() / "mne_data" / "braindecode_hub"
    except ImportError:
        cache_dir = Path.home() / "mne_data" / "braindecode_hub"

    cache_dir.mkdir(parents=True, exist_ok=True)
    return str(cache_dir)


@pytest.fixture(scope="module")
def hub_cache_dir():
    """Fixture providing the Hub cache directory."""
    return get_hub_cache_dir()


# Mark all tests in this module as integration tests (slow, require network)
pytestmark = [
    pytest.mark.integration,
    pytest.mark.network,
    pytest.mark.huggingface,
    pytest.mark.slow,
]


class TestBENDRPretrained:
    """Tests for BENDR pre-trained model."""

    @pytest.fixture
    def model(self, hub_cache_dir):
        """Load BENDR model from Hub."""
        from braindecode.models import BENDR

        return BENDR.from_pretrained(
            "braindecode/braindecode-bendr",
            revision="738171f1b417de6afa342fe6c2ff433cd5f1f335",
            n_outputs=2,
            cache_dir=hub_cache_dir,
        )

    @pytest.mark.skipif(torch.__version__ < "2.9", reason="Requires Dynamo ONNX export")
    def test_onnx_released(self, model):
        from test.unit_tests.models._onnx import check_onnx

        check_onnx(model.eval(), torch.randn(2, 20, 1280), external_data=True)

    def test_input_projection_is_the_released_one(self, model):
        """Values of ``input_conditioning.4`` in the authors' contextualizer.pt."""
        projection = model.contextualizer.input_conditioning[3]
        torch.testing.assert_close(
            projection.weight[0, :4],
            torch.tensor([-5.296335e-05, -7.471306e-05, -9.043071e-06, -5.583972e-05]),
            rtol=1e-4,
            atol=0,
        )
        torch.testing.assert_close(
            projection.bias[:4],
            torch.tensor([6.736068e-05, 5.748072e-03, 6.503593e-03, -1.443186e-04]),
            rtol=1e-4,
            atol=0,
        )

    def test_load_from_hub(self, model):
        """Test that BENDR can be loaded from Hugging Face Hub."""
        assert model is not None
        assert model.n_chans == 20
        assert model.n_outputs == 2

    def test_forward_pass(self, model):
        """Test that BENDR forward pass works correctly."""
        model.eval()
        # 5 seconds at 256 Hz (default for BENDR)
        x = torch.randn(2, model.n_chans, 256 * 5)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 2)


class TestBIOTPretrained:
    """Tests for BIOT pre-trained models."""

    @pytest.fixture(
        params=[
            "braindecode/biot-pretrained-prest-16chs",
            "braindecode/biot-pretrained-shhs-prest-18chs",
            "braindecode/biot-pretrained-six-datasets-18chs",
        ]
    )
    def model_and_repo(self, request, hub_cache_dir):
        """Load BIOT models from Hub."""
        from braindecode.models import BIOT

        repo = request.param
        model = BIOT.from_pretrained(repo, cache_dir=hub_cache_dir)
        return model, repo

    def test_load_from_hub(self, model_and_repo):
        """Test that BIOT models can be loaded from Hugging Face Hub."""
        model, repo = model_and_repo
        assert model is not None

        if "16chs" in repo:
            assert model.n_chans == 16
        else:
            assert model.n_chans == 18

    def test_forward_pass(self, model_and_repo):
        """Test that BIOT forward pass works correctly."""
        model, _ = model_and_repo
        model.eval()
        x = torch.randn(2, model.n_chans, model.n_times)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, model.n_outputs)


_SJEPA_N_TIMES = 256  # arbitrary window length for loading downstream variants


class TestSignalJEPAPretrained:
    """Tests for SignalJEPA pre-trained model."""

    @pytest.fixture
    def model(self, hub_cache_dir):
        """Load SignalJEPA model from Hub."""
        from braindecode.models import SignalJEPA

        return SignalJEPA.from_pretrained(
            "braindecode/signal-jepa",
            cache_dir=hub_cache_dir,
        )

    def test_load_from_hub(self, model):
        """Test that SignalJEPA can be loaded from Hugging Face Hub."""
        assert model is not None
        assert model.n_chans == 62

    def test_forward_pass(self, model):
        """Test that SignalJEPA forward pass works correctly."""
        model.eval()
        x = torch.randn(2, model.n_chans, _SJEPA_N_TIMES)
        with torch.no_grad():
            out = model(x)
        # SignalJEPA outputs contextual features, not class predictions
        assert out.shape[0] == 2
        assert out.shape[2] == 64  # embedding dimension


class TestSignalJEPAContextualPretrained:
    """Tests for SignalJEPA_Contextual pre-trained model."""

    @pytest.fixture
    def model(self, hub_cache_dir):
        """Load SignalJEPA_Contextual model from Hub."""
        from braindecode.models import SignalJEPA_Contextual

        return SignalJEPA_Contextual.from_pretrained(
            "braindecode/signal-jepa",
            n_times=_SJEPA_N_TIMES,
            n_outputs=4,
            strict=False,
            cache_dir=hub_cache_dir,
        )

    def test_load_from_hub(self, model):
        """Test that SignalJEPA_Contextual can be loaded from Hugging Face Hub."""
        assert model is not None
        assert model.n_chans == 62
        assert model.n_times == _SJEPA_N_TIMES
        assert model.n_outputs == 4

    def test_forward_pass(self, model):
        """Test that SignalJEPA_Contextual forward pass works correctly."""
        model.eval()
        x = torch.randn(2, model.n_chans, model.n_times)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, model.n_outputs)


class TestSignalJEPAPostLocalPretrained:
    """Tests for SignalJEPA_PostLocal pre-trained model."""

    @pytest.fixture
    def model(self, hub_cache_dir):
        """Load SignalJEPA_PostLocal model from Hub."""
        from braindecode.models import SignalJEPA_PostLocal

        return SignalJEPA_PostLocal.from_pretrained(
            "braindecode/signal-jepa_without-chans",
            n_chans=62,
            n_times=_SJEPA_N_TIMES,
            n_outputs=4,
            strict=False,
            cache_dir=hub_cache_dir,
        )

    def test_load_from_hub(self, model):
        """Test that SignalJEPA_PostLocal can be loaded from Hugging Face Hub."""
        assert model is not None
        assert model.n_chans == 62
        assert model.n_times == _SJEPA_N_TIMES
        assert model.n_outputs == 4

    def test_forward_pass(self, model):
        """Test that SignalJEPA_PostLocal forward pass works correctly."""
        model.eval()
        x = torch.randn(2, model.n_chans, model.n_times)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, model.n_outputs)


class TestSignalJEPAPreLocalPretrained:
    """Tests for SignalJEPA_PreLocal pre-trained model."""

    @pytest.fixture
    def model(self, hub_cache_dir):
        """Load SignalJEPA_PreLocal model from Hub."""
        from braindecode.models import SignalJEPA_PreLocal

        return SignalJEPA_PreLocal.from_pretrained(
            "braindecode/signal-jepa_without-chans",
            n_chans=62,
            n_times=_SJEPA_N_TIMES,
            n_outputs=4,
            strict=False,
            cache_dir=hub_cache_dir,
        )

    def test_load_from_hub(self, model):
        """Test that SignalJEPA_PreLocal can be loaded from Hugging Face Hub."""
        assert model is not None
        assert model.n_chans == 62
        assert model.n_times == _SJEPA_N_TIMES
        assert model.n_outputs == 4

    def test_forward_pass(self, model):
        """Test that SignalJEPA_PreLocal forward pass works correctly."""
        model.eval()
        x = torch.randn(2, model.n_chans, model.n_times)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, model.n_outputs)


class TestLabramPretrained:
    """Tests for Labram pre-trained model."""

    @pytest.fixture
    def model(self, hub_cache_dir):
        """Load Labram model from Hub."""
        from braindecode.models import Labram

        return Labram.from_pretrained(
            "braindecode/labram-pretrained",
            cache_dir=hub_cache_dir,
        )

    def test_load_from_hub(self, model):
        """Test that Labram can be loaded from Hugging Face Hub."""
        assert model is not None
        assert model.n_chans == 128
        assert model.n_times == 3000
        assert model.n_outputs >= 0

    def test_forward_pass(self, model):
        """Test that Labram forward pass works correctly."""
        model.eval()
        x = torch.randn(2, model.n_chans, model.n_times)
        with torch.no_grad():
            out = model(x)
        expected_out_dim = model.n_outputs if model.n_outputs > 0 else model.embed_dim
        assert out.shape == (2, expected_out_dim)


class TestSTEEGFormerPretrained:
    """Tests for the braindecode re-hosted STEEGFormer checkpoint."""

    @pytest.fixture
    def model(self, hub_cache_dir):
        """Load STEEGFormer-small from Hub."""
        from braindecode.models import STEEGFormer

        return STEEGFormer.from_pretrained(
            "braindecode/STEEGFormer-small",
            n_outputs=2,
            chan_pos_idx=list(range(22)),  # explicit identity: this test checks load, not montage
            cache_dir=hub_cache_dir,
        )

    def test_load_from_hub(self, model):
        """Test that STEEGFormer can be loaded from Hugging Face Hub."""
        assert model is not None
        assert model.n_chans == 22
        assert model.n_times == 1000
        assert model.n_outputs == 2
        assert model.embed_dim == 512
        assert model.depth == 8
        assert model.n_chans_pos == 145

    def test_forward_pass(self, model):
        """Test that STEEGFormer forward pass works correctly."""
        model.eval()
        x = torch.randn(2, model.n_chans, model.n_times)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, model.n_outputs)


# Parametrized test for quick validation of all models
@pytest.mark.parametrize(
    "model_cls,repo_id,expected_n_chans",
    [
        ("BENDR", "braindecode/braindecode-bendr", 20),
        ("BIOT", "braindecode/biot-pretrained-prest-16chs", 16),
        ("BIOT", "braindecode/biot-pretrained-shhs-prest-18chs", 18),
        ("BIOT", "braindecode/biot-pretrained-six-datasets-18chs", 18),
        ("SignalJEPA", "braindecode/signal-jepa", 62),
        # SignalJEPA_Contextual/PreLocal/PostLocal require extra kwargs
        # (n_times, n_outputs, strict=False) that this parametrized test
        # does not pass — they are exercised by the dedicated
        # Test*Pretrained classes above.
        ("Labram", "braindecode/labram-pretrained", 128),
        ("MIRepNet", "braindecode/mirepnet-pretrained", 45),
        ("STEEGFormer", "braindecode/STEEGFormer-small", 22),
        ("BrainBERT", "braindecode/brainbert-pretrained", 1),
        ("DuIN", "braindecode/duin-pretrained", 10),
        ("MEGGPT", "braindecode/meggpt-pretrained", 52),
        ("CORTEG", "braindecode/corteg-small-pretrained", 8),
        ("CORTEG", "braindecode/corteg-stanford-pooled", 8),
        ("BBL", "braindecode/bbl-pretrained", 306),
    ],
)
def test_all_pretrained_models_load(
    model_cls, repo_id, expected_n_chans, hub_cache_dir
):
    """Test that all pre-trained models can be loaded from Hub."""
    import braindecode.models as models

    cls = getattr(models, model_cls)
    cache_dir = hub_cache_dir

    # BENDR and STEEGFormer require n_outputs to build the classification head
    if model_cls in ("BENDR", "STEEGFormer"):
        model = cls.from_pretrained(repo_id, n_outputs=2, cache_dir=cache_dir)
    else:
        model = cls.from_pretrained(repo_id, cache_dir=cache_dir)

    assert model is not None
    assert model.n_chans == expected_n_chans


@pytest.mark.parametrize(
    "model_cls,repo_id",
    [
        ("BENDR", "braindecode/braindecode-bendr"),
        ("BIOT", "braindecode/biot-pretrained-prest-16chs"),
        # SignalJEPA_Contextual/PreLocal/PostLocal require extra kwargs
        # (n_times, n_outputs, strict=False); exercised by their dedicated
        # Test*Pretrained classes above.
        ("Labram", "braindecode/labram-pretrained"),
        ("MIRepNet", "braindecode/mirepnet-pretrained"),
        ("STEEGFormer", "braindecode/STEEGFormer-small"),
        ("BrainBERT", "braindecode/brainbert-pretrained"),
        ("DuIN", "braindecode/duin-pretrained"),
    ],
)
def test_pretrained_models_forward_pass(model_cls, repo_id, hub_cache_dir):
    """Test forward pass for all classification-ready pre-trained models."""
    import braindecode.models as models

    cls = getattr(models, model_cls)
    cache_dir = hub_cache_dir

    # BENDR and STEEGFormer require/request n_outputs parameter
    if model_cls == "BENDR":
        model = cls.from_pretrained(repo_id, n_outputs=2, cache_dir=cache_dir)
        x = torch.randn(2, model.n_chans, 256 * 5)
    elif model_cls == "STEEGFormer":
        model = cls.from_pretrained(repo_id, n_outputs=2, cache_dir=cache_dir)
        x = torch.randn(2, model.n_chans, model.n_times)
    else:
        model = cls.from_pretrained(repo_id, cache_dir=cache_dir)
        x = torch.randn(2, model.n_chans, model.n_times)

    model.eval()
    with torch.no_grad():
        out = model(x)

    assert out.shape[0] == 2  # batch size
    assert len(out.shape) == 2  # (batch, n_outputs)


@pytest.mark.parametrize(
    "variant,digest,expected",
    [
        (
            "default",
            "82a08ecf98750b6aa446b5df4784323d656f146c6302b9c9a121a91718ad4a3a",
            [
                [0, 6.39e-6, 0, 0.99997411, 7.8e-7, 1.869e-5, 3e-8],
                [0, 0.98837716, 0.00036768, 0.00295553, 1e-8, 0, 0.00829963],
            ],
        ),
        (
            "lite",
            "324ea603b4761d6ffa02173cfcfe4f81ad22870e1bef1f61ccd2a2c0a8f69082",
            [
                [0.00242702, 0, 0, 0.03916897, 0, 0.56369183, 0.39471218],
                [2.28e-6, 9.19e-6, 0.99115943, 6e-8, 2.09e-5, 0.00240587, 0.00640228],
            ],
        ),
        (
            "beta",
            "b24a3584ecb7abd3faf8a0bd5595d7a0b172a25ef95f912cab08f082bb65ba1d",
            [
                [0, 0, 0, 0.68022866, 0.03348501, 0, 0.28628633],
                [0, 0, 1e-8, 0.74269079, 0.1747093, 0, 0.0825999],
            ],
        ),
    ],
)
def test_iclabel_pretrained(variant, digest, expected, hub_cache_dir):
    """Compare all loaded tensors and the SCCN MAT graph evaluated by oracle.py."""
    import hashlib

    import numpy as np

    from braindecode.preprocessing import ICLabel

    model = ICLabel.from_pretrained(variant, cache_dir=hub_cache_dir)
    checksum = hashlib.sha256()
    for _, tensor in sorted(model.state_dict().items()):
        checksum.update(tensor.numpy().tobytes())
    assert checksum.hexdigest() == digest
    rng = np.random.default_rng(71)
    shapes = [(32, 32), (1, 100)]
    if variant == "default":
        shapes.append((1, 100))
    features = [
        rng.uniform(-0.6, 0.6, size=(2, 1, *shape)).transpose(2, 3, 1, 0)
        for shape in shapes
    ]
    np.testing.assert_allclose(
        model.predict_proba(*features), expected, rtol=0, atol=1e-5
    )
