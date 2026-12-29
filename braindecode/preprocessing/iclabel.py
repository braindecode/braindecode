# Copyright (c) 2018, Swartz Center for Computational Neuroscience
# Adapted from https://github.com/sccn/ICLabel (BSD-2-Clause, see NOTICE.txt).
"""ICLabel probabilities for independent components of EEG."""

from itertools import pairwise

import numpy as np
import pandas as pd
import torch
from torch import nn


class ICLabel(nn.Module):
    """ICLabel from Pion-Tonachini et al. (2019) [iclabel2019]_.

    .. versionadded:: 2.2.0

    Score independent components before windowing EEG. Each row describes
    one component in the fitted ICA order. Review its scalp map, spectrum and
    activity before deciding whether to exclude it. The classifier leaves
    ICA fitting and exclusions to the caller. Call it directly, outside
    the preprocessing pipeline.

    Parameters
    ----------
    variant : {"default", "lite", "beta"}
        The default network uses scalp maps, power spectra and autocorrelations.
        Lite uses only maps and spectra. Beta uses the same two features with
        earlier weights for reproducing historical analyses.

    Notes
    -----
    .. rubric:: Pretrained Weights

    The constructor initializes random weights. Use :meth:`from_pretrained`
    with ``braindecode[hub]`` installed for the converted
    `SCCN weights <https://huggingface.co/braindecode/iclabel-pretrained>`__.
    The three convolutional branches in the default network encode spatial
    structure, spectral power and temporal dependence. The classifier averages
    probabilities over both polarities of the original and mirrored maps.

    Examples
    --------
    Given an MNE Raw or Epochs object ``inst`` and its fitted EEG ``ica``,
    use the external ``mne-icalabel`` package for feature extraction. ICLabel
    was developed for common-average-referenced EEG filtered at 1–100 Hz
    and decomposed with extended Infomax ICA. Use the original channel
    positions and keep the extractor's scaling and component order.

    >>> from braindecode.preprocessing import ICLabel
    >>> from mne_icalabel.iclabel import get_iclabel_features  # doctest: +SKIP
    >>> features = get_iclabel_features(inst, ica)  # doctest: +SKIP
    >>> model = ICLabel.from_pretrained()  # doctest: +SKIP
    >>> scores = model.predict_proba(*features)  # doctest: +SKIP
    >>> scores.sort_values("Eye", ascending=False)  # doctest: +SKIP

    For lite or beta, pass ``*features[:2]``. Use ``model(...)`` for tensors
    with the component axis first.

    References
    ----------
    .. [iclabel2019] Pion-Tonachini L, Kreutz-Delgado K, Makeig S.
       ICLabel: An automated electroencephalographic independent component
       classifier, dataset, and website. NeuroImage 198, 181–197 (2019).
       https://doi.org/10.1016/j.neuroimage.2019.05.026
    """

    labels = ("Brain", "Muscle", "Eye", "Heart", "Line Noise", "Channel Noise", "Other")

    def __init__(self, variant: str = "default") -> None:
        super().__init__()
        if variant not in ("default", "lite", "beta"):
            raise ValueError("variant must be default, lite or beta.")
        self.variant = variant
        self.image = _branch(True)
        self.psd = _branch(False)
        self.autocorr = _branch(False) if variant == "default" else None
        self.classifier = nn.Conv2d(
            712 if self.autocorr is not None else 612, len(self.labels), 4
        )

    @classmethod
    def from_pretrained(
        cls, variant: str = "default", *, cache_dir: str | None = None
    ) -> "ICLabel":
        """Load the selected variant in evaluation mode from the Hub cache.

        Parameters
        ----------
        variant : {"default", "lite", "beta"}
            SCCN checkpoint to load. Downloads the pinned file on first use.
        cache_dir : str | None
            Override the Hugging Face cache directory.

        Returns
        -------
        model : ICLabel
            Classifier with all parameters loaded from safetensors.
        """
        model = cls(variant).float()
        try:
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError(
                "Install braindecode[hub] to load ICLabel weights."
            ) from exc
        path = hf_hub_download(
            "braindecode/iclabel-pretrained",
            filename="model.safetensors",
            subfolder=None if variant == "default" else variant,
            revision="3355e07a4d2b62a30022faf8f94a6f6750a8d7a1",
            cache_dir=cache_dir,
        )
        model.load_state_dict(load_file(path), strict=True)
        return model.eval()

    @torch.inference_mode()
    def predict_proba(
        self, topo: np.ndarray, psd: np.ndarray, autocorr: np.ndarray | None = None
    ) -> pd.DataFrame:
        """Score unaugmented features in MNE-ICALabel array order.

        Parameters
        ----------
        topo : ndarray of shape (32, 32, 1, n_components)
            Scalp maps.
        psd : ndarray of shape (1, 100, 1, n_components)
            Power spectra.
        autocorr : ndarray of shape (1, 100, 1, n_components) | None
            Autocorrelations for default. Omit for lite and beta.

        Returns
        -------
        scores : pandas.DataFrame
            Seven named probabilities per component, indexed from zero.
        """
        arrays = (topo, psd) if autocorr is None else (topo, psd, autocorr)
        inputs = []
        for array in arrays:
            if (
                array.ndim != 4
                or not np.issubdtype(array.dtype, np.floating)
                or not np.isfinite(array).all()
            ):
                raise ValueError(
                    "Expected finite, four-dimensional floating ICLabel features."
                )
            data = array.transpose(3, 2, 0, 1).copy()
            inputs.append(torch.from_numpy(data).to(self.classifier.weight))
        scores = self(*inputs).float().cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite ICLabel scores. Check feature scaling.")
        return pd.DataFrame(scores, columns=self.labels)

    def forward(
        self,
        topo: torch.Tensor,
        psd: torch.Tensor,
        autocorr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return probabilities of shape (N, 7) in ``labels`` order.

        Pass one (N, 1, 32, 32) map batch and (N, 1, 1, 100) spectra.
        Only default also requires (N, 1, 1, 100) autocorrelations.
        """
        if (autocorr is None) != (self.autocorr is None):
            raise ValueError("Supply autocorr for default only.")
        if topo.ndim != 4 or topo.shape[1:] != (1, 32, 32) or not topo.size(0):
            raise ValueError("Expected nonempty topo of shape (N, 1, 32, 32).")
        for feature in (psd, autocorr):
            if feature is not None and feature.shape != (topo.size(0), 1, 1, 100):
                raise ValueError("Expected (N, 1, 1, 100) features with matching N.")
        flipped = topo.flip(-1)
        maps = self.image(torch.cat((topo, -topo, flipped, -flipped)))
        # The four views share the same non-spatial features.
        features = [self.psd(psd)]
        if self.autocorr is not None and autocorr is not None:
            features.append(self.autocorr(autocorr))
        vectors = torch.cat(features, -1).transpose(1, 3).repeat(4, 1, 4, 4)
        scores = self.classifier(torch.cat((maps, vectors), 1)).flatten(1)
        return scores.softmax(1).reshape(4, topo.size(0), -1).mean(0)


def _branch(image: bool) -> nn.Sequential:
    """Downsample scalp maps or preserve all 100 bins in the vector branches."""
    layers = []
    kernel = 4 if image else (1, 3)
    padding = 1 if image else (0, 1)
    channels = (1, 128, 256, 512 if image else 1)
    for source, target in pairwise(channels):
        layers.append(nn.Conv2d(source, target, kernel, 2 if image else 1, padding))
        layers.append(nn.LeakyReLU(0.2))
    return nn.Sequential(*layers)
