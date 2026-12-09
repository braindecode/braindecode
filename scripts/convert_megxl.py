# NeuralTrain reference: facebookresearch/neuroai (MIT), Meta Platforms, Inc. and affiliates.
"""Convert pnpl/MEG-XL's meg-xl-med.ckpt (paper) or meg-xl-med-v2.ckpt.

Usage: python scripts/convert_megxl.py CHECKPOINT MEG_RECORDING.fif NEW_DIRECTORY
Load the result with MEGXL.from_pretrained(NEW_DIRECTORY, n_outputs=...).
Reference weights: pnpl/MEG-XL@79838987b0fea6bd55bb9b4cccbe1e6f59e97362.
"""

import argparse
from pathlib import Path

import mne
import torch

from braindecode.models import MEGXL


def convert(state, model):
    """Translate the encoder and its frozen BioCodec, checking every destination key."""
    weights = {}
    for key, value in state.items():
        if key.startswith(
            ("tokenizer.decoder.", "biocodec_embedding_", "mask_token", "output_head.")
        ):
            continue
        if key.endswith(
            (
                "rope_embedding_layer.rotate",
                "_codebook.inited",
                "_codebook.cluster_size",
                "_codebook.embed_avg",
            )
        ):
            continue
        for source, target in (
            ("tokenizer.encoder.model.", "encoder."),
            (".conv.conv.", ".conv."),
            ("tokenizer.quantizer.vq.", "quantizer."),
            ("._codebook.embed", ".codebook"),
            ("criss_cross_transformer.layers.", "blocks."),
            (".ff.layer.0.", ".ff.0."),
            (".ff.layer.2.", ".ff.3."),
            ("_fourier_emb.B", "_freqs"),
        ):
            key = key.replace(source, target)
        weights[key] = value
    for key, buffer in model.named_buffers():
        if key.endswith("rope_embedding_layer.rotate"):
            freqs = weights[key.replace("rotate", "freqs")]
            angles = torch.outer(torch.arange(buffer.shape[0]).to(freqs), freqs)
            weights[key] = torch.view_as_real(
                torch.polar(torch.ones_like(angles), angles)
            )
    missing, extra = model.load_state_dict(weights, strict=False)
    if set(missing) != {"final_layer.weight", "final_layer.bias"} or extra:
        raise ValueError(f"Checkpoint mismatch: {missing=}, {extra=}")
    return weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("fif", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    raw = mne.io.read_raw_fif(args.fif, verbose=False).pick("meg")
    model = MEGXL(chs_info=raw.info["chs"], n_outputs=2, n_times=7500, sfreq=50)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    convert(state["state_dict"], model)
    model.final_layer = torch.nn.Identity()
    args.destination.mkdir()
    model.save_pretrained(args.destination)
