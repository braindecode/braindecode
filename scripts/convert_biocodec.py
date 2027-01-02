"""Convert the released BioCodec checkpoint to braindecode's BioCodec.

Usage: python scripts/convert_biocodec.py BIOCODEC.pt NEW_DIRECTORY
Load the result with BioCodec.from_pretrained(NEW_DIRECTORY).
Reference weights (MIT): klean2050/BioCodec-release@575bf6e biocodec_ckpt.pt.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from braindecode.models import BioCodec


def convert(state, model):
    """Rename the weights, values unchanged, checking every destination key."""
    weights = {}
    for key, value in state.items():
        # training state of the codebooks
        if key.endswith(("inited", "cluster_size", "embed_avg")):
            continue
        for source, target in (
            ("_orig_mod.", ""),
            ("encoder.model.", "encoder."),
            ("decoder.model.", "final_layer."),
            (".conv.conv.", ".conv."),
            (".convtr.convtr.", ".convtr."),
            ("quantizer.vq.", "quantizer."),
            ("._codebook.embed", ".codebook"),
        ):
            key = key.replace(source, target)
        weights[key] = value.clone()
    model.load_state_dict(weights, strict=True)
    return weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    model = BioCodec(sfreq=250)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    weights = convert(state["model_state_dict"], model)
    args.destination.mkdir()
    save_file(weights, args.destination / "model.safetensors")
    config = json.dumps(model.get_config(), indent=4)
    (args.destination / "config.json").write_text(config + "\n")
