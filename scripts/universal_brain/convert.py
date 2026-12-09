"""Convert one tokenizer and the shared Base transformer to Braindecode names."""

import argparse
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor

from braindecode.models import UniversalBrainBase


def _release_atlas(modality: str) -> dict[str, Tensor]:
    """Build static anatomical tables using the release's atlas definitions."""
    if modality == "fmri":
        from neuraltrain.pretrain.device_patching import FsLRPatches

        atlas = FsLRPatches(dim=1, grid="glasser", subcortex=True)
        return {
            "indices": atlas.patch_indices(91282),
            "centroids": atlas.patch_centroids(),
        }
    from neuraltrain.pretrain.device_pos_embedding import DKT_ATLAS, dkt_centroids

    coords = dkt_centroids()
    return {
        "region_centroids": torch.tensor(
            [coords.get(label, [float("nan")] * 3) for label in DKT_ATLAS]
        )
        * 4.348
        / 1000
    }


def convert(checkpoint, modality, atlas=None):
    """Build a headless native checkpoint and verify every copied tensor."""
    model = UniversalBrainBase(modality=modality, n_outputs=None)
    if modality in ("ieeg", "fmri"):
        model.set_atlas(_release_atlas(modality) if atlas is None else atlas)

    tokenizer = f"tokenizers.{modality}."
    space = tokenizer + "encoder_pos_embeds.space."
    pos = space + "positions." if modality in ("ieeg", "fnirs", "meg") else space
    names = {
        "frequencies": pos + "frequencies",
        "unknown": pos + "unknown",
        "omega": tokenizer + "encoder_pos_embeds.time.omega",
        "modality": tokenizer + "encoder_modality_embed",
        "register_tokens": "register_tokens",
        "norm.weight": "encoder.norm.weight",
    }
    if modality == "meg":
        names["sensor_proj.weight"] = space + "sensor_proj.weight"
    elif modality in ("ieeg", "fnirs"):
        for name in ("region_embed.weight", "type_embed.weight"):
            names[name] = space + name
    for key in model.encoder.patch_projection.state_dict():
        names["patch_projection." + key] = tokenizer + "input_proj.module." + key
    projections = {
        "0.fn.0": "attention_norm",
        "0.fn.1.queries": "attention.wq",
        "0.fn.1.keys": "attention.wk",
        "0.fn.1.values": "attention.wv",
        "0.fn.1.projection": "attention.wo",
        "1.fn.0": "ffn_norm",
        "1.fn.1.fc_gate": "feed_forward.w1",
        "1.fn.1.fc2": "feed_forward.w2",
        "1.fn.1.fc1": "feed_forward.w3",
    }
    for i in range(len(model.encoder.layers)):
        for target, source in projections.items():
            names[f"layers.{i}.{target}.weight"] = f"encoder.layers.{i}.{source}.weight"
    with safe_open(checkpoint, framework="pt") as release:
        state = model.state_dict()
        buffers = {
            "encoder." + k
            for k in ("indices", "centroids", "region_centroids", "atlas_ready")
        }
        if set(state) - buffers != {"encoder." + k for k in names}:
            raise ValueError("Native encoder keys differ from the Base mapping.")
        for key, source in names.items():
            state["encoder." + key] = release.get_tensor(source)
        model.load_state_dict(state, strict=True)
        for key, source in names.items():
            torch.testing.assert_close(
                model.state_dict()["encoder." + key],
                release.get_tensor(source),
                rtol=0,
                atol=0,
            )
    return model.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("modality", choices=("eeg", "meg", "ieeg", "fnirs", "fmri"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = convert(args.checkpoint, args.modality)
    model.save_pretrained(args.output)
    (args.output / "pytorch_model.bin").unlink(missing_ok=True)
    for name in ("README.md", "convert.py", "LICENSE"):
        shutil.copyfile(Path(__file__).with_name(name), args.output / name)
