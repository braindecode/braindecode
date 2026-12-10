"""Convert a released Universal Brain tokenizer and transformer to Braindecode."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_model
from torch import Tensor

from braindecode.models import UniversalBrainModel

RELEASES = {
    "xtiny": (
        "7efc94d6b562e96b2ac4f0c1746153bc999e8488",
        "57b0999d1c163b94de88ecc70562335cf16bbb06eb00045925e2d22d3e54a304",
    ),
    "tiny": (
        "ff11aae548ba58e318f041e2aed581ee69f85383",
        "742cbbc2204b4439769296f3aa5e1081d295b8fcfd74ca369e690f3f6d9f100b",
    ),
    "small": (
        "06466d9424becca14997151837f888865ccfa0f7",
        "ad0119b9829333d20a0f6679ffac7dc887fb1924359e020f0d91031762672351",
    ),
    "base": (
        "dacd78fe5461a94a094c3fbba84858eff74de3a7",
        "43ff00ec3aa96ea2756def8be94512de01d24df99c53ed02903253e7ef3aad83",
    ),
}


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
    with safe_open(checkpoint, framework="pt") as release:
        width = release.get_slice("register_tokens").get_shape()[-1]
    size = {128: "xtiny", 192: "tiny", 384: "small", 768: "base"}[width]
    with open(checkpoint, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != RELEASES[size][1]:
            raise ValueError(f"Checkpoint differs from the pinned {size} release.")
    model = UniversalBrainModel(modality=modality, size=size, n_outputs=None)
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
            raise ValueError("Native encoder keys differ from the release mapping.")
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


def write_release(model, output: Path) -> None:
    """Write a headless safetensors release to a new directory."""
    output.mkdir(parents=True)
    save_model(model, output / "model.safetensors", metadata={"format": "pt"})
    (output / "config.json").write_text(json.dumps(model.get_config(), indent=2) + "\n")
    revision, digest = RELEASES[model.size]
    card = f"""---
base_model: facebook/universal-brain-{model.size}
library_name: braindecode
license: cc-by-nc-4.0
---

# Universal Brain Model ({model.size}, {model.modality})

This headless Braindecode checkpoint contains the {model.modality} tokenizer,
the shared {len(model.encoder.layers)}-layer transformer, and four register tokens.
The converter checks every copied tensor against Meta's release. iEEG and fMRI
also include the anatomical tables needed for inference.

Load with `UniversalBrainModel.from_pretrained(directory, n_outputs=2)` in Braindecode.
The classification head is initialized for your task. Use `model.encode(**inputs)`
for contextual patch and register tokens.

Original weights SHA-256: `{digest}`. Credit Banville et al. (2026),
*Universal Brain Model: A unified architecture to scale with human brain activity*.
The original weights and this conversion are licensed under CC BY-NC 4.0.

[Source weights](https://huggingface.co/facebook/universal-brain-{model.size}/tree/{revision}) · [Authors' repository](https://github.com/facebookresearch/universal-brain)
"""
    (output / "README.md").write_text(card)
    for name in ("convert.py", "LICENSE"):
        shutil.copyfile(Path(__file__).with_name(name), output / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("modality", choices=("eeg", "meg", "ieeg", "fnirs", "fmri"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = convert(args.checkpoint, args.modality)
    write_release(model, args.output)
