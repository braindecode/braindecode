"""Convert a local Emotiv EEG-X checkpoint from revision be72d069 to Braindecode.

Example: python -m scripts.convert_eegx /path/to/EEG-X stew /tmp/eegx-stew
Load the resulting directory with EEGX.from_pretrained("/tmp/eegx-stew").
For the frozen TUAB encoder on Crowdsourced, use "tuab" and "--montage epoc".
Emotiv's terms apply to the weights.
"""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from braindecode.functional import sinusoidal_positional_encoding
from braindecode.models import EEGX

# SHA-256 of the original archives at be72d069, before deserializing them.
_DIGESTS = {
    "stew": "a563691c752cea8a82d48e4353a6a1e1913c64d064f7d254a1b13e6d5f5b081f",
    "dreamer": "15a7e740a0ffb292824d1db58254ef23a80129b77f31b765d24bf8d2e0233de0",
    "tuev": "00265fbcc9162a4f3a399da45750321ed7dd71298a8e901c3527bdf6b8140962",
    "tuab": "48b3bd9821267fbb607f59c53d069f2c2075be72eebd6fe7dbb43f7c6994abf2",
}


def parameter_names(n_layers, classifier):
    """Yield (original, native) parameter names for the downstream network."""
    modules = {
        "InputEmbedding.patch_embedding.projection": "patch_projection",
        "Norm": "patch_norm",
        "Norm2": "position_norm",
    }
    if classifier:
        modules["predict_head"] = "final_layer"
    for i in range(n_layers):
        src = f"contex_encoder.TRMs.{i}."
        dst = f"encoder.{i}."
        for j, proj in enumerate(("queries", "keys", "values")):
            modules[src + f"attn.linear_layers.{j}"] = (
                dst + "attention.module.0." + proj
            )
        modules[src + "attn.output_linear"] = dst + "attention.module.0.projection"
        modules[src + "ffn.linear1"] = dst + "feed_forward.module.0.0"
        modules[src + "ffn.linear2"] = dst + "feed_forward.module.0.3"
        for skip, branch in (
            ("skipconnect1", "attention"),
            ("skipconnect2", "feed_forward"),
        ):
            modules[src + skip + ".norm"] = dst + branch + ".layernorm"
            yield src + skip + ".a", dst + branch + ".module.1.weight"
    for original, native in modules.items():
        for suffix in (".weight", ".bias"):
            yield original + suffix, native + suffix


def convert(checkout, task, montage=None):
    """Load every trainable encoder tensor and, for a fine-tuned model, its head."""
    if task == "tuab":
        path = checkout / "Checkpoints/TUAB/TUAB_Axon.pth"
        montage = montage or "tuh"
    else:
        native = "tuh" if task == "tuev" else "epoc"
        if montage not in (None, native):
            raise ValueError(
                f"The {task} classifier was fitted on the {native} montage."
            )
        path = (
            checkout
            / "Results_for_Paper/in-domain"
            / task.upper()
            / "EEG-X/checkpoints/model_best.pth"
        )
        montage = native
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != _DIGESTS[task]:
            raise ValueError(f"Unexpected SHA-256 for {path}")
        stream.seek(0)
        original = torch.load(stream, map_location="cpu", weights_only=True)[
            "state_dict"
        ]
    pe = original["PositionalEncoding.pe"][0]
    torch.testing.assert_close(
        pe, sinusoidal_positional_encoding(*pe.shape), rtol=0, atol=2e-7
    )
    model = EEGX(
        n_outputs=None if task == "tuab" else original["predict_head.bias"].numel(),
        n_times=pe.size(0),
        sfreq=128,
        montage=montage,
    )
    state = {
        new: original[old]
        for old, new in parameter_names(len(model.encoder), task != "tuab")
    }
    # The source computed this buffer from an external CSV at construction.
    state["spatial_encoding"] = model.spatial_encoding
    model.load_state_dict(state, strict=True)
    return model.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("task", choices=_DIGESTS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--montage", choices=("epoc", "tuh", "bci"))
    args = parser.parse_args()
    model = convert(args.checkout, args.task, args.montage)
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        folder = Path(tmp)
        model.save_pretrained(folder)
        if not (folder / "model.safetensors").is_file():
            raise RuntimeError("Conversion requires safetensors.")
        (folder / "pytorch_model.bin").unlink()
        (folder / "README.md").write_text(
            f"""---
license: other
license_name: emotiv-research-and-academic-use
license_link: https://github.com/Emotiv/EEG-X/tree/435d5c89#license-and-use
---

# EEG-X {args.task.upper()}

Braindecode conversion of the four-layer EEG-X {args.task.upper()} checkpoint
from [Emotiv](https://github.com/Emotiv/EEG-X/tree/be72d069).
The downstream parameters retain their original values. The spatial calibration
is included. See [Mohammadi Foumani et al.](https://arxiv.org/abs/2511.08861).

Emotiv specifies research and academic use for the original weights.
Commercial or business use requires prior authorization from the rights holders.
""",
            encoding="utf-8",
        )
        folder.rename(args.output)
