# Convert a Universal Brain Model release

The published XTiny, Tiny, Small and Base architectures each have a shared transformer and five modality-specific tokenizers. This converter writes a native Braindecode checkpoint for one combination. It validates the source safetensors SHA-256, copies the shared encoder and the selected tokenizer, and checks every copied tensor exactly. The iEEG and fMRI releases also store the anatomical buffers from the reference implementation.

Run the converter from a checkout of this PR with Braindecode installed. Download the original safetensors at the size's pinned revision in `RELEASES`. For iEEG or fMRI conversion install the authors' processor and its atlas resources. The native checkpoints include those resources for inference.

```bash
python scripts/universal_brain/convert.py /path/to/model.safetensors eeg ./converted-eeg
```

The output directory contains the headless weights, architecture config, model card, converter and CC BY-NC 4.0 license. Load it with `UniversalBrainModel.from_pretrained("./converted-eeg")`. The tutorials link a verified native Hub revision for each size and modality.

[Banville et al., Universal Brain Model (2026)](https://github.com/facebookresearch/universal-brain/tree/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed)
