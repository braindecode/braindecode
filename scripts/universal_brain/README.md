---
base_model: facebook/universal-brain-base
library_name: braindecode
license: cc-by-nc-4.0
---

# Universal Brain Base in Braindecode

Each converted checkpoint contains one modality tokenizer, the shared twelve-layer transformer, and four registers from Meta’s Universal Brain Base. The config identifies the modality. The conversion renames weights and omits the other tokenizers. It checks every copied value against the original safetensors. For iEEG and fMRI it also stores the release’s DKT or fsLR anatomical tables. The encoder is saved without a task head.

With the Braindecode version containing UniversalBrainBase installed, load a converted directory using `UniversalBrainBase.from_pretrained(directory, n_outputs=2)`. The new head needs labeled data. Pass the release processor’s tensor dictionary to `model.encode(**inputs)` to extract patch and register features.

To convert the original Base release, run `python convert.py /path/to/model.safetensors meg ./meg` with the desired modality. iEEG and fMRI conversion also needs the authors’ NeuralTrain package and atlas resources. These are included as tensors in the resulting checkpoint.

The original Base revision is `13bd400448a5805f33934b1a6b75c422bdb9c5ce`. CPU patch and register outputs on reference inputs agreed with NeuralTrain to within 1e-5 for all five modalities. The weights are distributed under CC BY-NC 4.0. Credit Meta Platforms, Inc. and the authors of *Universal Brain Model*. Consult the original card for the training data, intended uses and limitations.

[Original checkpoint](https://huggingface.co/facebook/universal-brain-base/tree/13bd400448a5805f33934b1a6b75c422bdb9c5ce) · [Paper and reference implementation](https://github.com/facebookresearch/universal-brain)
