# Reproducing Emotiv EEG-X on STEW and Crowdsourced

Braindecode reproduced the historical STEW classifier's **80.32%** from raw EEG.
On Crowdsourced, Emotiv's released transfer code reached **87.01% balanced
accuracy**, 0.12 percentage points above the paper. The largest drops in the
two datasets had different causes. On STEW the input filter and the electrode
positions mattered. On Crowdsourced the score changed by 30.60 points when
the same classifier was tested on different people. [Per-window STEW predictions][stew-rows]
· [Per-window Crowdsourced predictions][crowd-rows]

| Evaluation | Paper v2 balanced accuracy / AUROC (%) | CPU replay balanced accuracy / AUROC (%) | Correct / windows |
|---|---:|---:|---:|
| STEW, fine-tuned workload classifier | 80.32 ± 1.21 / 88.37 ± 1.43 | 80.3217 / 88.3793 | 4,294 / 5,346 |
| Crowdsourced, frozen TUAB encoder, epoch 100 used by the transfer script | 86.89 ± 1.28 / 93.51 ± 1.41 | 87.0073 / 94.9229 | 1,647 / 1,893 |
| Crowdsourced, same protocol with the epoch-49 TUAB checkpoint | same Table 3 entry | 87.0053 / 93.5387 | 1,647 / 1,893 |

Each replay is a **single run**. Table 2 evaluates an in-domain fine-tuned
classifier. Table 3 fits a linear classifier on features from a frozen encoder.
The authors report three runs in v2. The run-level scores and a checkpoint
identified with Table 3 are still needed to reproduce those means and their
uncertainty. [Paper v2, Tables 2 and 3][v2] · [Original transfer code][transfer]

## STEW

The archived confusion matrix was `[[1901, 772], [280, 2393]]`, with true
low/high workload in rows. The matching test participants were **5, 13, 20,
25, 27, 28, 38, 41 and 44** (one-based STEW IDs). They were recovered by matching
class counts, loss, AUROC and precision–recall area against the archive.
They also match a NumPy `RandomState(42)` shuffle of the sorted 48 IDs. This is
a reconstruction of a historical test set. The earlier EEG-X checkpoint and
the EEG2Rep checkpoint independently recovered their own logged matrices on
these same windows. [Archive log][stew-log] · [Subset search][stew-search]

Use 14 channels at 128 Hz, in µV, in the raw EPOC order
`AF3 F7 F3 FC5 T7 P7 O1 O2 P8 T8 FC6 F4 F8 AF4`. Apply the filter to
each **continuous recording**, then take 256-sample windows every 64 samples.
Each subject contributes 297 low and 297 high windows. Labels come from the
recording condition in the filename. The paper describes thresholding subjective
workload ratings above 4. [Raw reader][reader] · [Paper v2, appendix][v2-labels] · [Filter source][filter]
· [All paired counts][stew-search]

| Preparation, same nine participants and same weights | Balanced accuracy | Decisions changed from the archive replay |
|---|---:|---:|
| Public EEG2Rep / MONSTER waveforms | 61.09% | 1,558 |
| 0.5–45 Hz FIR on native recordings | 69.25% | 1,316 |
| Same FIR plus Emotiv's spatial reference | 78.73% | 595 |
| Emotiv filter with the spatial reference omitted | 68.39% | 1,206 |
| Emotiv filter with the high-pass omitted | 50.21% | 3,148 |
| Emotiv filter with an extra 1–40 Hz bandpass | 70.73% | 1,055 |
| Emotiv's published filter | **80.32%** | **0** |

The published filter clips successive differences to ±30 µV/sample, applies a
causal high-pass, then subtracts the mean of the middle eight electrode values
at each sample. The optional bandpass is disabled upstream. Both Braindecode's
`EEGClassifier` wrapping the archived module and NeuralBench agreed with the
original evaluator on all 5,346 decisions. NeuralBench was checked at batch
sizes 47 and 256. [Filter source][filter] · [Framework comparison][stew-frameworks]

**The checkpoint has an input outside its state dictionary.** All 194 entries
loaded strictly into the November 2025 model after mapping the attention
projection names. Its own 14 × 16 electrode table gave **64.57%**. Replacing
only that table with the October 2026 table recovered **80.3217%**, every class
decision and a maximum absolute logit error of 2.09 × 10⁻⁶. The constructor
reads positions from a CSV. Preserve the CSV row order and the native input
channel order separately. Sorting only the position rows into physical channel
order gave 59.26%. [Two-revision test][positions] · [Position constructor][position-source]

**Training from the available snapshot.** A ten-epoch refit reached 78.92%
using Emotiv's parameter groups and validation-loss selection. Restoring the
writer's seed-1234 window shuffle raised this to **79.72%**, 0.60 points below
the archived classifier. The seed-42 subject shuffle and the seed-1234 training
and window-order settings govern different permutations. On the baseline row
order, adding the classifier head to the optimizer gave 78.71%, and clearing
all model gradients gave 78.81%. The pretraining snapshot ends at epoch 192.
The historical training loop transitioned at epoch 200. The final optimizer
moments and RNG state are unavailable. The November four-term objective ran on
rebuilt ICA targets for one training batch. The October pretrainer uses a
different objective and fails on the archived configuration. [Refits and optimizer checks][training]

## Crowdsourced

The original transfer code fits scikit-learn's scaler and logistic regression
on the EEG2Rep training features. Its epoch-100 matrix was `[[778, 169],
[77, 869]]` for eyes closed/open. With its fitted scaler and coefficients,
NeuralBench reproduced all 1,893 decisions. Epoch 49 gave `[[814, 133],
[113, 833]]`. Its AUROC was closer to the paper even though both checkpoints
classified 1,647 windows correctly. [Original probe][transfer] · [NeuralBench replay][crowd-frameworks]

To isolate test membership, one readout was fitted on participants **0, 2, 3,
4, 5, 6, 7 and 8** and scored on both held-out groups. IDs refer to the MONSTER
catalog. EEG2Rep omits subject IDs, so recordings were identified using the
overlaps and waveforms, with independent channels confirming all 26 matches.
Each row below keeps one fitted classifier fixed across its two columns.
[Recording matches and fits][crowd-matched] · [Native EEG and eye-state markers][osf]

| Input to the frozen encoder | EEG2Rep test subjects 1, 12 | MONSTER bundled test subjects 9, 10, 11 |
|---|---:|---:|
| Public EEG2Rep waveforms | 86.58% | 55.99% |
| Raw recordings, November preparation as written | 86.38% | 53.42% |
| Raw recordings, rate corrected to 128 Hz and single-condition windows | 88.64% | 56.84% |
| Same windows with spatial referencing omitted during training and testing | 80.30% | 53.59% |

Correcting the one 256 Hz recording and removing windows that span a condition
transition recovered the published total of 12,296 windows. Their waveform
hashes still differed from EEG2Rep's. Across all 78 two-person holdouts,
refitting the probe on the remaining 11 each time, subjects 1 and 12 ranked
first on EEG2Rep. The median pair scored 64.72%. The mean of 13 individual
leave-one-subject-out balanced accuracies was 64.93%. [Native controls][native-crowd]
· [All holdouts and calibration][crowd-controls]

Subject 9's within-subject AUROC was 97.86% despite a shifted decision
threshold. Calibrating on the first 30 labelled seconds of each eye state
raised balanced accuracy on later windows from 61.42% to 92.03%. Subject 11
had weaker separation in both model scores (55.29% whole-recording AUROC) and
occipital alpha power (0.63 dB closed minus open). These checks help explain
why changing the filter alone left a large gap. [Participant controls][crowd-controls]

## Which model and reference results apply?

| | Released checkpoints tested (October 2026 code) | December 2026 code | Paper v2 |
|---|---|---|---|
| Encoder | 4 layers, width 16. A separate width-64 STEW run scored 74.41%. | 8 layers, width 64, 402,192 encoder parameters | 8 layers, width 64 |
| Tokenizer on 256 samples | 5 rectangular 128-sample spectral patches, hop 32 | 8 nonoverlapping 32-sample patches, summed raw and Hann-windowed spectral projections | 32 samples, overlap 8, concatenated projections |
| Channel positions | 2D table selected by channel count | 3D coordinates indexed by electrode ID, normalized using all 400 vocabulary positions | 2D sinusoidal encoding |

The four-layer weights are available in Emotiv's Git history. Matching trained
weights for the eight-layer model have yet to be identified. A small adapter
uses the December source with `EEGClassifier`. With shared random weights on
CPU, its features, logits, input gradients and parameter gradients matched
upstream at 32, 256, 512 and 1,280 samples. Component checks cover Braindecode's
`PatchTokenizer`, sinusoidal encoding, `MultiHeadAttention` and `FeedForwardBlock`.
Emotiv specifies research and academic use for its code and models. A native
port under Braindecode's license needs compatible terms. [Historical weights][weights]
· [December source and terms][december] · [Adapter and CPU tests][adapter-tests]

The manuscript sources also change dataset and training definitions. Table 2
keeps the same 56 mean/dispersion pairs across the seven shared methods while
the stated run count changes from five to three. Both manuscripts define binary
`Acc` as balanced accuracy. The historical logger calculates ordinary accuracy.
The two metrics coincide on the balanced STEW test set. [v1 source][v1-source]
· [v2 source][v2-source] · [Archived metric comparisons][other-results]

| Other comparison | What the historical checkpoints and controls establish |
|---|---|
| DREAMER | The logged 58.14% ordinary accuracy is 56.93% balanced. On the same 29,608 public MONSTER windows, changing arousal labels to valence moved balanced accuracy from 51.33% to 59.92%. The manuscript changes target between versions. |
| TUEV and TUAB | The TUEV archived matrix yields 91.15% ordinary and 89.45% balanced accuracy. Raw clinical evaluations require access to the Temple corpora. TUAB's in-domain paper result of 81.02% remains unverified here. |
| Kalunga | Table 3 changes from 57.17% in v1 to 32.97% in v2. The frozen historical encoder scored 32.81% on the December split. The highest score over 46 valid pairs and 130 triples in this protocol was 39.06%. |
| BCI IV-2a and PhysioNetMI | Global token averaging gave 25.43% and 28.14%. Averaging patches within each electrode gave 34.90% and 36.54% on the same trials. V2 reports 37.58% and 51.89%. The published PhysioNet count of 19,022 windows includes rest under the checked windowing rules. |

## Replay the two headline results

The following commands use Bash, Git and `uv` on Linux x86-64. Start at the
root of this Braindecode checkout. The work directory holds the externally
downloaded research assets. The script verifies the checkpoint and electrode
CSV hashes, all four confusion-matrix counts and the positive-class AUROC for
each dataset. [Replay script](replay.py)

```bash
runner="$PWD/docs/models/eegx-replication/replay.py"
work="$(mktemp -d)"
git init -q "$work/october"
git -C "$work/october" fetch --depth=1 https://github.com/Emotiv/EEG-X.git be72d06914aeeba846ac2b47e0ab102b25acd89c
git -C "$work/october" checkout -q --detach FETCH_HEAD
git -C "$work/october" fetch --depth=1 https://github.com/Emotiv/EEG-X.git 7d00629d9c1cc7652a669788c952ac1bd368c5b5
git -C "$work/october" worktree add --detach "$work/november" FETCH_HEAD
git clone -q --filter=blob:none --no-checkout https://github.com/g-a-varun/EEG-Mental-Workload-Analysis.git "$work/stew"
git -C "$work/stew" checkout -q --detach 429df416032c925c5a5f53d225677031b442d082
uvx --from gdown gdown 'https://drive.google.com/uc?id=1F1hJ1tIiUzJ3mMXI9XZAR0CD0hrKAkOI' -O "$work/crowd.npy"
```

STEW runs the October module through Braindecode. The November filter reads
continuous input in µV. Crowdsourced runs Emotiv's original `Linear_Prob` with
the PyTorch and scikit-learn versions used in the archived environment.

```bash
uv venv --python 3.12 "$work/bd"
uv pip install --python "$work/bd/bin/python" --index-url https://download.pytorch.org/whl/cpu \
    'torch==2.10.0' 'torchaudio==2.10.0'
uv pip install --python "$work/bd/bin/python" 'braindecode==2.1.0'

uv venv --python 3.9 "$work/legacy"
uv pip install --python "$work/legacy/bin/python" -f https://download.pytorch.org/whl/torch_stable.html \
    'torch==1.9.1+cpu' 'numpy==1.26.4' 'scipy==1.13.1' 'scikit-learn==1.5.2' \
    'pandas==1.4.2' 'linear-attention-transformer==0.19.1' 'local-attention==1.8.6'
(
    cd "$work/october"
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
    PYTHONPATH="$PWD:$work/november/datasets/data_preparation" \
        "$work/bd/bin/python" "$runner" stew "$work/stew/Dataset"
    PYTHONPATH="$PWD" "$work/legacy/bin/python" "$runner" crowdsourced "$work/crowd.npy"
)
```

The full experiment record includes the NeuralBench commands, filter and
position-table comparisons, fresh fine-tuning runs, and score files that can
be inspected without downloading any EEG. [Full reproduction and commands][evidence]

[v2]: https://arxiv.org/pdf/2511.08861v2#page=8
[v2-labels]: https://arxiv.org/pdf/2511.08861v2#page=22
[v1-source]: https://arxiv.org/src/2511.08861v1
[v2-source]: https://arxiv.org/src/2511.08861v2
[stew-log]: https://github.com/Emotiv/EEG-X/blob/be72d069/Results_for_Paper/in-domain/STEW/EEG-X/EEG-X%20(STEW).txt
[reader]: https://github.com/Emotiv/EEG-X/blob/be72d069/datasets/data_preparation/STEW.py
[filter]: https://github.com/Emotiv/EEG-X/blob/7d00629/datasets/data_preparation/filtering.py
[position-source]: https://github.com/Emotiv/EEG-X/blob/be72d069/Models/position_embedding.py
[transfer]: https://github.com/Emotiv/EEG-X/blob/be72d069/experiments/LinearProb.py
[weights]: https://github.com/Emotiv/EEG-X/tree/be72d069/Checkpoints
[december]: https://github.com/Emotiv/EEG-X/tree/435d5c89#license-and-use
[osf]: https://osf.io/9bvgh/
[evidence]: https://github.com/bruAristimunha/braindecode/blob/094820ed9f1465f8dde857fcc6a6e932fcf2576d/benchmarks/eegx/README.md
[stew-rows]: https://github.com/bruAristimunha/braindecode/blob/094820ed9f1465f8dde857fcc6a6e932fcf2576d/benchmarks/eegx/release/stew-checkpoint-replay.csv
[crowd-rows]: https://github.com/bruAristimunha/braindecode/blob/094820ed9f1465f8dde857fcc6a6e932fcf2576d/benchmarks/eegx/release/crowd-original-fit.csv
[stew-search]: https://github.com/bruAristimunha/braindecode/blob/094820ed9f1465f8dde857fcc6a6e932fcf2576d/benchmarks/eegx/release/stew-archive-search.json
[stew-frameworks]: https://github.com/bruAristimunha/braindecode/blob/094820ed9f1465f8dde857fcc6a6e932fcf2576d/benchmarks/eegx/release/stew-seed42-neuralbench.json
[positions]: https://github.com/bruAristimunha/braindecode/blob/094820ed9f1465f8dde857fcc6a6e932fcf2576d/benchmarks/eegx/release/stew-pretraining-source-november.json
[training]: https://github.com/bruAristimunha/braindecode/blob/094820ed9f1465f8dde857fcc6a6e932fcf2576d/benchmarks/eegx/README.md#replaying-fine-tuning
[crowd-frameworks]: https://github.com/bruAristimunha/braindecode/blob/094820ed9f1465f8dde857fcc6a6e932fcf2576d/benchmarks/eegx/release/crowd-neuralbench-original-readout.json
[crowd-matched]: https://github.com/bruAristimunha/braindecode/blob/094820ed9f1465f8dde857fcc6a6e932fcf2576d/benchmarks/eegx/release/crowd-matched.json
[native-crowd]: https://github.com/bruAristimunha/braindecode/blob/094820ed9f1465f8dde857fcc6a6e932fcf2576d/benchmarks/eegx/release/crowd-rate-pure.json
[crowd-controls]: https://github.com/bruAristimunha/braindecode/blob/094820ed9f1465f8dde857fcc6a6e932fcf2576d/benchmarks/eegx/release/crowd-mechanisms.json
[adapter-tests]: https://github.com/bruAristimunha/braindecode/blob/094820ed9f1465f8dde857fcc6a6e932fcf2576d/benchmarks/eegx/test_adapter.py
[other-results]: https://github.com/bruAristimunha/braindecode/blob/094820ed9f1465f8dde857fcc6a6e932fcf2576d/benchmarks/eegx/README.md#reference-results
