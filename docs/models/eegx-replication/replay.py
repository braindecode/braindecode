"""Replay the two historical EEG-X classifiers on CPU. See README.md for the revisions."""

import argparse
import hashlib
import json
import runpy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score


def check_file(path, expected):
    """Check the published file before opening a checkpoint or pickled dataset."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")


def stew(raw_dir):
    """Run the archived STEW model through Braindecode on the recovered test subjects."""
    from filtering import emotiv_clean
    from Models.EEG_X import EEG_X

    from braindecode import EEGClassifier

    run = Path("Results_for_Paper/in-domain/STEW/EEG-X")
    weights = run / "checkpoints/model_best.pth"
    check_file(
        weights, "a563691c752cea8a82d48e4353a6a1e1913c64d064f7d254a1b13e6d5f5b081f"
    )
    config = json.loads((run / "configuration.json").read_text())
    config.update(device="cpu", num_labels=2, Data_shape=[2, 14, 256])
    # The original constructor sends its CSV-derived position tables to CUDA.
    with patch.object(torch.Tensor, "cuda", torch.Tensor.cpu):
        model = EEG_X(config)
    model.load_state_dict(
        torch.load(weights, map_location="cpu", weights_only=True)["state_dict"],
        strict=True,
    )
    clf = EEGClassifier(
        model, classes=[0, 1], batch_size=47, device="cpu", train_split=None, verbose=0
    ).initialize()

    reader = runpy.run_path("datasets/data_preparation/STEW.py")["STEW"]
    signals, conditions, subjects = reader(raw_dir)
    windows, labels = [], []
    for i in sorted(range(len(subjects)), key=lambda i: (subjects[i], conditions[i])):
        if subjects[i] in {5, 13, 20, 25, 27, 28, 38, 41, 44}:
            continuous = emotiv_clean(signals[i])
            frames = np.lib.stride_tricks.sliding_window_view(continuous, 256, axis=0)[
                ::64
            ]
            windows.append(frames.astype(np.float32))
            labels.append(np.full(len(frames), conditions[i]))
    probability = clf.predict_proba(np.concatenate(windows))
    return np.concatenate(labels), probability.argmax(1), probability[:, 1]


def cpu_to(original):
    """Redirect the archived transfer script's positional CUDA device argument."""

    def to_cpu(obj, *args, **kwargs):
        if args and isinstance(args[0], str) and args[0] == "cuda":
            args = ("cpu", *args[1:])
        return original(obj, *args, **kwargs)

    return to_cpu


def crowdsourced(bundle):
    """Run the authors' transfer entry point and capture its labels and predictions."""
    from experiments import LinearProb

    check_file(
        Path("Checkpoints/TUAB/TUAB_Axon.pth"),
        "48b3bd9821267fbb607f59c53d069f2c2075be72eebd6fe7dbb43f7c6994abf2",
    )
    check_file(
        bundle, "fb9e5a4bb12a5de6cf676e41ee01b6c598056bdde8d378a4c559cb0e2dd34155"
    )
    data = np.load(bundle, allow_pickle=True).item()
    with (
        patch.object(torch.Tensor, "cuda", torch.Tensor.cpu),
        patch.object(torch.Tensor, "to", cpu_to(torch.Tensor.to)),
        patch.object(torch.nn.Module, "to", cpu_to(torch.nn.Module.to)),
        patch.object(LinearProb, "confusion_matrix", wraps=confusion_matrix) as matrix,
        patch.object(LinearProb, "roc_auc_score", wraps=roc_auc_score) as auc,
    ):
        LinearProb.Linear_Prob(data)
    y, prediction = matrix.call_args.args
    auc_y, probability = auc.call_args.args
    np.testing.assert_array_equal(y, auc_y)
    return y, prediction, probability


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["stew", "crowdsourced"])
    parser.add_argument(
        "data", type=Path, help="Raw STEW directory or EEG2Rep Crowdsourced .npy file"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(1234)
    check_file(
        Path("notebooks/electrode_positions.csv"),
        "8363033950977173cc43ccba72f81188433651bb6433e0bee8048d7b10bd0376",
    )
    if args.task == "stew":
        y, decision, p = stew(args.data)
        expected = [[1901, 772], [280, 2393]]
        expected_auroc = 0.8837934568699004
    else:
        y, decision, p = crowdsourced(args.data)
        expected = [[778, 169], [77, 869]]
        expected_auroc = 0.9492287874694987
    matrix = confusion_matrix(y, decision, labels=[0, 1])
    np.testing.assert_array_equal(matrix, expected)
    auroc = roc_auc_score(y, p)
    np.testing.assert_allclose(auroc, expected_auroc, atol=2e-6, rtol=0)
    print(f"{len(y)} windows, confusion matrix {matrix.tolist()}")
    print(f"Balanced accuracy {balanced_accuracy_score(y, decision):.4%}")
    print(f"AUROC {auroc:.4%}")
