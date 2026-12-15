"""Tests for metadata-grouped batches in a PyTorch DataLoader."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from braindecode.samplers import GroupedBatchSampler


def test_grouped_batch_sampler_dataloader():
    groups = pd.Series(["small", "large", "skip"] * 13, index=range(100, 139))
    sizes = {"large": np.int64(3), "small": 6}
    windows = [torch.zeros(6 if group == "small" else 19, 2) for group in groups]
    sampler = GroupedBatchSampler(groups, sizes)
    batches = list(sampler)
    assert len(sampler) == len(batches) == 6
    used = [i for batch in batches for i in batch]
    assert len(set(used)) == len(used) == 24
    assert all(groups.iloc[i] != "skip" for i in used)
    loader = DataLoader(windows, batch_sampler=sampler)
    assert sorted(tuple(x.shape) for x in loader) == [(3, 19, 2)] * 4 + [(6, 6, 2)] * 2


def test_grouped_batch_sampler_epoch_and_ranks():
    groups = torch.tensor([19, 64] * 18)
    sizes = {19: 4, 64: 6}  # seven complete batches, six shared between two ranks

    def batches(seed, epoch, num_replicas=1, rank=0):
        sampler = GroupedBatchSampler(
            groups, sizes, seed=seed, num_replicas=num_replicas, rank=rank
        )
        sampler.set_epoch(epoch)
        result = list(sampler)
        assert len(sampler) == len(result) == 7 // num_replicas
        return result

    global_batches = batches(42, 3)
    assert global_batches != batches(43, 3)
    next_epoch = batches(42, 4)
    assert [len(b) for b in global_batches] != [len(b) for b in next_epoch]
    assert {frozenset(b) for b in global_batches} != {frozenset(b) for b in next_epoch}
    for rank in (0, 1):
        assert batches(42, 3, 2, rank) == global_batches[rank:6:2]

    sampler = GroupedBatchSampler(groups, sizes, seed=42)
    for epoch in (3, 4, 3):
        sampler.set_epoch(epoch)
        assert list(sampler) == batches(42, epoch)


@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_grouped_batch_sampler_invalid_size(size):
    with pytest.raises(ValueError, match="batch_sizes"):
        GroupedBatchSampler(["a"], {"a": size})


@pytest.mark.parametrize("replicas, rank", [(0, 0), (2, -1), (2, 2)])
def test_grouped_batch_sampler_invalid_rank(replicas, rank):
    with pytest.raises(ValueError):
        GroupedBatchSampler([], {}, num_replicas=replicas, rank=rank)


@pytest.mark.parametrize(
    "groups, sizes, replicas",
    [([], {}, 1), ([1], {2: 1}, 1), ([1], {1: 2}, 1), ([1], {1: 1}, 2)],
)
def test_grouped_batch_sampler_empty(groups, sizes, replicas):
    sampler = GroupedBatchSampler(groups, sizes, num_replicas=replicas)
    assert len(sampler) == 0
    assert list(sampler) == []
