# Authors: Cédric Rommel <cedric.rommel@inria.fr>
#          Alexandre Gramfort <alexandre.gramfort@inria.fr>
#          Bruno Aristimunha <b.aristimunha@gmail.com>
#          Martin Wimpff <martin.wimpff@iss.uni-stuttgart.de>
#          Valentin Iovene <val@too.gy>
#          Sarthak Tayal <sarthaktayal2@gmail.com>
# License: BSD (3-clause)

from collections.abc import Iterator, Sequence
from numbers import Real
from typing import TYPE_CHECKING, Any, Callable, TypeGuard, Union

import numpy as np
import torch
from sklearn.utils import check_random_state
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, get_worker_info
from torch.utils.data._utils.collate import default_collate

from braindecode._validation import validate_ranges

from .functional import identity

Batch = list[tuple[torch.Tensor, int, Any]]
Output = Union[
    # just outputting X
    torch.Tensor,
    # outputting (X, y) where y can be a tensor or tuple of tensors
    tuple[torch.Tensor, Union[torch.Tensor, tuple[torch.Tensor, ...]]],
]
# (X, y, *args, **kwargs) -> (X', y') where y' can be a tensor or a tuple of tensors
Operation = Callable[
    ...,
    tuple[torch.Tensor, Union[torch.Tensor, tuple[torch.Tensor, ...]]],
]


class Transform(torch.nn.Module):
    """Basic transform class used for implementing data augmentation.

    operations.

    Parameters
    ----------
    probability : float, optional
        Float between 0 and 1 defining the uniform probability of applying the
        operation. Set to 1.0 by default (e.g always apply the operation).
    random_state : int, optional
        Seed to be used to instantiate numpy random number generator instance.
        Used to decide whether or not to transform given the probability
        argument. Defaults to None.

    Attributes
    ----------
    operation : callable
        A function taking arrays X, y (inputs and targets resp.) and
        other required arguments, and returning the transformed X and y.
        Set by each subclass.
    """

    if TYPE_CHECKING:

        def operation(
            self, *args: Any, **kwargs: Any
        ) -> tuple[Tensor, Tensor | tuple[Tensor, ...]]: ...
    else:
        operation: Operation
    signal_only = False
    _param_attrs: tuple[str, ...] = ()
    _pass_random_state: bool = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "__init__" in cls.__dict__:
            setattr(cls, "__init__", validate_ranges(cls.__init__))

    def __init__(
        self,
        probability: float = 1.0,
        random_state: np.random.RandomState | int | None = None,
    ) -> None:
        super().__init__()
        if self.forward.__func__ is Transform.forward:
            assert callable(self.operation), "operation should be a ``callable``. "

        assert isinstance(probability, Real), (
            f"probability should be a ``real``. Got {type(probability)}."
        )
        assert probability <= 1.0 and probability >= 0.0, (
            "probability should be between 0 and 1."
        )
        self._probability = probability
        self.rng = check_random_state(random_state)

    def get_augmentation_params(self, *batch: Any) -> dict[str, Any]:
        params = {name: getattr(self, name) for name in self._param_attrs}
        if self._pass_random_state:
            params["random_state"] = self.rng
        return params

    def forward(
        self, X: Tensor, y: Union[Tensor, tuple[Tensor, ...], list[Tensor], None] = None
    ) -> Output:
        """General forward pass for an augmentation transform.

        Parameters
        ----------
        X : torch.Tensor
            EEG input example or batch.
        y : torch.Tensor | tuple of torch.Tensor | None
            EEG labels for the example or batch. Transforms that operate
            independently of the labels can set ``signal_only = True`` to
            accept the ``(y_a, y_b, lam)`` target from Mixup or CutMix.

        Returns
        -------
        torch.Tensor
            Transformed inputs, always float32.
        torch.Tensor, optional
            Transformed labels. Only returned when y is not None.
        """
        X = torch.as_tensor(X).float()
        mixed_target = None
        if _is_mixed_target(y):
            if not self.signal_only:
                raise ValueError(
                    f"{type(self).__name__} requires a single target tensor. "
                    "Apply label-dependent transforms before Mixup or CutMix, "
                    "or set ``signal_only = True`` on transforms that leave the "
                    "target unchanged."
                )
            mixed_target = tuple(part.to(X.device) for part in y)
            y = None

        out_X = X.clone()
        # check if input has a batch dimension
        if len(out_X.shape) < 3:
            out_X = out_X[None, ...]

        if y is not None:
            out_y = torch.as_tensor(y, device=out_X.device).clone()
            if len(out_y.shape) == 0:
                out_y = out_y.reshape(1)
        else:
            out_y = torch.zeros(out_X.shape[0], device=out_X.device)

        # Samples a mask setting for each example whether they should stay
        # unchanged or not
        mask = self._get_mask(out_X.shape[0], out_X.device)
        num_valid = mask.sum().long()

        if num_valid == out_X.shape[0]:
            # Fast path: every sample is augmented (e.g. ``probability=1.0``,
            # the common case). Operate on the whole batch and skip the boolean
            # gather/scatter (``out_X[mask]`` then ``out_X[mask] = ...``), which
            # would otherwise copy the batch twice.
            out_X, out_y = self.operation(
                out_X, out_y, **self.get_augmentation_params(out_X, out_y)
            )
        elif num_valid > 0:
            # Uses the mask to define the output
            out_X[mask, ...], tr_y = self.operation(
                out_X[mask, ...],
                out_y[mask],
                **self.get_augmentation_params(out_X[mask, ...], out_y[mask]),
            )
            # Apply the operation defining the Transform to the whole batch
            if isinstance(tr_y, tuple):
                out_y = tuple(tmp_y[mask] for tmp_y in tr_y)
            else:
                out_y[mask] = tr_y

        # potentially remove empty batch dimension again
        out_X = out_X.reshape_as(X)
        if mixed_target is not None:
            return out_X, mixed_target
        if y is not None:
            return out_X, out_y
        else:
            return out_X

    def _get_mask(self, batch_size, device) -> torch.Tensor:
        """Samples whether to apply operation or not over the whole batch."""
        return torch.as_tensor(self.probability > self.rng.uniform(size=batch_size)).to(
            device
        )

    @property
    def probability(self) -> float:
        return self._probability


class _SignalTransform(Transform):
    """Augment the signal without consulting or changing its target."""

    signal_only = True


class IdentityTransform(_SignalTransform):
    """Identity transform.

    Transform that does not change the input.
    """

    operation = staticmethod(identity)  # type: ignore[assignment]
    # https://github.com/python/mypy/issues/4574


class Compose(Transform):
    """Transform composition.

    Callable class allowing to cast a sequence of Transform objects into a
    single one.

    Parameters
    ----------
    transforms : list
        Sequence of Transforms to be composed. Signal-only transforms may
        follow Mixup or CutMix. Apply transforms that use or change labels
        before mixing.
    """

    def __init__(self, transforms: Sequence[Callable]) -> None:
        self.transforms = transforms
        super().__init__()

    def forward(
        self,
        X: torch.Tensor,
        y: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        # like Transform.forward, return only X when no target is given (each
        # transform then returns a single tensor, not an (X, y) pair)
        if y is None:
            for transform in self.transforms:
                X = transform(X)
            return X
        for transform in self.transforms:
            X, y = transform(X, y)
        return X, y


def _is_mixed_target(y: object) -> TypeGuard[tuple[Tensor, ...] | list[Tensor]]:
    return (
        isinstance(y, (tuple, list))
        and len(y) == 3
        and all(isinstance(part, Tensor) and part.ndim > 0 for part in y)
    )


def _as_mixed_target(y, lam_dtype):
    # an untouched target is the same as being mixed with itself with lam of one
    if _is_mixed_target(y):
        return tuple(y)
    lam = torch.ones(y.shape[0], device=y.device, dtype=lam_dtype)
    return y, y, lam


def _transform_rngs(transform):
    """Return the ``RandomState`` objects of a transform, in a fixed order.

    Walks the transform, its submodules and the ``transforms`` of a
    :class:`Compose`, and lists each ``rng`` once (pooled transforms of
    :class:`braindecode.augmentation.TrivialAugment` share theirs). The global
    numpy generator, used with ``random_state=None``, is included: a spawned
    worker receives a pickled copy of it, which torch does not reseed.
    """
    rngs, seen, stack = [], set(), [transform]
    while stack:
        tr = stack.pop(0)
        if id(tr) in seen:
            continue
        seen.add(id(tr))
        # Compose forwards to its children without using its inherited RNG.
        rng = None if type(tr) is Compose else getattr(tr, "rng", None)
        if isinstance(rng, np.random.RandomState) and id(rng) not in seen:
            seen.add(id(rng))
            rngs.append(rng)
        children = list(getattr(tr, "transforms", None) or [])
        if isinstance(tr, nn.Module):
            children += list(tr.children())
        stack.extend(children)
    return rngs


def _assert_stackable(items, name):
    # Fixed expansion concatenates the clean originals with the transformed
    # copies, so every copy must keep the original's shape except along the
    # batch dimension. A transform that reshapes X or y (e.g. one returning
    # class distributions instead of class indices) would otherwise fail deep
    # inside torch.cat with a bare dimension-mismatch RuntimeError.
    reference = items[0]
    for item in items[1:]:
        pairs = (
            zip(reference, item)
            if isinstance(reference, (tuple, list))
            else [(reference, item)]
        )
        for ref_part, part in pairs:
            if part.dim() != ref_part.dim() or part.shape[1:] != ref_part.shape[1:]:
                raise ValueError(
                    f"The transform returned {name} with shape "
                    f"{tuple(part.shape)} instead of {tuple(ref_part.shape)}: "
                    f"the fixed-expansion mode (n_augmentation > 0) keeps the "
                    f"clean originals and concatenates the transformed "
                    f"copies, so it cannot accommodate a transform that "
                    f"changes the shape of {name}. Use n_augmentation = 0 "
                    f"(in-place augmentation) instead."
                )


class _AugmentationCollate:
    """Collate that applies a transform to each batch, with optional expansion.

    A picklable callable (so it works with ``num_workers > 0``, unlike a
    closure) that collates the batch once and then either augments it in place
    or grows it.

    Parameters
    ----------
    transform : Transform
        Transform applied to the collated ``(X, y)``.
    device : str | torch.device | None, optional
        Device the batch is moved to before transforming. Defaults to None.
    n_augmentation : int, optional
        ``0`` (default) applies the transform in place (batch size unchanged).
        ``> 0`` keeps the clean originals and appends ``n_augmentation``
        independently transformed copies, returning ``(X, y)`` of
        ``(1 + n_augmentation)`` times the original size. When the transform
        mixes targets, as :class:`braindecode.augmentation.Mixup` does, ``y``
        stays the ``(y_a, y_b, lam)`` triple and the clean originals get a
        mixing coefficient of one. In this mode a transform that changes the
        shape of ``X`` or ``y`` is rejected with a clear
        :class:`ValueError`, as its copies cannot be concatenated with the
        clean originals.
    """

    def __init__(self, transform, device=None, n_augmentation=0):
        self.transform = transform
        self.device = device
        self.n_augmentation = n_augmentation
        self.worker_seeds = None
        self._worker_rngs_seeded = False

    def draw_worker_seeds(self):
        """Draw, from each generator of the transform, a seed for the workers.

        Called in the main process when a multi-process iteration starts. A
        worker receives a copy of the transform whose generators are in the
        state of the main process; without a new seed, every worker, and every
        epoch, would draw the same augmentations.
        """
        self.worker_seeds = [
            int(rng.randint(2**31)) for rng in _transform_rngs(self.transform)
        ]

    def _seed_worker_rngs(self):
        if self._worker_rngs_seeded or self.worker_seeds is None:
            return
        worker_info = get_worker_info()
        if worker_info is None:
            return
        self._worker_rngs_seeded = True
        rngs = _transform_rngs(self.transform)
        for rng, seed in zip(rngs, self.worker_seeds):
            rng.seed(np.random.SeedSequence([seed, worker_info.id]).generate_state(1))

    def __call__(self, batch):
        self._seed_worker_rngs()
        collated = default_collate(batch)
        X, y = collated[:2]
        if self.device is not None:
            X = X.to(self.device)
            y = y.to(self.device)
        if self.n_augmentation == 0:
            return (*self.transform(X, y), *collated[2:])
        # Fixed expansion: keep the clean originals, then append
        # ``n_augmentation`` independently transformed copies.
        xs, ys = [X], [y]
        for _ in range(self.n_augmentation):
            aug_X, aug_y = self.transform(X, y)
            xs.append(aug_X)
            ys.append(aug_y)
        mixed_ys = [aug_y for aug_y in ys if _is_mixed_target(aug_y)]
        _assert_stackable(xs, "X")
        if mixed_ys:
            # a target-mixing transform such as Mixup returns (y_a, y_b, lam),
            # so the parts are concatenated one by one and the untouched copies
            # are given a mixing coefficient of one
            lam_dtype = mixed_ys[0][2].dtype
            ys = [_as_mixed_target(aug_y, lam_dtype) for aug_y in ys]
            _assert_stackable(ys, "y")
            return torch.cat(xs), tuple(torch.cat(part) for part in zip(*ys))
        _assert_stackable(ys, "y")
        return torch.cat(xs), torch.cat(ys)


class AugmentedDataLoader(DataLoader):
    """A base dataloader class customized to applying augmentation Transforms.

    Parameters
    ----------
    dataset : RecordDataset
        The dataset containing the signals.
    transforms : list | Transform, optional
        Transform or sequence of Transform to be applied to each batch. The signals
        come out as float32, also without a transform.
    device : str | torch.device | None, optional
        Device on which to transform the data. Defaults to None.
    n_augmentation : int, optional
        Number of augmented copies to append to each batch (fixed expansion).
        When ``0`` (default) the transforms are applied in place and the batch
        keeps its size (stochastic-per-epoch augmentation, backwards-compatible).
        When ``> 0`` each batch becomes ``(1 + n_augmentation)`` times larger:
        the clean originals are kept and ``n_augmentation`` independently
        transformed copies are appended. This expresses augmentations defined as
        a fixed set-expansion (e.g. the EEG-Inception MI 6x training set,
        ``n_augmentation=5``). In this mode batches are returned as ``(X, y)``
        and transforms that change the shape of ``X`` or ``y`` are rejected
        with a :class:`ValueError`, as their copies cannot be concatenated
        with the clean originals.
    **kwargs : dict, optional
        keyword arguments to pass to standard DataLoader class.
    """

    def __init__(
        self,
        dataset: Dataset,
        transforms: Callable | Sequence[Callable] | None = None,
        device: str | torch.device | None = None,
        n_augmentation: int = 0,
        **kwargs: Any,
    ) -> None:
        if "collate_fn" in kwargs:
            raise ValueError(
                "collate_fn cannot be used in this context because it is used "
                "to pass transform"
            )
        if n_augmentation < 0:
            raise ValueError("n_augmentation must be a non-negative integer.")
        if transforms is None or (
            isinstance(transforms, list) and len(transforms) == 0
        ):
            transform = IdentityTransform()
        elif isinstance(transforms, (Transform, nn.Module)):
            transform = transforms
        elif isinstance(transforms, list):
            transform = Compose(transforms)
        else:
            raise TypeError(
                "transforms can be either a Transform object "
                "or a list of Transform objects."
            )

        self.collated_tr = _AugmentationCollate(
            transform, device=device, n_augmentation=n_augmentation
        )
        super().__init__(dataset, collate_fn=self.collated_tr, **kwargs)

    def __iter__(self) -> Iterator:
        # the workers get a copy of the transform; give them new seeds so that
        # seeded transforms differ across workers and epochs
        if self.num_workers > 0:
            self.collated_tr.draw_worker_seeds()
        return super().__iter__()
