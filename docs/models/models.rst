:html_theme.sidebar_secondary.remove: true

.. currentmodule:: braindecode.models

.. _models:

#######################
 Brain decoding models
#######################

All models in Braindecode address a shared supervised or self-supervised problem: given
multichannel time-series recordings :math:`X \in \mathbb{R}^{C \times T}` and targets
:math:`y \in \mathcal{Y}`, :mod:`braindecode.models` implements neural networks
:math:`f` that **decode** brain activity by applying a sequence of transformation layers
(such as :class:`~torch.nn.Conv2d`, :class:`~torch.nn.Linear`, and
:class:`~torch.nn.ELU`) to filter signals and extract task-relevant representations:

.. math::

    f_{\theta} : X \to y,

where :math:`C` (``n_chans``) is the number of recording channels or electrodes and
:math:`T` (``n_times``) is the temporal window length (epoch size in samples) over the
interval of interest.

The target :math:`y` can represent a sensory or cognitive paradigm (motor imagery BCI,
ERP, SSVEP, cVEP), a physiological or clinical state (sleep stage, pathology, brain
age), continuous visual, auditory, speech, or motor variables, or any quantity modeled
as a decoding task
:cite:label:`sleep2023,aristimunhaetal23,chevallier2024largest,levy2025brain,benchetrit2024brain,d2024decoding,engemann2022reusable,xu2024alljoined`.

Our goal is to map recorded brain activity back to its originating stimulus, behavior,
or clinical state :cite:t:`king2014characterizing,king2020`, written compactly as
:math:`f(X) \to y`. The neural network :math:`f` learns representations of time-series
activity that predict the underlying variable of interest, a setting often called
*reverse inference*.

In supervised decoding, we estimate the network parameters :math:`\theta` by minimizing
the regularized average loss over the training set
:math:`\mathcal{D}_{\text{tr}}=\{(x_i,y_i)\}_{i=1}^{N_{\text{tr}}}`:

.. math::

    \begin{aligned}
    \theta^{*}
      &= \arg\min_{\theta}\, \hat{\mathcal{R}}(\theta) \\
      &= \arg\min_{\theta}\, \frac{1}{N_{\text{tr}}}\sum_{i=1}^{N_{\text{tr}}}
         \ell\!\left(f_{\theta}(x_i),\, y_i\right) \;+\; \lambda\,\Omega(\theta)\,,
    \end{aligned}

where :math:`\ell` is the task loss (for example, cross-entropy
:class:`~torch.nn.CrossEntropyLoss`), :math:`\Omega` is an optional regularizer, and
:math:`\lambda \ge 0` controls regularization strength (for example, the
``weight_decay`` parameter in :class:`~torch.optim.Adam`).

Equivalently, training minimizes a finite-sample approximation to the expected risk
:math:`\mathcal{R}(\theta)=\mathbb{E}_{(x,y)\sim P_{\text{tr}}}
[\ell(f_{\theta}(x),y)]`.

Across the pages in this section, you will find:

1. The problem formulation above;
2. :doc:`Architecture categorization by core building blocks <models_categorization>`;
3. :doc:`Interactive models summary table <models_table>`;
4. :doc:`Channel and montage adaptation strategies for pretrained models
   <channel_strategies>`;
5. :doc:`Comparative visualizations across model families <models_visualization>`.

.. button-ref:: models_table
    :ref-type: doc
    :color: primary
    :expand:

    Browse the models table →

.. _onnx_export:

************************
 Export a model to ONNX
************************

For the full catalog, use PyTorch 2.11 or later. Install the optional exporter with
``pip install onnx onnxscript``. To run the saved graph, also install ``onnxruntime``.
With a known input shape, :func:`export_onnx` infers a batch of one and uses the model's
device and floating-point dtype. It exports in evaluation mode, restores the original
training modes and returns PyTorch's ``ONNXProgram``.

.. code-block:: python

    from braindecode.models import EEGNet, export_onnx

    model = EEGNet(n_chans=3, n_times=1000, n_outputs=2)
    program = export_onnx(model, "eegnet.onnx")

Check the saved graph on a fresh window before deploying your trained model.

.. code-block:: python

    import onnxruntime as ort
    import torch

    session = ort.InferenceSession("eegnet.onnx", providers=["CPUExecutionProvider"])
    x = torch.randn(1, 3, 1000)
    (prediction,) = session.run(None, {session.get_inputs()[0].name: x.numpy()})
    with torch.no_grad():
        torch.testing.assert_close(
            torch.from_numpy(prediction), model.eval()(x), atol=1e-4, rtol=1e-4
        )

**Input and outputs.** Pass an explicit ``example_input`` shaped ``(batch, channels,
samples)`` after ``adapt_input`` or when the model cannot infer its input. Shapes are
fixed by default. The helper forwards options to PyTorch's Dynamo exporter and defaults
to opset 18. For EEGNet, we traced two windows and checked batches of one and three with
the same graph.

.. code-block:: python

    example = torch.randn(2, 3, 1000)
    export_onnx(
        model,
        "dynamic.onnx",
        example,
        dynamic_shapes=({0: torch.export.Dim("batch")},),
    )

For feature extraction, wrap the model to fix the order of the output tensors. This
example exports EEGNet's feature map and pooled embedding.

.. code-block:: python

    class Features(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x):
            out = self.model(x, return_features=True)
            return out["features"], out["embedding"]


    export_onnx(Features(model), "features.onnx", example)

**Fitted state and weights.** Load a trained checkpoint before exporting. If you train
GCNsNet from scratch, call ``model.fit_graph(training_windows)`` and run a forward pass
on the original model to initialize the classifier. The exporter rejects uninitialized
parameters. BrainOmni, BrainTokenizer and NeuroRVQTokenizer require codebooks
initialized on representative training data. If SyncNet has negative beta values, run
one forward pass in evaluation mode to apply the constraint before export.

For large models, pass ``external_data=True``. Move the graph and its referenced weight
files together. Replacing a graph retains its old weight files. Remove them only once no
readers need them. On POSIX, replacement limits read and write permissions on the new
graph and weight files to those of the previous graph. To supply weights at inference
time, set both ``export_params=False`` and ``keep_initializers_as_inputs=True``.

**Tested configurations.** We compared all 111 public architectures with ONNX Runtime's
CPU provider on two fresh float32 inputs per graph (``atol=rtol=1e-4``, exact integer
outputs). The registry uses smaller configurations for 13 architectures. Tests ran on
macOS arm64 with Python 3.12.12, ONNX 1.24.0, ONNX Script 0.7.2 and ONNX Runtime 1.32.0,
using PyTorch/torchaudio 2.11.0/2.11.0 and 2.16.0/2.11.1. We used batch size two except
for ResBiLSTM and VEMG2Pose on PyTorch 2.11.0, which used one. VEMG2Pose used
``optimize=False``.

A separate PyTorch 2.16.0 run checked all 13 at their default architecture sizes (MEGXL
used 3 channels and 500 samples) and the released BENDR checkpoint on 20 channels and
1280 samples. Accelerator export was verified only for EEGNet on MPS.

PyTorch 2.6 does not signal ONNX capture to the models. IIR filter banks require
PyTorch's Scan operator. PyTorch 2.9.1 supports those filters but lacks the ONNX Loop
export needed for raw MetaNeuromotorHand inputs.

**Numerical limits.** Check your own signals and weights. Close codebook distances can
change discrete token IDs. LUNA treats phase as zero when a Fourier magnitude is within
the roundoff floor and uses positive pi near the negative real axis.

For MetaNeuromotorHand, flat, weak, periodic or collinear channels can make the matrix
logarithm sensitive to rounding. For a single graph with raw inputs, set
``model.portable_matrix_log = True`` before comparing PyTorch and ONNX predictions. This
opt-in mode uses float64 spectral features and gradually suppresses the logarithm of
eigenvalues near the numerical noise floor. It can change predictions from a released
checkpoint.

To keep the original featurizer, leave the option off, run ``model.featurizer`` in
PyTorch and export the remaining layers. Feed ``model.featurizer(raw_signal)`` to this
graph at inference.

.. code-block:: python

    from torch import nn

    # Here model is your trained MetaNeuromotorHand.
    model.eval()
    tail = nn.Sequential(
        model.specaug,
        model.rotation_invariant_mlp,
        model.features_to_sequence,
        model.conformer,
        model.final_layer,
        *([nn.LogSoftmax(dim=-1)] if model.log_softmax else []),
    ).eval()
    with torch.inference_mode():
        features = model.featurizer(example_signal)
    export_onnx(tail, "hand-tail.onnx", features)

.. rubric:: References

.. bibliography::

.. toctree::
    :hidden:

    models_categorization
    models_table
    channel_strategies
    models_visualization

.. include:: /links.inc
