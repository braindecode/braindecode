.. _install_pip:

######################
 Installing from PyPI
######################

Braindecode can be installed via pip from `PyPI <braindecode-pypi_>`_.

.. note::

    We recommend the most updated version of pip to install from PyPI.

For GPU support, follow the `PyTorch installation guide
<https://pytorch.org/get-started/locally/>`_ before installing Braindecode. Install a
compatible GPU driver and choose CUDA for NVIDIA GPUs or ROCm for supported AMD GPUs. On
Apple Silicon, the macOS build of PyTorch includes MPS.

Then install Braindecode with pip.

.. code-block:: console

    pip install braindecode

Braindecode can also be installed along `MOABB <moabb_>`_ to download open datasets:

.. code-block:: bash

    pip install "braindecode[moabb]"

Braindecode can also be installed with all optional dependencies for testing and
documentation building:

.. code-block:: bash

    pip install "braindecode[all]"

*******************
 Choosing a device
*******************

Choose a PyTorch device from the table below. Move the model and its inputs to that
device with ``model.to(device)`` and ``x = x.to(device)``. Support for individual
operations varies by backend.

======================= ========== =====================================
Hardware                Device     Availability check
======================= ========== =====================================
CPU                     ``"cpu"``  Always available
Apple Silicon GPU (MPS) ``"mps"``  ``torch.backends.mps.is_available()``
NVIDIA GPU (CUDA)       ``"cuda"`` ``torch.cuda.is_available()``
AMD GPU (ROCm)          ``"cuda"`` ``torch.cuda.is_available()``
======================= ========== =====================================

See the :doc:`Frequently Asked Questions (FAQ) </help>` section if you have a problem.

.. include:: /links.inc
