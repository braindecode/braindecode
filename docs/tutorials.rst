:html_theme.sidebar_secondary.remove: true

.. _tutorials:

###########
 Tutorials
###########

Start with a highlighted tutorial or browse by topic. Each tutorial includes the Python
code and a downloadable notebook.

:ref:`Model training <training-gallery>` · :ref:`Datasets <data-gallery>` ·
:ref:`Advanced training <advanced-gallery>` · :ref:`Applications <applied-gallery>`

***********************
 Highlighted tutorials
***********************

.. minigallery::

    ../examples/model_building/plot_bcic_iv_2a_moabb_trial.py
    ../examples/model_building/plot_load_pretrained_models.py
    ../examples/model_building/plot_channel_interpolation.py
    ../examples/advanced_training/plot_sae_reve.py
    ../examples/applied_examples/plot_sleep_staging_chambon2018.py
    ../examples/advanced_training/plot_interpretability.py

**********************************
 Frozen EEG features for decoding
**********************************

Compare raw EEG, electrode-level patch tokens and four register tokens on three
stimulus-decoding tasks. The tutorial runs Universal Brain Tiny on the MNE sample
recording and evaluates linear probes on held-out time blocks.

.. minigallery::

    ../examples/applied_examples/plot_universal_brain_eeg.py

***********************************
 Universal Brain across modalities
***********************************

Start with a one-second MEG recording, then adapt the same feature extraction workflow
to EEG, intracranial EEG, fNIRS or fMRI.

.. toctree::
    :maxdepth: 1

    universal_brain_modalities

**********
 By topic
**********

.. _training-gallery:

Basic model building and training
=================================

.. minigallery:: ../examples/model_building/*.py

.. _data-gallery:

Loading and organizing data
===========================

.. minigallery:: ../examples/datasets_io/*.py

.. _advanced-gallery:

Advanced training strategies
============================

.. minigallery:: ../examples/advanced_training/*.py

.. _applied-gallery:

Applied examples on real-world datasets
=======================================

.. minigallery:: ../examples/applied_examples/*.py

.. toctree::
    :hidden:

    auto_examples/index
