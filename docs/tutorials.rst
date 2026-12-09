:html_theme.sidebar_secondary.remove: true

.. _tutorials:

###########
 Tutorials
###########

Runnable tutorials, executed every time the documentation is built. Start with one of
these, or pick a topic below.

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
stimulus-decoding tasks. The tutorial runs Universal Brain Base on the MNE sample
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

- :doc:`Basic model building and training <auto_examples/model_building/index>`:
  fundamental model building and training strategies.
- :doc:`Loading and organizing data <auto_examples/datasets_io/index>`: data loading and
  basic data processing.
- :doc:`Advanced training strategies <auto_examples/advanced_training/index>`: more
  advanced topics in neural network training.
- :doc:`Applied examples on real-world datasets <auto_examples/applied_examples/index>`:
  clinical studies, sleep and cognitive experiments.

Or browse :doc:`all tutorials <auto_examples/index>` on one page.

.. toctree::
    :hidden:

    auto_examples/index
