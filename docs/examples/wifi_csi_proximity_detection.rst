=============================
Wi-Fi CSI Proximity Detection
=============================

Classify how close a person is to a Wi-Fi link (``empty``, ``near`` or ``far``) from Channel State Information
(CSI) on the CC35X1. This is a **few-shot** example and is new in 1.7.0.

Example folder: ``examples/wifi_csi_proximity_detection``
(`GitHub <https://github.com/TexasInstruments/tinyml-modelzoo/tree/main/examples/wifi_csi_proximity_detection>`_)

Overview
--------

The model classifies 2-second CSI windows (256 samples at 128 Hz, 52 usable subcarriers) into three classes:

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Class
     - Label
   * - 0
     - ``empty``
   * - 1
     - ``near``
   * - 2
     - ``far``

Unlike :doc:`wifi_csi_presence_detection`, the model does not output class scores directly. It learns an
**embedding**, and the classes are defined at deployment time from a handful of example windows (the *support
set*). This lets it work in a room or setup it was never trained on. See :doc:`/features/few_shot_learning`.

* **Application type**: ``wifi_csi_proximity_detection``
* **Task category**: ``timeseries_classification_few_shot``
* **Model**: ``WiFiProxDet_6.8k_CDE`` (prototypical encoder, 6.8k parameters, 32-dimensional embedding)
* **Device**: CC35X1

Running the Example
-------------------

Set ``dataset.input_data_path`` as described under :ref:`proximity-dataset`, then run from the
``tinyml-modelzoo`` folder:

.. tabs::

   .. tab:: Linux / macOS

      .. code-block:: bash

         ./run_tinyml_modelzoo.sh examples/wifi_csi_proximity_detection/config_5GHz.yaml

   .. tab:: Windows

      .. code-block:: bat

         .\run_tinyml_modelzoo.bat examples\wifi_csi_proximity_detection\config_5GHz.yaml

Configuration
-------------

.. code-block:: yaml

   common:
     application_type: wifi_csi_proximity_detection
     target_device: CC35X1
     run_name: '{date-time}/{model_name}'
   dataset:
     dataset_name: wifi_csi_proximity_detection_dsd_5G
     input_data_path: https://software-dl.ti.com/C2000/esd/mcu_ai/datasets/wifi_proximity_detection_dsd_5G.zip
     k_shot: 10
     n_episodes: 300
     test_draws: 300
   data_processing_feature_extraction:
     feature_extraction_name: WiFiCSI_256Input_ProximityDetection_1x6Feature_1Frame_52Subcarriers
   training:
     model_name: WiFiProxDet_6.8k_CDE
     batch_size: 10
     training_epochs: 10
     num_gpus: 1
     learning_rate: 0.0001
     quantization: 2
     auto_quantization: False
     output_int: False
   testing: {}
   compilation: {}

Key settings:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Setting
     - Meaning
   * - ``dataset.k_shot``
     - Support examples per class in a training episode, and the headline k at test time
   * - ``dataset.n_episodes``
     - Episodes (optimizer steps) per epoch. Total episodes = ``n_episodes`` x ``training_epochs`` (here 3000)
   * - ``dataset.test_draws``
     - Random support draws per k at test time. More draws give a lower-variance accuracy but a slower test
   * - ``training.batch_size``
     - Also the number of query examples per class in an episode
   * - ``training.auto_quantization``
     - Keep ``False``. The search assumes class logits, and this model outputs embeddings. The trainer raises an
       error if it is enabled.

.. _proximity-dataset:

Dataset and Annotations
-----------------------

The few-shot loader (``GenericTSClassificationFewShot``) uses the annotation lists to define the domains.
**You must provide the annotations. They are not generated for you**, because a random split would mix the
source and target domains and the accuracy would no longer be cross-domain. If a list is missing, the run
stops with an error.

.. code-block:: text

   <dataset>/
     classes/
       class_0_empty/   <name>.csv ...
       class_1_near/
       class_2_far/
     annotations/
       instances_train_list.txt    # source domain
       instances_val_list.txt      # source domain
       instances_test_list.txt     # target domain

* Class folders are named ``class_<id>_<name>``. The ``<id>`` sets the label order.
* Each list line is a path relative to ``classes/``, for example ``class_0_empty/S1_F2000_sample_00001.csv``.
* Train and val lists hold **source-domain** samples only. The test list holds **target-domain** samples only
  (a different room, setup or frequency).
* Use one dataset folder per source-to-target direction.

Set ``dataset.input_data_path`` in ``config_5GHz.yaml`` to such a folder. The shipped value is a URL for the
5 GHz dataset ``wifi_proximity_detection_dsd_5G.zip``.

Preprocessing
-------------

The datasets provided with this example are already preprocessed, so you do not need to run any script on them.
``preprocess_final_proximity.py`` is a reference for how they were made. For each annotated window it:

1. Extracts the amplitude of the complex CSI of the 52 non-DC subcarriers
2. L2-normalises each packet (row) across the subcarriers
3. Linearly interpolates onto a fixed 256 x 52 grid (128 Hz for 2 s)
4. Writes each window as a CSV in the layout above, with the train, val and test lists

The same steps run on the embedded side during data capture, so newly captured data needs no preprocessing
script either.

Feature Extraction
------------------

The preset ``WiFiCSI_256Input_ProximityDetection_1x6Feature_1Frame_52Subcarriers`` computes six window-level
features in ModelMaker: adjacent-subcarrier correlation and covariance at lags 1 and 2, temporal variance and
mean absolute difference.

See Also
--------

* :doc:`/features/few_shot_learning`
* :doc:`wifi_csi_presence_detection`
* :doc:`/application_types/timeseries_classification`
