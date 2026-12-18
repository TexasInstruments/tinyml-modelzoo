===================================
Face Detection (WiderFace, YuNet)
===================================

Detect faces in 96x192 grayscale images with ``YUNET_NPU``, trained on WiderFace and compiled for the AM13E2
NPU. This is the first **object detection** example and is new in 1.7.0.

Example folder: ``examples/widerface``
(`GitHub <https://github.com/TexasInstruments/tinyml-modelzoo/tree/main/examples/widerface>`_)

Overview
--------

* **Task**: object detection (``object_detection``), see :doc:`/application_types/object_detection`
* **Device**: AM13E2
* **Model**: ``YUNET_NPU``, a YuNet-style anchor-free face detector
* **Input**: 1x96x192 grayscale
* **Dataset**: WiderFace (`widerface_ti_mcu.zip <https://software-dl.ti.com/C2000/esd/mcu_ai/datasets/widerface_ti_mcu.zip>`_)

Running the Example
-------------------

Install Tiny ML ModelZoo first (:doc:`/installation/index`, :doc:`/getting_started/quickstart`), then run from the
``tinyml-modelzoo`` folder:

.. tabs::

   .. tab:: Linux / macOS

      .. code-block:: bash

         ./run_tinyml_modelzoo.sh examples/widerface/config.yaml

   .. tab:: Windows

      See :doc:`/getting_started/running_examples` for all launchers, for example:

      .. code-block:: bat

         .\run_tinyml_modelzoo.bat examples\widerface\config.yaml

Configuration
-------------

.. code-block:: yaml

   common:
     target_module: vision
     application_type: object_detection
     target_device: AM13E2
   dataset:
     dataset_name: widerface
     input_data_path: https://software-dl.ti.com/C2000/esd/mcu_ai/datasets/widerface_ti_mcu.zip
     split_names: [train]
     split_factor: [1.0]
   data_processing_feature_extraction:
     image_height: 96
     image_width: 192
     image_num_channel: 1
     image_mean: [0]
   training:
     dataset_loader: GenericFaceDetectionDataset
     model_name: YUNET_NPU
     batch_size: 32
     training_epochs: 120
     num_gpus: 1
     quantization: 2
     learning_rate: 0.01
     weight_decay: 5.0e-4
     output_int: false
   testing: {}
   compilation: {}

Key settings:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Setting
     - Meaning
   * - ``image_height`` / ``image_width``
     - Each must be divisible by 32 (the largest stride).
   * - ``image_mean: [0]``
     - Keeps raw 0-255 pixels. The model does its own ``uint8`` quantization at the input.
   * - ``quantization: 2``
     - Float stage, then TINPU quantization-aware training (80 more epochs by default).
   * - ``output_int: false``
     - The nine outputs stay ``float32`` and are dequantized on the device.
   * - ``testing: {}``
     - Scores the **val** split, since WiderFace has no labelled test set.

Dataset
-------

``widerface_ti_mcu.zip`` contains ``images/`` plus ``annotations/{train,val}.txt`` and
``annotations/{train,val}_label.txt`` in the WiderFace label format.

Results
-------

ModelMaker run of this config on the WiderFace val split, ignoring faces smaller than 10 px in the model input,
120 float epochs:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Metric
     - Value
   * - AP, float
     - 0.53
   * - AP, QAT (int8 ONNX)
     - **0.53**
   * - Compiled memory (AM13E2)
     - RW 78,780 B, RO 200,649 B, code 43,700 B
   * - NPU coverage
     - All convolutions run on the TI NPU except the 9 final 3x3 prediction convolutions

The compiled model takes ``(1, 1, 96, 192) uint8`` input and returns 9 ``float32`` outputs (cls, bbox and obj at
strides 8, 16 and 32).

See Also
--------

* :doc:`/application_types/object_detection`
* :doc:`/deployment/npu_device_deployment`
* :doc:`/devices/npu_guidelines`
