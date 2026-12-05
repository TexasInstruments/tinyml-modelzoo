=====================================
Visual Wake Words (Person Detection)
=====================================

Classify 96x96 RGB images as ``person`` or ``background`` with MobileNetV1-0.25 on the AM13E2 NPU. The dataset
is Visual Wake Words (VWW), built from COCO 2017. This example is new in 1.7.0.

Example folder: ``examples/visual_wake_words``
(`GitHub <https://github.com/TexasInstruments/tinyml-modelzoo/tree/main/examples/visual_wake_words>`_)

Overview
--------

Visual Wake Words is the MLPerf Tiny person / no-person benchmark. An image is labelled ``person`` when a person
covers more than 2 % of it, and ``background`` otherwise. This example is a person *presence* classifier. It does
not locate the person. To get boxes, see :doc:`/application_types/object_detection`.

* **Task**: image classification (``image_classification``)
* **Device**: AM13E2
* **Model**: ``MobileNetV1_025_NPU`` (MobileNetV1, width 0.25, about 214K parameters)
* **Input**: 3x96x96 RGB
* **Classes**: 0 = ``background``, 1 = ``person``

Running the Example
-------------------

Install Tiny ML ModelZoo first (:doc:`/installation/index`, :doc:`/getting_started/quickstart`), then run from the
``tinyml-modelzoo`` folder:

.. tabs::

   .. tab:: Linux / macOS

      .. code-block:: bash

         ./run_tinyml_modelzoo.sh examples/visual_wake_words/config.yaml

   .. tab:: Windows

      See :doc:`/getting_started/running_examples` for all launchers, for example:

      .. code-block:: bat

         .\run_tinyml_modelzoo.bat examples\visual_wake_words\config.yaml

Configuration
-------------

.. code-block:: yaml

   common:
     target_module: vision
     application_type: image_classification
     target_device: AM13E2
   dataset:
     dataset_name: visual_wake_words
     input_data_path: https://software-dl.ti.com/C2000/esd/mcu_ai/datasets/coco_vww_ti_mcu.zip
   data_processing_feature_extraction:
     feature_extraction_name: VWW_Default    # RGB 96x96, flip + colour jitter
   training:
     model_name: MobileNetV1_025_NPU
     batch_size: 256
     training_epochs: 100
     num_gpus: 1
     quantization: 2
     learning_rate: 0.04
     output_int: true
   testing: {}
   compilation: {}

Dataset and Preset
------------------

``coco_vww_ti_mcu.zip`` follows the standard image layout (:doc:`/application_types/image_classification`):
``classes/{background,person}/`` plus fixed train, val and test lists in ``annotations/``.

The ``VWW_Default`` feature-extraction preset sets 96x96 RGB input, mean and scale of 0.5 per channel, random
horizontal flip (probability 0.5) and mild colour jitter (brightness 0.2, contrast 0.2, saturation 0.2,
hue 0.02).

Results
-------

ModelMaker run of this config (COCO 2017, test set = val2017, 5,000 images):

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Metric
     - Value
   * - Accuracy, float (val)
     - 84.7 %
   * - Accuracy, QAT (val)
     - 85.1 %
   * - Accuracy, int8 ONNX (test)
     - **84.1 %**
   * - Compiled memory (AM13E2, all layers on the NPU)
     - RW 80,952 B, RO 302,250 B, code 15,950 B

On an AM13E230 LaunchPad (Cortex-M33 + TI NPU, ``mod.a`` built at ``-O3``, inference only, measured on an earlier
training of the same network with RW 78,432 B):

* Latency: **48.7 ms** per image (9.74 M cycles)
* Input ``(1, 3, 96, 96) uint8`` RGB. The output is 2 class scores and the class is the argmax.

.. important::

   The model weights (``.rodata``) are larger than one 256 KB flash bank. The linker script must merge
   ``FLASH_BANK0`` and ``FLASH_BANK1`` into a single 512 KB region.

See Also
--------

* :doc:`/application_types/image_classification`
* :doc:`widerface_face_detection` - Face detection with boxes
* :doc:`/deployment/npu_device_deployment`
