================
Object Detection
================

Object detection finds objects in an image and returns a bounding box and a confidence score for each one.
It is new in 1.7.0, and the first detection model is a tiny face detector for the AM13E230 NPU.

Overview
--------

**What it does**: Takes a grayscale image and outputs a list of boxes ``(x1, y1, x2, y2)`` with scores.

**Example**: A 96x192 camera frame -> 2 face boxes with scores 0.91 and 0.67.

**Use cases**:

* Face detection for wake-on-face and user-presence features
* Counting or locating people at the edge before running a heavier model
* A starting point for other single-class detectors on small images

.. note::
   Detection here means a small, single-class, anchor-free detector sized for an MCU with an NPU.
   For multi-class detection on large images, consider TI's Edge AI tools.

Task Settings
-------------

.. list-table::
   :widths: 30 70

   * - ``application_type``
     - ``object_detection``
   * - ``target_module``
     - ``vision`` (inferred from ``application_type`` if you omit it)
   * - Task category
     - ``object_detection``
   * - Dataset loader
     - ``GenericFaceDetectionDataset``
   * - Target device
     - AM13E230
   * - Model
     - ``YUNET_NPU``
   * - Default batch size
     - 32

Configuration
-------------

This is ``examples/widerface/config.yaml``:

.. code-block:: yaml

   common:
     target_module: vision
     application_type: object_detection
     target_device: AM13E230
   dataset:
     dataset_name: widerface
     input_data_path: https://software-dl.ti.com/C2000/esd/mcu_ai/datasets/widerface_ti_mcu.zip
     split_names: [train]
     split_factor: [1.0]
   data_processing_feature_extraction:
     image_height: 96              # H and W must each be divisible by 32
     image_width: 192
     image_num_channel: 1          # grayscale
     image_mean: [0]               # raw 0-255 (model does its own uint8 quantiser)
   training:
     dataset_loader: GenericFaceDetectionDataset
     model_name: YUNET_NPU
     batch_size: 32
     training_epochs: 120          # float stage; QAT then runs 80 epochs
     num_gpus: 1
     quantization: 2               # 0 = float only, 2 = TINPU QAT (float + QAT stages)
     learning_rate: 0.01
     weight_decay: 5.0e-4
     output_int: false             # float32 outputs (dequantized on the device)
   testing: {}
   compilation: {}

See :doc:`/examples/widerface_face_detection` for the walkthrough and results.

How the Pipeline Differs from Classification
--------------------------------------------

Detection uses its own trainer (``tinyml_tinyverse.references.object_detection``). One run does the whole flow:

1. **Float training** for ``training_epochs`` epochs.
2. **Quantization-aware training** (when ``quantization: 2``) for ``qat_epochs`` more epochs at a lower learning rate.
3. **ONNX export**. The landmark outputs are pruned from the exported graph (``drop_landmarks``), so the compiled
   model has only classification, box and objectness outputs.
4. **Evaluation** with the WiderFace easy, medium and hard average precision (AP) scorer.
5. **Compilation** with the TI Neural Network Compiler for the AM13E230 NPU.

Training is ``SimOTA`` label assignment with an EIoU box loss. Faces smaller than ``testing.min_face_size``
model-input pixels (default 16) are ignored in the AP rather than counted as misses.

Dataset Format
--------------

.. code-block:: text

   widerface/
   ├── images/
   └── annotations/
       ├── train.txt            # image list
       ├── train_label.txt      # WiderFace label format
       ├── val.txt
       └── val_label.txt

* Labels use the standard **WiderFace** format.
* WiderFace has no labelled test set, so ``testing`` scores the **val** split.
* The ready-made archive is ``widerface_ti_mcu.zip``.
* Time-series style ``classes/`` folders and the automatic split generation do **not** apply to detection.

Model Output
------------

``YUNET_NPU`` is a YuNet-style anchor-free detector: a stride-4 stem, four stages of 1x1 + depthwise 3x3
convolutions, an FPN neck with transposed-convolution upsampling, and a shared head at strides 8, 16 and 32.

* Input: ``(1, 1, 96, 192)`` ``uint8`` grayscale (H and W multiples of 32)
* Outputs: 9 ``float32`` tensors: ``cls``, ``bbox`` and ``obj`` at each of the three strides
* Box score = ``max(cls) * obj``, filtered by ``testing.score_threshold`` (default 0.02), then NMS at
  ``testing.nms_threshold`` (default 0.45)

Available Models
----------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Model Name
     - Description
   * - ``YUNET_NPU``
     - YuNet tiny face detector with a 3-level anchor-free head. Grayscale 96x192. AM13E230 only.

Current Limitations
-------------------

* One model (``YUNET_NPU``), one target device (AM13E230) and one dataset loader (face detection).
* The final 3x3 prediction convolutions run on the Cortex-M33 and not on the NPU.
* The detection trainer is configured through the ``object_detection_recipe`` defaults of the model, not the
  time-series feature-extraction options.

Examples
--------

* :doc:`/examples/widerface_face_detection` - Face detection with ``YUNET_NPU``

See Also
--------

* :doc:`image_classification` - Image classification and Visual Wake Words (person detection)
* :doc:`/features/quantization` - Quantization
* :doc:`/devices/npu_guidelines` - NPU layer constraints
