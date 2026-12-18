====================
Anti-Pinch Detection
====================

Classify motor current into **normal** operation or a **pinch event** for power windows, sliding doors and
similar closing mechanisms. This example is new in 1.7.0.

Example folder: ``examples/anti_pinch_detection``
(`GitHub <https://github.com/TexasInstruments/tinyml-modelzoo/tree/main/examples/anti_pinch_detection>`_)

Overview
--------

A closing window or door can trap a person or object, which is a safety hazard. Traditional anti-pinch detection
relies on fixed current thresholds, which are sensitive to temperature, supply voltage, friction and wear. A
neural network learns the *shape* of the current signature of a pinch instead of a single threshold. The model
runs on the same MCU that drives the motor, so it can stop or reverse the motor as soon as an obstruction is
detected, with no external processor or cloud connection.

* **Task**: binary classification (``generic_timeseries_classification``)
* **Classes**: ``normal`` and ``pinch``
* **Device**: F29H85 (``config_antipinch.yaml``). The reference solution also lists F28P55x with the NPU.
* **Model**: ``CLS_100_NPU``, a small 1D CNN (about 100 parameters)
* **Input**: single-channel motor current, windows of 32 samples
* **Targets of the reference solution**: real-time classification window by window, reliable separation of
  normal closing from pinch events, and a small memory footprint

System Components
-----------------

* Hardware: F29H85x microcontroller (no NPU), or F28P55x with the NPU
* Software: Code Composer Studio 20.x or later, and the C29 SDK / C2000Ware SDK

Running the Example
-------------------

Install Tiny ML ModelZoo first (:doc:`/installation/index`, :doc:`/getting_started/quickstart`), then run from the
``tinyml-modelzoo`` folder:

.. code-block:: bash

   python -m tinyml_modelmaker.run_tinyml_modelmaker examples/anti_pinch_detection/config_antipinch.yaml

.. warning::

   Two training runs with the same ``dataset_name`` share one project folder and can delete each other's outputs.
   Do not run two trainings of this config at the same time.

Dataset
-------

The dataset is a motor-current recording labelled into two classes:

* **Classes**: 2 (``normal``, ``pinch``)
* **Segments**: 24 normal and 49 pinch
* **Source**: ``anti_pinch_labeled_v2.zip``, downloaded automatically through ``input_data_path``

.. code-block:: text

   anti_pinch_labeled_v2/
     classes/
       normal/normal_000.csv ...
       pinch/pinch_000.csv ...

Each CSV holds one labelled segment with a single column, ``current`` (motor current in amps), and about 50 to
110 rows sampled roughly every 20 ms. The data was built from continuous normal and pinch recordings. The signals
were annotated in Label Studio, and each annotated region was cut into its own file under ``classes/<label>/``.
For your own data see :doc:`/byod/classification_format`.

Feature Extraction
------------------

1. Sensor input: single-channel motor current
2. Windowing: ``SimpleWindow`` extracts fixed windows of 32 samples from each segment
3. Stride: ``stride_size: 0.05`` is a ratio of the frame size, so the step is ``int(0.05 * 32) = 1`` sample
4. The model receives a single frame per sample

The split is ``amongst_files``, so every window of a segment stays in one of train, validation or test. This
avoids leakage between the splits (see :doc:`/byod/data_splitting`).

Configuration
-------------

.. code-block:: yaml

   common:
     application_type: generic_timeseries_classification
     target_device: F29H85
   dataset:
     dataset_name: anti_pinch_detection
     input_data_path: https://software-dl.ti.com/C2000/esd/mcu_ai/datasets/anti_pinch_labeled_v2.zip
     split_type: amongst_files
   data_processing_feature_extraction:
     data_proc_transforms: ['SimpleWindow']
     frame_size: 32
     stride_size: 0.05
     variables: 1
   training:
     model_name: CLS_100_NPU
     batch_size: 64
     training_epochs: 20
     num_gpus: 1
     quantization: 0
     output_int: False
   testing: {}
   compilation: {}

``quantization: 0`` keeps the model in float32. On the device it runs on the host core as
``TVMGEN_DEFAULT_TI_NPU_SOFT``, since the F29H85 has no NPU.

Deployment
----------

The on-device demo plays a recorded 1024-sample signal out of the DAC and reads it back through the ADC on the
same pin (A0 / C24 / DACA_OUT). Each window of 32 samples is classified and the result is shown on GPIO103: low
for normal and high for pinch.

* ``FRAME_SIZE`` and ``STRIDE_SAMPLES`` in ``user_input_config.h`` must match ``frame_size`` and the stride used
  in training.
* The steps are in the SDK example readme: ``tinyml-sdk/c29/ai/examples/antipinch_detection/readme.md``.
* For the general flow see :doc:`/deploying_classification_models_from_modelmaker_to_device/readme` and
  :doc:`/DEPLOYING_TO_SDK_EXAMPLE`.

See Also
--------

* :doc:`/application_types/timeseries_classification`
* :doc:`/devices/c2000_family`
* :doc:`pir_detection`
