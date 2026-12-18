# Anti-Pinch Detection

## Overview

The Anti-Pinch Detection application is an Edge AI solution that classifies motor current into two states, normal operation or pinch event, for power windows, sliding doors and similar closing mechanisms. The model runs on the same MCU that drives the motor, so it can stop or reverse the motor as soon as an obstruction is detected.

## Problem and Solution

- A closing window or door can trap a person or object, which is a safety hazard
- Traditional anti-pinch detection relies on fixed current thresholds, which are sensitive to temperature, supply voltage, friction and wear
- A neural network learns the shape of the current signature of a pinch rather than a single threshold
- Edge AI makes the decision directly on the motor-control MCU, with no external processor or cloud connectivity

## Key Performance Targets

- Real-time classification of the motor current, window by window
- Reliable separation of normal closing from pinch events
- Small memory footprint suitable for MCU deployment

## System Components

**1. Hardware:**

- F29H85x microcontroller without NPU
- F28P55x microcontroller with the NPU

**2. Software:**

- Code Composer Studio 20.x or later
- C29 SDK / C2000Ware SDK

## Dataset Information

The example uses a motor-current dataset labeled into two classes:

- **Classes:** 2 (`normal`, `pinch`)
- **Segments:** 24 normal and 49 pinch
- **Source:** `anti_pinch_labeled_v2.zip`, hosted at TI and downloaded automatically through `input_data_path` in the config

Each class folder holds one CSV file per labeled segment:

```
anti_pinch_labeled_v2/
  classes/
    normal/normal_000.csv ...
    pinch/pinch_000.csv ...
```

Each CSV file contains:
- **Columns:** `current` (motor current in Amps)
- **Rows:** about 50 to 110 samples per segment, sampled roughly every 20 ms

The dataset was built from continuous normal and pinch recordings. The signals were annotated in Label Studio, and each annotated region was then cut into its own file under `classes/<label>/`.

## Feature Extraction Pipeline

1. Sensor Input: single-channel motor current
2. Windowing: `SimpleWindow` extracts fixed-length windows of 32 samples from each segment
3. Stride: `stride_size: 0.05` is a ratio of the frame size, which gives a step of `int(0.05 * 32) = 1` sample
4. Single frame input to the model

```yaml
data_processing_feature_extraction:
  data_proc_transforms: ['SimpleWindow']
  frame_size: 32
  stride_size: 0.05
  variables: 1
```

The split is `amongst_files`, so every window of a segment stays in one of train, validation or test. This avoids leakage between splits.

## Model Architecture

| Model | Description |
|-------|-------------|
| **CLS_100_NPU** | Small 1D CNN classifier for the F29H85 NPU, 32-sample single-channel input, 2 output classes |

On the device the model runs in float32 (no quantization) on the host core as `TVMGEN_DEFAULT_TI_NPU_SOFT`.

## Training and Deployment Process

NOTE: Running the config yaml handles dataset loading, feature extraction and training.

1. **Training:**
   - tinyml-tensorlab (CLI)
   - Batch size: 64
   - Training epochs: 20

2. **Quantization:**
   - Disabled in this example (`quantization: 0`), the model stays in float32

3. **Deployment:**
   - The on-device demo plays a recorded 1024-sample signal out of the DAC and reads it back through the ADC on the same pin (A0 / C24 / DACA_OUT)
   - Each window of 32 samples is classified, and the result is shown on GPIO103: low for normal, high for pinch
   - `FRAME_SIZE` and `STRIDE_SAMPLES` in `user_input_config.h` must match `frame_size` and the stride used in training
   - Steps are in the example's readme: `tinyml-sdk/c29/ai/examples/antipinch_detection/readme.md`

## How to Run

After completing the repository setup, run the following command from the `tinyml-modelzoo` directory:

**Windows:**
```bash
.\run_tinyml_modelzoo.bat examples\anti_pinch_detection\config_antipinch.yaml
```

**Linux:**
```bash
./run_tinyml_modelzoo.sh examples/anti_pinch_detection/config_antipinch.yaml
```

Two training runs with the same `dataset_name` share one project folder and can delete each other's outputs, so do not run two trainings of this config at the same time.

## References

- [TI Neural Network Compiler User Guide](https://software-dl.ti.com/mctools/nnc/mcu/users_guide/)
- [TI Model Training Guide](https://github.com/TexasInstruments/tinyml-tensorlab/tree/main)
- [Deploying Classification Models from ModelMaker to Device](../../docs/deploying_classification_models_from_modelmaker_to_device/readme.md)
