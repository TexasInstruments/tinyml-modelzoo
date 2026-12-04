# Visual Wake Words (Person Detection)

## Overview

This example classifies 96x96 RGB images as `person` or `background` (Visual Wake Words, built from COCO 2017) with MobileNetV1-0.25.

## Configuration (config.yaml)

- Application type: `image_classification`
- Target device: `AM13E2`
- Dataset: `visual_wake_words` ([coco_vww_ti_mcu.zip](https://software-dl.ti.com/C2000/esd/mcu_ai/datasets/coco_vww_ti_mcu.zip)): `classes/{background,person}/` with fixed train / val / test lists in `annotations/`. An image is `person` if a person covers more than 2 % of it.
- Feature extraction: `VWW_Default` (3x96x96 RGB, flip and colour jitter)
- Model: `MobileNetV1_025_NPU`
- Training: batch size 256, 100 epochs, learning rate 0.04, `num_gpus: 1`, `quantization: 2`, `output_int: true`
- Testing and compilation: default settings

## Results

Modelmaker run of this config (COCO 2017; test = val2017, 5,000 images):

- Accuracy: float 84.7 % (val), QAT 85.1 % (val), **int8 ONNX 84.1 % (test)**
- Compiled for AM13E2 (all layers on the TI NPU): RW 80,952 B, RO 302,250 B, code 15,950 B

On device (AM13E230 LaunchPad, Cortex-M33 + TI NPU, `mod.a` built at `-O3`, inference only; measured on an
earlier training of the same network, RW 78,432 B):

- Latency: **48.7 ms** per image (9.74 M cycles)
- Input `(1, 3, 96, 96) uint8` RGB; output 2 class scores, class = argmax (0 = background, 1 = person)
- The model weights (`.rodata`) are larger than one 256 KB flash bank, so the linker script must merge
  `FLASH_BANK0` and `FLASH_BANK1` into a single 512 KB region.

## How to Run

Run the following command from the `tinyml-modelzoo` directory:

**Windows:**
```bash
.\run_tinyml_modelzoo.bat examples\visual_wake_words\config.yaml
```

**Linux:**
```bash
./run_tinyml_modelzoo.sh examples/visual_wake_words/config.yaml
```
