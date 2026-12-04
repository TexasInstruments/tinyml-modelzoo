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
