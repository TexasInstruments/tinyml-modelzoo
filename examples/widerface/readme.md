# Face Detection (WiderFace)

## Overview

This example detects faces in 96x192 grayscale images with YuNet (`YUNET_NPU`), trained on WiderFace.

## Configuration (config.yaml)

- Application type: `object_detection`
- Target device: `AM13E2`
- Dataset: `widerface` ([widerface_ti_mcu.zip](https://software-dl.ti.com/C2000/esd/mcu_ai/datasets/widerface_ti_mcu.zip)): `images/` plus `annotations/{train,val}.txt` and `{train,val}_label.txt` (WiderFace label format). WiderFace has no labelled test set, so testing uses the val split.
- Input: 1x96x192 grayscale
- Model: `YUNET_NPU`
- Training: batch size 32, 120 epochs, learning rate 0.01, `num_gpus: 1`, `quantization: 2`, `output_int: false`
- Testing and compilation: default settings

## How to Run

Run the following command from the `tinyml-modelzoo` directory:

**Windows:**
```bash
.\run_tinyml_modelzoo.bat examples\widerface\config.yaml
```

**Linux:**
```bash
./run_tinyml_modelzoo.sh examples/widerface/config.yaml
```
