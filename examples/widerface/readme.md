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

## Results

Modelmaker run of this config (WiderFace val, faces smaller than 10 px in the model input ignored) with 120 epochs:

- AP: float 0.53, **QAT (int8 ONNX) 0.53**
- Compiled for AM13E2: RW 78,780 B, RO 200,649 B, code 43,700 B. All convolutions run on the TI NPU except
  the 9 final 3x3 prediction convs.
- Input `(1, 1, 96, 192) uint8` grayscale; 9 float32 outputs (cls / bbox / obj at strides 8, 16, 32)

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
