# Wi-Fi CSI Presence Detection
### -Pranav A, Abhijeet Pal, Adithya Thonse

## Overview

The Wi-Fi CSI Presence Detection application is an Edge AI solution that detects human presence using Channel State Information (CSI) from Wi-Fi signals. It runs on the CC35X1 microcontroller and classifies 2-second CSI windows into two states — **no presence** and **presence** — in real-time, enabling device-free occupancy sensing without any body-worn sensors.

## Problem and Solution

- Traditional PIR and radar sensors require line-of-sight and miss stationary occupants
- Wi-Fi CSI is pervasive, passive, and sensitive to subtle environmental changes caused by human bodies (even at rest)
- Manual threshold-based CSI detectors are brittle across rooms, orientations, and furniture arrangements
- Edge AI on Wi-Fi SoCs enables always-on, privacy-preserving presence sensing with no extra hardware

## Key Performance Targets

- Binary presence/no-presence classification in real-time
- Low-latency inference on CC35X1
- Robust to stationary occupants (sitting, typing, still)

## System Components

**1. Hardware:**

- CC35X1 Wi-Fi microcontroller [Link](https://www.ti.com/product/CC3531)

**2. Software:**

- Code Composer Studio 12.x or later
- TI Edge AI Studio
- tinyml-modelzoo CLI

## Dataset Information

Several dataset packages are provided for this example, covering both the 5 GHz and 2.4 GHz Wi-Fi bands. Both contain CSI recordings at **128 Hz** across **52 usable subcarriers** (hardware indices 0–25 and 27–52; index 26 is the DC subcarrier and is excluded). Labels are binary: **class 0 = no presence**, **class 1 = presence**.

### wifi_presence_detection_dsi_5G.zip

Compact in-house 5 GHz dataset and the default for the example `config_5GHz.yaml` (`input_data_path` is set to `https://software-dl.ti.com/C2000/esd/mcu_ai/datasets/wifi_presence_detection_dsi_5G.zip`, so it is downloaded automatically). Already preprocessed — no preprocessing required.

**Hardware:**
- Receiver: CC35X1 LP with XDS110 Debugger
- Transmitter: TP-Link AC1200 Mesh Wi-Fi Router (Archer C6)

**Collection environment:**
- Indoor conference room, area < 300 sq ft

**Data:**
- 400 × 2 s windows at 128 Hz per class (800 windows total)
- Presence class covers 4 activities: sitting, standing, walking, waving — activity labels are discarded; diversity is the only purpose

### wifi_presence_detection_dsi_2_4G.zip

Compact in-house 2.4 GHz counterpart of the 5 GHz DSI dataset and the default for the example `config_2_4GHz.yaml` (`input_data_path` is set to `https://software-dl.ti.com/C2000/esd/mcu_ai/datasets/wifi_presence_detection_dsi_2_4G.zip`, so it is downloaded automatically). It uses the same format as the 5G dataset (128 Hz, 52 usable subcarriers, binary labels) and is already preprocessed — no preprocessing required.

The feature extraction pipeline and model are identical for both bands; only the dataset and learning rate differ (see [Training and Deployment Process](#training-and-deployment-process)). Train a separate model per band, since CSI characteristics differ between 2.4 GHz and 5 GHz.

### wifi_presence_detection_dsd_5G.zip

Larger, more diverse dataset intended for robust model evaluation. Already preprocessed — no need to run `preprocess_dsd.py` on it (see [Preprocessing](#preprocessing)).

- 2GB+ compressed; over 6.4 million data points
- Captured across 8 recording days
- 13 fine-grained activity conditions collapsed to binary presence/no-presence
- Generalises well across different indoor rooms regardless of layout or size

## wifi_presence_detection_dsd_2000_5G.zip

Uniformly sampled subset of `wifi_presence_detection_dsd_5G`, containing 2000 samples split
evenly among `presence`, and `no_presence` classes. Maintains dataset diversity by sampling equally from each fine-grained activity, while remaining relatively compact for easy testing.

- 111.94 MB compressed and post preprocessing; over 0.5 million data points
- Generalizes well in confined indoor environments
- Can be used directly, already preprocessed

## wifi_presence_detection_dsd_4400_5G.zip

Uniformly sampled subset of `wifi_presence_detection_dsd_5G`, containing 4400 samples split
evenly among `presence`, and `no_presence` classes. Maintains dataset diversity by sampling equally from each fine-grained activity, while remaining relatively compact for easy testing.

- 246.31 MB compressed post preprocessing; over 1.1 million data points
- Generalizes well in confined indoor environments
- Can be used directly, already preprocessed

### Preprocessing

**DSI dataset — `preprocess.py`:**

1. Reads CSVs from a `classes/no_presence` and `classes/presence` folder hierarchy
2. Drops metadata columns (`tx_mac`, `rx_mac`, `packet_no`, `hw_seq`)
3. Normalises timestamps (microseconds → seconds)
4. Detects session boundaries (gap > 0.5 s resets a session)
5. Resamples each session to a uniform grid at 128 Hz via linear interpolation
6. Writes output CSVs with 52 subcarrier magnitude columns

**Note:** The provided `wifi_presence_detection_dsi_5G/` dataset is already preprocessed and ready to use — no need to run `preprocess.py` on it again.

**DSD dataset — `preprocess_dsd.py`:**

1. Reads CSVs recursively; parses label and date from filename tokens (13 activity classes collapsed to binary)
2. Drops metadata columns and skips first **10 seconds** of each recording (transient removal)
3. Extracts 256-sample (2 s) windows with **30% overlap** stride (~179 samples)
4. Resamples each window to a uniform grid via linear interpolation
5. Assigns train/val/test splits by recording date:
   - **Train pool:** 2025-08-01, 2025-08-02, 2025-08-03, 2025-12-21, 2025-12-22, 2026-01-22
   - **Test:** 2025-12-20, 2026-01-23
   - **Val:** 20% of train pool via `GroupShuffleSplit` (grouped by date)
6. Writes output CSVs, file lists (`instances_train_list.txt`, `instances_val_list.txt`, `instances_test_list.txt`), and `metadata.csv`

**Note:** The provided `wifi_presence_detection_dsd_5G` datasets (including the `_2000` and `_4400` subsets) are already preprocessed with `preprocess_dsd.py` — no need to run it again.

**Why you don't need to run these scripts:** `preprocess.py` and `preprocess_dsd.py` are provided for information only, to show how the datasets supplied with this example were prepared. In essence they interpolate the CSI onto a uniform 128 Hz grid and extract the amplitude (magnitude) of each subcarrier. The same interpolation and amplitude extraction is now done on the embedded side during data capture in the SimpleLink Edge AI example, so data you capture yourself does not need to be preprocessed with these scripts either.

## Feature Extraction Pipeline

The pipeline converts raw 52-subcarrier CSI magnitude windows into a 2-D time-frequency feature map:

| Step | Operation | Output shape |
|------|-----------|--------------|
| 1 | Downsample 128 Hz → 64 Hz (factor 2) | 64 samples × 52 subcarriers |
| 2 | Sliding window (2 s @ 64 Hz, 70% stride) | 128 × 52 |
| 3 | L2-normalise each time step across subcarriers (`L2_NORM_ROW`) | 128 × 52 |
| 4 | Real FFT along time axis (`FFT_FE`) | 65 × 52 |
| 5 | Keep positive-frequency half, drop Nyquist (`FFT_POS_HALF`) | 64 × 52 |
| 6 | Compute magnitude (`ABS`) | 64 × 52 |
| 7 | Log-magnitude: log₁₀(1.0 + \|F\|) (`LOG_DB`) | 64 × 52 |
| 8 | Real FFT across subcarrier axis, keep positive half (`FFT_COL`) | 64 × 26 |

**Final model input:** `(1, 26, 1, 64)` per window (batch × subcarrier-freq bins × 1 × time-freq bins).

## Model Architecture

| Model | Parameters | Task |
|-------|-----------|------|
| **WiFiPresDet_4.7k_CDE** | ~4.7K | Binary presence classification |

The model accepts input of shape `(1, 26, 1, 64)` (batch × subcarrier-frequency bins × 1 × time-frequency bins) and uses a compact 2-D CNN with batch normalisation suitable for deployment on CC35X1.

## AI Model Performance

The numbers below are from an earlier release and were not re-measured with the current 1.5.0 config.

**`wifi_presence_detection_dsi_5G.zip`**

| Metric | Float model | 8W8A Quantized (QAT) | Test set |
|--------|------------|----------------|----------|
| **Accuracy (Acc@1)** | 99.17% | 99.17% | 98.75% |
| **F1-Score** | 0.992 | 0.992 | — |
| **AUC ROC** | 0.983 | 0.978 | 0.985 |

**`wifi_presence_detection_dsd_5G.zip`**

| Metric | Float model | 8W8A quantized (QAT) | Test set |
|--------|------------|----------------|----------|
| **Accuracy (Acc@1)** | 95.47% | 95.60% | 98.85% |
| **F1-Score** | 0.956 | 0.956 | — |
| **AUC ROC** | 0.986 | 0.986 | 0.997 |

**`wifi_presence_detection_dsd_2000_5G.zip`**

| Metric | Float model | 8W8A quantized (QAT) | Test set |
|--------|------------|----------------|----------|
| **Accuracy (Acc@1)** | 97.67% | 97.67% | 99.00% |
| **F1-Score** | 0.973 | 0.973 | — |
| **AUC ROC** | 0.991 | 0.990 | 0.995 |

**`wifi_presence_detection_dsd_4400_5G.zip`**

| Metric | Float model | 8W8A quantized (QAT) | Test set |
|--------|------------|----------------|----------|
| **Accuracy (Acc@1)** | 97.27% | 97.35% | 99.50% |
| **F1-Score** | 0.977 | 0.977 | — |
| **AUC ROC** | 0.971 | 0.971 | 0.979 |

## Training and Deployment Process

NOTE: Running the config YAML handles everything including feature extraction, training, quantization, and compilation.

1. **Preprocessing (not required):**
   - The DSI and DSD datasets provided with this example are already preprocessed, and the default config downloads the preprocessed DSI dataset. `preprocess.py` and `preprocess_dsd.py` are included only as a reference for how they were prepared.
   - Data captured with the SimpleLink Edge AI example is already interpolated and amplitude-extracted on the embedded side, so it needs no preprocessing either.
   - To use your own data, set `input_data_path` in `config_5GHz.yaml` or `config_2_4GHz.yaml` (matching your capture band) to its directory

2. **Training:**
   - Use TI Edge AI Studio (GUI) or tinyml-modelzoo (CLI)
   - Batch size: 32, `num_gpus: 0`
   - Training epochs: 50 (with early stopping, patience 5)
   - Band-specific config: `config_5GHz.yaml` (learning rate 0.00005) or `config_2_4GHz.yaml` (learning rate 0.0001)
   - Model: `WiFiPresDet_4.7k_CDE`, feature extraction preset `WiFiCSI_128Input_L2Norm2DFFT_64x26Feature_1Frame_52Subcarriers` (`stride_size: 0.7`)

3. **Quantization:**
   - 8-bit Weight, 8-bit Activation (8W8A) quantization for reduced model size - default quantization setting.

4. **Compilation:**
   - TI Neural Network Compiler compiles the trained model for M33CDE on CC35X1
   - Generates `model.a` and `tvmgen_default.h` for firmware integration

## How to Run

After completing the repository setup, run the following command from the `tinyml-modelzoo` directory:

**Windows:**
```bash
.\run_tinyml_modelzoo.bat examples\wifi_csi_presence_detection\config_5GHz.yaml
.\run_tinyml_modelzoo.bat examples\wifi_csi_presence_detection\config_2_4GHz.yaml
```

**Linux:**
```bash
./run_tinyml_modelzoo.sh examples/wifi_csi_presence_detection/config_5GHz.yaml
./run_tinyml_modelzoo.sh examples/wifi_csi_presence_detection/config_2_4GHz.yaml
```

Use the first command for the 5 GHz band and the second for the 2.4 GHz band.

## References

- [TI Model Training Guide](https://github.com/TexasInstruments/tinyml-modelzoo)
- [TI Neural Network Compiler User Guide](https://software-dl.ti.com/mctools/nnc/mcu/users_guide/)
- [CC35X1 Product Page](https://www.ti.com/product/CC3531)
