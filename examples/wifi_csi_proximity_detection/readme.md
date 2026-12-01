# Wi-Fi CSI Proximity Detection

## Overview

The Wi-Fi CSI Proximity Detection application classifies how close a person is to a Wi-Fi link using Channel State Information (CSI). It runs on the CC35X1 microcontroller and classifies 2-second CSI windows (256 samples at 128 Hz, 52 usable subcarriers) into three classes:

| Class | Label |
|-------|-------|
| 0 | `empty` |
| 1 | `near` |
| 2 | `far` |

Unlike the presence detection example, this is a **few-shot** task: the model is not trained to output class scores directly. It learns an embedding, and the classes are defined at deployment time from a handful of example support windows. This is what lets it work in a room or setup it was never trained on!

- Task type: `wifi_csi_proximity_detection`
- Task category: `timeseries_classification_few_shot`
- Model: `WiFiProxDet_6.8k_CDE` (a prototypical encoder with 6.8k parameters that outputs a 32-dimensional embedding)
- Target device: CC35X1

## Few-Shot Learning and Prototypical Networks

**Few-shot learning** trains a model to tell classes apart from only a few labelled examples of each, instead of learning a fixed set of classes from a large dataset. For CSI this matters because the signal depends heavily on the room, the router position and the furniture. A classifier trained in one setup often degrades in another, and collecting a large labelled dataset for every new deployment is impractical.

**Prototypical networks** are one way to do few-shot learning:

1. An **encoder** maps each CSI window to an embedding vector.
2. The **prototype** of a class is the mean embedding of its few labelled examples (the *support set*).
3. A new window (a *query*) is assigned to the class whose prototype is nearest in embedding space (Euclidean distance).

**Training is episodic.** Each training step (an *episode*) samples `k_shot` support windows and `batch_size` query windows per class from the source domain, builds the prototypes from the support windows, and updates the encoder so that query windows land closest to their own class prototype. The encoder therefore learns a general notion of "similar" and "different" rather than memorising specific classes.

**At deployment**, the application collects `k_shot` windows per class in the new environment, builds the prototypes from them, and classifies live windows by the nearest prototype. No retraining is needed.

**Evaluation** is cross-domain. The model is trained and validated on a *source domain* and tested on a different *target domain*. At test time, `k_shot` support windows per class are drawn from the target data, `test_draws` times, and the accuracy over the remaining windows is reported.

## Dataset and Annotation Requirements

The few-shot loader (`GenericTSClassificationFewShot`) relies on the annotation lists to define the domains. **You must provide a dataset with annotations: they cannot be generated for you.** A random train/val/test split would mix the source and target domains, and the reported accuracy would no longer measure cross-domain performance. If a list is missing, the run stops with an error.

The expected layout of one dataset folder (one folder per source-to-target direction) is:

```
<dataset>/
  classes/
    class_0_empty/   <name>.csv ...
    class_1_near/
    class_2_far/
  annotations/
    instances_train_list.txt    # source domain
    instances_val_list.txt      # source domain
    instances_test_list.txt     # target domain
```

- Class folders must be named `class_<id>_<name>`. The `<id>` sets the label order.
- Each line in a list file is a path relative to `classes/`, for example `class_0_empty/S1_F2000_sample_00001.csv`.
- **Train and val** lists must contain only **source-domain** samples. **Test** must contain only **target-domain** samples (for example a different room, setup or frequency).
- To compare both directions, create one dataset folder per direction (for example `f1tof2` and `f2tof1`). `split_setups.py` turns a multi-setup dataset (`annotations/<setup>/instances_*_list.txt` next to one shared `classes/`) into one folder per setup.

## Preprocessing

**The datasets provided with this example are already preprocessed. You do not need to run any preprocessing script on them.**

`preprocessing_modelmaker.py` (the script that produced the data used by `config_5GHz.yaml`) is included only as a reference for how the dataset was prepared. For each annotated window of a raw session it:

1. Extracts the amplitude (magnitude) of the complex CSI of the 52 non-DC subcarriers
2. L2-normalises each packet (row) across the subcarriers
3. Linearly interpolates the result onto a fixed 256 x 52 grid (128 Hz for 2 s)
4. Writes each window as a CSV in the class-folder layout above, with the train/val/test lists

In other words, it only interpolates, takes the L2 norm and extracts amplitude. **The same steps are handled on the embedded side during data capture**, so any new dataset you capture does not need to be preprocessed with this script either.

The window-level features are computed downstream by the modelmaker feature extraction pipeline (the `WiFiCSI_256Input_ProximityDetection_1x6Feature_1Frame_52Subcarriers` preset: adjacent-subcarrier correlation and covariance, temporal variance and mean absolute difference), not by the preprocessing script.

`preprocessing.py` and `preprocess.py` are alternative variants that compute features offline. `config_5GHz.yaml` does not use them.

## Training

Set `dataset.input_data_path` in `config_5GHz.yaml` to a dataset folder as described above (the shipped value is a local path from the authors' machine), then run:

```bash
./run_tinyml_modelzoo.sh examples/wifi_csi_proximity_detection/config_5GHz.yaml
```

Windows:

```bat
.\run_tinyml_modelzoo.bat examples\wifi_csi_proximity_detection\config_5GHz.yaml
```

Key settings:

| Setting | Meaning |
|---------|---------|
| `dataset.k_shot` | Support examples per class in a training episode, and the headline k at test time |
| `dataset.n_episodes` | Episodes (optimizer steps) per epoch. Total episodes = `n_episodes` x `training_epochs` |
| `dataset.test_draws` | Random support draws per k at test time. More draws give a lower-variance accuracy but a slower test |
| `training.batch_size` | Also the number of query examples per class in an episode |
| `training.auto_quantization` | Keep `False`. The auto-quantization search assumes class logits, and this model outputs embeddings |
