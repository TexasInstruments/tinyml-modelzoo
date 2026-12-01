"""
Preprocessing for WiFi CSI proximity detection: amplitude extraction, L2 norm and interpolation, nothing else.

NOTE: You don't have to run this script on the provided proximity dataset, it has already been preprocessed.
It is provided as a reference for how the dataset was prepared. The same three steps are handled on the embedded side
during data capture, so new datasets you capture do not need this script either.

For every annotated window in the raw sessions, in this order:
  1. extract the amplitude (magnitude) of the complex CSI of the 52 non-DC subcarriers
  2. L2-normalise every packet (row) across the subcarriers
  3. linearly interpolate the normalised packets onto a fixed 256 x 52 grid (128 Hz x 2 s)
and save each window as a (256, 52) CSV (columns sub_0..sub_51) in the class-folder layout:

  <out>/
    classes/                      <- shared by all setups
      class_0_empty/  {session}_{sample_id}.csv
      class_1_near/
      class_2_far/
    f1tof2/                       <- train/val on F1000 (source domain), test on F2000 (target domain)
      classes -> ../classes
      annotations/instances_{train,val,test}_list.txt
    f2tof1/                       <- train/val on F2000 (source domain), test on F1000 (target domain)

No feature extraction or scaling is done here; both happen downstream in the modelmaker pipeline.
The annotation lists are written because the few-shot loader needs the source / target domain split.

Run: python preprocess_interp_l2norm_amplitude.py --raw-root PATH [--out-root PATH]
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

SESSIONS = ['S1_F1000', 'S2_F1000', 'S1_F2000', 'S2_F2000']

# Cross-domain setups: source domain -> train/val, target domain -> test
SETUPS = {
    'f1tof2': {'source': 'F1000', 'target': 'F2000'},
    'f2tof1': {'source': 'F2000', 'target': 'F1000'},
}

DIST_TO_LABEL = {0: 0, 1: 1, 3: 2}
CLASS_NAMES   = {0: 'empty', 1: 'near', 2: 'far'}
VAL_FRAC      = 0.15
SPLIT_SEED    = 1337

# 52 usable subcarriers: indices 0-25 and 27-52 (26 is the DC subcarrier)
CSI_USED_IDX = list(range(0, 26)) + list(range(27, 53))
SUB_COLS     = [f'sub_{i}' for i in CSI_USED_IDX]
OUT_COLUMNS  = [f'sub_{i}' for i in range(len(CSI_USED_IDX))]

# Interpolation grid: 128 Hz over 2 s = 256 time steps
TARGET_FS = 128
N_SAMPLES = int(TARGET_FS * 2.0)

_CSI_RE = re.compile(r'^([+-]?\d+)([+-]\d+)i$')  # cells look like "3+4i"


def parse_csi_value(s):
    if not isinstance(s, str) or s == '':
        return 0 + 0j
    m = _CSI_RE.match(s.strip())
    if m:
        return complex(int(m.group(1)), int(m.group(2)))
    try:
        return complex(s.replace('i', 'j'))
    except ValueError:
        return 0 + 0j


def fix_ts_rollover(ts):
    # Hardware uint32 counter wraps at 2^32 - add 2^32 after each wrap
    ts = ts.astype(np.int64).copy()
    for pos in np.where(np.diff(ts) < 0)[0]:
        ts[pos + 1:] += 2 ** 32
    return ts


def load_amplitudes(csi_path):
    # Step 1: returns (timestamps in us (T,), amplitudes (T, 52)), sorted by time
    df = pd.read_csv(csi_path)
    ts = fix_ts_rollover(df['mcu_timestamp'].values)
    columns = [c for c in SUB_COLS if c in df.columns]
    amp = np.zeros((len(df), len(columns)), dtype=np.float32)
    for j, col in enumerate(columns):
        amp[:, j] = np.abs(df[col].apply(parse_csi_value).values)
    order = np.argsort(ts, kind='stable')
    return ts[order], amp[order]


def l2_normalize(amp):
    # Step 2: scale each packet (row) to unit L2 norm across the subcarriers
    norms = np.linalg.norm(amp, axis=1, keepdims=True) + 1e-8
    return (amp / norms).astype(np.float32)


def interpolate_to_grid(ts_us, X):
    # Step 3: resample the normalised packets onto a fixed (256, 52) grid at 128 Hz
    times = ts_us.astype(np.float64) / 1e6
    query = times[0] + np.arange(N_SAMPLES) / TARGET_FS
    grid = np.empty((N_SAMPLES, X.shape[1]), dtype=np.float32)
    for s in range(X.shape[1]):
        grid[:, s] = np.interp(query, times, X[:, s].astype(np.float64))
    return grid


def process_window(csi_path):
    ts, amp = load_amplitudes(csi_path)   # 1. amplitude
    normed = l2_normalize(amp)            # 2. L2 norm
    return interpolate_to_grid(ts, normed)  # 3. interpolation


def get_domain(session):
    return 'F1000' if 'F1000' in session else 'F2000'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--raw-root', type=Path, required=True,
                        help='folder holding the session folders (each with annotation.csv and csi/)')
    parser.add_argument('--out-root', type=Path, default=Path('preprocessed_data'), help='output dataset root')
    args = parser.parse_args()
    raw_root, out_root = args.raw_root, args.out_root

    for label, name in CLASS_NAMES.items():
        (out_root / 'classes' / f'class_{label}_{name}').mkdir(parents=True, exist_ok=True)
    # one independent dataset folder per setup (classes/ + annotations/); classes/ is shared through a symlink
    for setup in SETUPS:
        (out_root / setup / 'annotations').mkdir(parents=True, exist_ok=True)
        link = out_root / setup / 'classes'
        if not link.is_symlink():
            link.symlink_to(Path('..') / 'classes', target_is_directory=True)

    records, missing = [], 0
    for session in SESSIONS:
        ann = pd.read_csv(raw_root / session / 'annotation.csv')
        ann = ann[ann['distance_m'].isin(DIST_TO_LABEL)]

        for _, row in ann.iterrows():
            path = raw_root / session / 'csi' / f"{row['sample_id']}.csv"
            if not path.exists():
                missing += 1
                continue

            label = DIST_TO_LABEL[int(row['distance_m'])]
            folder = f'class_{label}_{CLASS_NAMES[label]}'
            fname = f"{session}_{row['sample_id']}.csv"

            pd.DataFrame(process_window(path), columns=OUT_COLUMNS).to_csv(
                out_root / 'classes' / folder / fname, index=False)
            records.append({'rel_path': f'{folder}/{fname}', 'domain': get_domain(session), 'label': label})
        print(f'  {session}: {len(ann)} windows processed')

    df = pd.DataFrame(records)
    print(f'\nTotal: {len(df)} windows written, {missing} missing')

    # Annotation lists: train/val = source domain (val is a per-class VAL_FRAC of it), test = all of the target domain
    rng = np.random.default_rng(SPLIT_SEED)
    for setup, spec in SETUPS.items():
        train_mask = df['domain'] == spec['source']
        test_paths = df.loc[df['domain'] == spec['target'], 'rel_path'].tolist()
        train_paths, val_paths = [], []

        for label in sorted(df.loc[train_mask, 'label'].unique()):
            idx = df.index[train_mask & (df['label'] == label)].to_numpy()
            rng.shuffle(idx)
            n_val = max(1, round(len(idx) * VAL_FRAC))
            val_paths += df.loc[idx[:n_val], 'rel_path'].tolist()
            train_paths += df.loc[idx[n_val:], 'rel_path'].tolist()

        ann_dir = out_root / setup / 'annotations'
        (ann_dir / 'instances_train_list.txt').write_text('\n'.join(train_paths) + '\n')
        (ann_dir / 'instances_val_list.txt').write_text('\n'.join(val_paths) + '\n')
        (ann_dir / 'instances_test_list.txt').write_text('\n'.join(test_paths) + '\n')
        print(f'  {setup}: train={len(train_paths)} val={len(val_paths)} test={len(test_paths)} -> {ann_dir}')

    print(f'\nDone -> {out_root.resolve()}\nSet dataset.input_data_path to <out-root>/f1tof2 (or f2tof1).')


if __name__ == '__main__':
    main()
