"""
Single-script preprocessing for WiFi CSI proximity detection.

For every annotated window in the raw sessions:
  1. parse the complex CSI cells and keep the amplitudes of the 52 non-DC subcarriers
  2. L2-normalise every packet (row) across the subcarriers
  3. linearly interpolate onto a fixed 256 x 52 grid (128 Hz x 2 s)
  4. save it as a CSV (columns sub_0..sub_51) in the class-folder layout

Output layout (point dataset.input_data_path at <out>/f1tof2 or <out>/f2tof1):

  <out>/
    classes/                      <- shared by all setups
      class_0_empty/  {session}_{sample_id}.csv   <- (256, 52)
      class_1_near/
      class_2_far/
    f1tof2/                       <- train/val on F1000, test on F2000
      classes -> ../classes
      annotations/instances_{train,val,test}_list.txt
    f2tof1/                       <- train/val on F2000, test on F1000

Feature extraction (ADJ_CORR / ADJ_COV / TEMPORAL_VAR / MEAN_ABS_DIFF) is done by
modelmaker/tinyverse, and FewShotTSDatasetClassification z-scores the features with
source-domain mean/std at load time, so no further scaling is done here.

Run: python preprocess.py [--raw-root PATH] [--out-root PATH]
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW_ROOT = Path('/home/tushxr16/Downloads/Proximity_Detection_Dataset_Lila/Dataset_raw')
OUT_ROOT = Path('final_preprocessed_data_modelmaker_normalized_f1tof2')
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

# Resampling grid: 128 Hz over 2 s = 256 time steps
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
    # Returns (timestamps (T,), amplitudes (T, 52))
    df = pd.read_csv(csi_path)
    timestamps = fix_ts_rollover(df['mcu_timestamp'].values)
    columns = [c for c in SUB_COLS if c in df.columns]
    amp = np.zeros((len(df), len(columns)), dtype=np.float32)
    for j, col in enumerate(columns):
        amp[:, j] = np.abs(df[col].apply(parse_csi_value).values)
    return timestamps, amp


def l2_normalize(amp):
    # Scale each packet row to unit L2 norm
    norms = np.linalg.norm(amp, axis=1, keepdims=True) + 1e-8
    return (amp / norms).astype(np.float32)


def interpolate_to_grid(ts_us, X):
    # Resample packets onto a fixed (256, 52) grid at 128 Hz
    times = ts_us.astype(np.float64) / 1e6
    query = times[0] + np.arange(N_SAMPLES) / TARGET_FS
    grid = np.empty((N_SAMPLES, X.shape[1]), dtype=np.float32)
    for s in range(X.shape[1]):
        grid[:, s] = np.interp(query, times, X[:, s].astype(np.float64))
    return grid


def process_window(csi_path, verbose=False):
    ts, amp = load_amplitudes(csi_path)
    normed = l2_normalize(amp)
    grid = interpolate_to_grid(ts, normed)
    if verbose:
        span = (ts[-1] - ts[0]) / 1e6
        print(f'      [trace] {Path(csi_path).name}')
        print(f'      [trace] 1. amplitudes : {amp.shape[0]} packets x {amp.shape[1]} subcarriers, '
              f'spanning {span:.2f}s (~{amp.shape[0] / max(span, 1e-9):.0f} pkts/s, irregular)')
        print(f'      [trace]    row L2 norm before: min={np.linalg.norm(amp, axis=1).min():.2f} '
              f'max={np.linalg.norm(amp, axis=1).max():.2f}')
        print(f'      [trace] 2. L2 norm    : row L2 norm after: min={np.linalg.norm(normed, axis=1).min():.4f} '
              f'max={np.linalg.norm(normed, axis=1).max():.4f}')
        print(f'      [trace] 3. interpolate: -> grid {grid.shape} at {TARGET_FS} Hz '
              f'(value range {grid.min():.4f}..{grid.max():.4f})')
    return grid


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--raw-root', type=Path, default=RAW_ROOT, help='folder holding the session folders')
    parser.add_argument('--out-root', type=Path, default=OUT_ROOT, help='output dataset root')
    args = parser.parse_args()
    raw_root, out_root = args.raw_root, args.out_root

    print('=== WiFi CSI proximity preprocessing ===')
    print(f'raw data : {raw_root}')
    print(f'output   : {out_root.resolve()}')
    print(f'pipeline : CSI strings -> |amplitude| (52 subcarriers, DC #26 dropped) -> per-packet L2 norm '
          f'-> interpolate to {N_SAMPLES}x52 -> CSV')
    print(f'labels   : distance_m {DIST_TO_LABEL} -> {CLASS_NAMES} (other distances are skipped)')
    print('\n[1/3] creating output folders')
    for label, name in CLASS_NAMES.items():
        (out_root / 'classes' / f'class_{label}_{name}').mkdir(parents=True, exist_ok=True)
    for setup in SETUPS:
        (out_root / setup / 'annotations').mkdir(parents=True, exist_ok=True)
        link = out_root / setup / 'classes'
        if not link.is_symlink():
            link.symlink_to(Path('..') / 'classes', target_is_directory=True)

    print('\n[2/3] processing windows (full trace shown for the first window of each session)')
    records, missing = [], 0
    for session in SESSIONS:
        ann_all = pd.read_csv(raw_root / session / 'annotation.csv')
        ann = ann_all[ann_all['distance_m'].isin(DIST_TO_LABEL)]
        print(f'\n  {session}: {len(ann_all)} annotated, {len(ann)} kept after label filter '
              f'(per distance_m: {ann["distance_m"].value_counts().sort_index().to_dict()})')

        for n, (_, row) in enumerate(ann.iterrows()):
            path = raw_root / session / 'csi' / f"{row['sample_id']}.csv"
            if not path.exists():
                missing += 1
                print(f'    WARNING missing file: {path}')
                continue

            label = DIST_TO_LABEL[int(row['distance_m'])]
            folder = f'class_{label}_{CLASS_NAMES[label]}'
            fname = f"{session}_{row['sample_id']}.csv"

            grid = process_window(path, verbose=(n == 0))
            pd.DataFrame(grid, columns=[f'sub_{i}' for i in range(52)]).to_csv(
                out_root / 'classes' / folder / fname, index=False)
            if n == 0:
                print(f'      [trace] 4. saved      : classes/{folder}/{fname}')
            elif n % 100 == 0:
                print(f'    ... {n}/{len(ann)} windows')

            records.append({
                'rel_path': f'{folder}/{fname}',
                'domain':   'F1000' if 'F1000' in session else 'F2000',
                'label':    label,
            })
        print(f'  {session}: done')

    df = pd.DataFrame(records)
    print(f'\nTotal: {len(df)} windows written, {missing} missing')

    print(f'\n[3/3] writing annotation lists (seed={SPLIT_SEED}, val={VAL_FRAC:.0%} of source domain, per class)')
    rng = np.random.default_rng(SPLIT_SEED)
    for setup, spec in SETUPS.items():
        print(f"\n  {setup}: train+val from {spec['source']} (source), test = all of {spec['target']} (target)")
        train_mask = df['domain'] == spec['source']
        test_paths = df.loc[df['domain'] == spec['target'], 'rel_path'].tolist()
        train_paths, val_paths = [], []

        for label in sorted(df.loc[train_mask, 'label'].unique()):
            idx = df.index[train_mask & (df['label'] == label)].to_numpy()
            rng.shuffle(idx)
            n_val = max(1, round(len(idx) * VAL_FRAC))
            val_paths   += df.loc[idx[:n_val], 'rel_path'].tolist()
            train_paths += df.loc[idx[n_val:], 'rel_path'].tolist()

        ann_dir = out_root / setup / 'annotations'
        (ann_dir / 'instances_train_list.txt').write_text('\n'.join(train_paths) + '\n')
        (ann_dir / 'instances_val_list.txt').write_text('\n'.join(val_paths) + '\n')
        (ann_dir / 'instances_test_list.txt').write_text('\n'.join(test_paths) + '\n')
        print(f'    train={len(train_paths)}  val={len(val_paths)}  test={len(test_paths)}  -> {ann_dir}')

    print(f'\nDone -> {out_root.resolve()}')
    print('\nClass counts (rows = domain, columns = label 0 empty / 1 near / 2 far):')
    print(df.groupby(['domain', 'label']).size().unstack(fill_value=0).to_string())
    print(f'\nNext: set dataset.input_data_path to {out_root.resolve()}/f1tof2 (or f2tof1) in config.yaml. '
          f'Feature z-scoring happens in the loader, not here.')


if __name__ == '__main__':
    main()
