"""
Preprocessing for the modelmaker pipeline.

Reads each session from Dataset_raw, computes the interpolated L2-normalised
amplitude grid (256 x 52) per window, and saves each window as a .npy file
in the class-folder layout expected by GenericTSDataset / ProtoEpisodeDataset:

  preprocessed_data_modelmaker_normalized/
    classes/                          <- shared by all setups
      class_0_empty/    {session}_{sample_id}.csv   <- (256, 52) float32
      class_1_near/
      class_2_far/
    f1tof2/                           <- one dataset per setup: train on F1000, test on F2000
      classes -> ../classes
      annotations/
        instances_train_list.txt
        instances_val_list.txt
        instances_test_list.txt
    f2tof1/                           <- train on F2000, test on F1000 (same layout)

Feature extraction (adj-channel stats, ZSCORE etc.) is handled downstream by
the modelmaker feat_ext_transform pipeline.  No normalization is applied here.

Config to use this data:
    dataset:
      input_data_path: /path/to/preprocessed_data_modelmaker_normalized/f1tof2   # or f2tof1

    data_processing_feature_extraction:
      data_proc_transforms:
        - SimpleWindow
      frame_size: 256
      variables: 52
      feat_ext_transform:
        - L2_NORM_ROW        # already applied here but harmless to re-apply
        - ADJ_CORR_L1
        - ADJ_CORR_L2
        - ADJ_COV_L1
        - ADJ_COV_L2
        - TEMPORAL_VAR
        - MEAN_ABS_DIFF
        - ZSCORE
      feature_size_per_frame: 1
      num_frame_concat: 1
      frame_skip: 1

Run:
    python preprocessing_modelmaker.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from extract_features import SESSIONS, compute_features, csi_path_for

DIST_TO_LABEL = {0: 0, 1: 1, 3: 2}
CLASS_NAMES   = {0: 'empty', 1: 'near', 2: 'far'}
VAL_FRAC      = 0.15
SPLIT_SEED    = 1337

SETUPS = {
    'f1tof2': {'source': 'F1000', 'target': 'F2000'},
    'f2tof1': {'source': 'F2000', 'target': 'F1000'},
}

OUT_ROOT = Path('preprocessed_data_modelmaker_normalized_f1tof2')


def get_domain(session):
    return 'F1000' if 'F1000' in session else 'F2000'


def main():
    for label, name in CLASS_NAMES.items():
        (OUT_ROOT / 'classes' / f'class_{label}_{name}').mkdir(parents=True, exist_ok=True)
    # one independent dataset folder per setup (classes/ + annotations/); classes/ is shared through a symlink
    for setup in SETUPS:
        (OUT_ROOT / setup / 'annotations').mkdir(parents=True, exist_ok=True)
        link = OUT_ROOT / setup / 'classes'
        if not link.is_symlink():
            link.symlink_to(Path('..') / 'classes', target_is_directory=True)

    records = []
    missing = 0

    for session in SESSIONS:
        from extract_features import BASE
        ann = pd.read_csv(BASE / session / 'annotation.csv')
        ann = ann[ann['distance_m'].isin(DIST_TO_LABEL)]

        for _, row in ann.iterrows():
            path = csi_path_for(row['sample_id'], session)
            if not path.exists():
                missing += 1
                continue

            label = DIST_TO_LABEL[int(row['distance_m'])]
            name  = CLASS_NAMES[label]
            fname = f"{session}_{row['sample_id']}.csv"
            rel   = f"class_{label}_{name}/{fname}"
            dst   = OUT_ROOT / 'classes' / f'class_{label}_{name}' / fname

            # compute_features now returns (256, 52) interpolated amplitude grid
            grid = compute_features(path)
            columns = [f'sub_{i}' for i in range(52)]
            pd.DataFrame(grid, columns=columns).to_csv(dst, index=False, header=True)

            records.append({
                'rel_path':  rel,
                'session':   session,
                'domain':    get_domain(session),
                'label':     label,
                'sample_id': row['sample_id'],
            })

        print(f'  {session}: {len(ann)} windows processed')

    df = pd.DataFrame(records)
    print(f'\nTotal: {len(df)} windows written, {missing} missing')

    rng = np.random.default_rng(SPLIT_SEED)

    for setup, spec in SETUPS.items():
        train_paths, val_paths, test_paths = [], [], []

        test_mask  = df['domain'] == spec['target']
        train_mask = df['domain'] == spec['source']

        test_paths = df.loc[test_mask, 'rel_path'].tolist()

        for label in sorted(df.loc[train_mask, 'label'].unique()):
            class_mask = train_mask & (df['label'] == label)
            idx = df.index[class_mask].to_numpy()
            rng.shuffle(idx)
            n_val = max(1, round(len(idx) * VAL_FRAC))
            val_paths   += df.loc[idx[:n_val],  'rel_path'].tolist()
            train_paths += df.loc[idx[n_val:],  'rel_path'].tolist()

        setup_dir = OUT_ROOT / setup / 'annotations'
        (setup_dir / 'instances_train_list.txt').write_text('\n'.join(train_paths) + '\n')
        (setup_dir / 'instances_val_list.txt').write_text('\n'.join(val_paths)     + '\n')
        (setup_dir / 'instances_test_list.txt').write_text('\n'.join(test_paths)   + '\n')

        print(f'  {setup}: train={len(train_paths)}  val={len(val_paths)}  test={len(test_paths)}')

    print(f'\nDone -> {OUT_ROOT.resolve()}')
    print('\nClass counts:')
    print(df.groupby(['domain', 'label']).size().unstack(fill_value=0).to_string())


if __name__ == '__main__':
    main()
