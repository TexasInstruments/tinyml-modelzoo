"""
Compute per-feature z-score stats from all preprocessed CSVs, normalise them
in place, and save scaler.json for deployment.

Usage:
    python normalize_features.py [--data-root PATH] [--dry-run]

--data-root defaults to the preprocessed_data folder beside this script.
--dry-run prints stats without writing anything.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ['M_rho', 'M_gamma', 'M_rho_k2', 'M_gamma_k2', 'temporal_var', 'mean_roc']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', default=None,
                        help='path to preprocessed_data (default: sibling of this script)')
    parser.add_argument('--dry-run', action='store_true',
                        help='print stats without modifying files')
    args = parser.parse_args()

    root = Path(args.data_root) if args.data_root else Path(__file__).parent.parent.parent / 'preprocessed_data'
    csv_files = sorted(root.glob('classes/**/*.csv'))
    print(f'Found {len(csv_files)} CSV files in {root}')

    # Load all data to compute stats
    frames = [pd.read_csv(f) for f in csv_files]
    all_data = pd.concat(frames, ignore_index=True)[FEATURES]

    mu = all_data.mean().values.astype(np.float64)
    sd = all_data.std(ddof=1).values.astype(np.float64)
    sd = np.where(sd < 1e-8, 1e-8, sd)  # guard zero std

    print('\nPer-feature statistics (before normalisation):')
    for i, feat in enumerate(FEATURES):
        print(f'  {feat:15s}  mean={mu[i]:.6g}  std={sd[i]:.6g}')

    if args.dry_run:
        print('\n[dry-run] no files written.')
        return

    # Normalise every CSV in place
    for f in csv_files:
        df = pd.read_csv(f)
        df[FEATURES] = (df[FEATURES].values - mu) / sd
        df.to_csv(f, index=False)

    print(f'\nNormalised {len(csv_files)} files.')

    # Save scaler for deployment
    scaler_path = root / 'scaler.json'
    scaler = {'features': FEATURES, 'mean': mu.tolist(), 'std': sd.tolist()}
    scaler_path.write_text(json.dumps(scaler, indent=2))
    print(f'Scaler saved -> {scaler_path}')

    # Verify: reload and check stats are ~0 mean, ~1 std
    frames2 = [pd.read_csv(f) for f in csv_files]
    all_norm = pd.concat(frames2, ignore_index=True)[FEATURES]
    print('\nPost-normalisation check (should be ~0 mean, ~1 std):')
    for feat in FEATURES:
        print(f'  {feat:15s}  mean={all_norm[feat].mean():.4f}  std={all_norm[feat].std():.4f}')


if __name__ == '__main__':
    main()
