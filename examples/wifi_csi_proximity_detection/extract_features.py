import re
from pathlib import Path

import numpy as np
import pandas as pd

# Feature names in the order the model expects them
FEATURES = ['M_rho', 'M_gamma', 'M_rho_k2', 'M_gamma_k2', 'temporal_var', 'mean_roc']

# Root folder of the raw dataset and the four session names
BASE     = Path('/home/tushxr16/Downloads/Proximity_Detection_Dataset_Lila/Dataset_raw')  
SESSIONS = ['S1_F1000', 'S2_F1000', 'S1_F2000', 'S2_F2000']

# 52 usable subcarriers: indices 0-25 and 27-52 (index 26 is the DC subcarrier, skipped)
CSI_USED_IDX = np.array(list(range(0, 26)) + list(range(27, 53)), dtype=int)
SUB_COLS     = [f'sub_{i}' for i in CSI_USED_IDX]

# Resampling grid: 128 Hz over a 2-second window = 256 time steps
TARGET_FS = 128
WIN_SEC   = 2.0
N_SAMPLES = int(TARGET_FS * WIN_SEC)

# CSI values stored as strings like "3+4i"
_CSI_RE = re.compile(r'^([+-]?\d+)([+-]\d+)i$')


# --------------------------------------------------------------------------- #
# Reading one window
# --------------------------------------------------------------------------- #

def parse_csi_value(s):
    # Parse one CSI cell string (e.g. "3+4i") into a complex number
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
    # Hardware uint32 counter wraps at 2^32 — add 2^32 after each wrap
    ts = ts.astype(np.int64).copy()
    for pos in np.where(np.diff(ts) < 0)[0]:
        ts[pos + 1:] += 2 ** 32
    return ts


def unpack_amplitudes(csi_path):
    # Read one window CSV and return (timestamps (T,), amplitudes (T, 52))
    df         = pd.read_csv(csi_path)
    timestamps = fix_ts_rollover(df['mcu_timestamp'].values)
    columns    = [c for c in SUB_COLS if c in df.columns]
    amplitudes = np.zeros((len(df), len(columns)), dtype=np.float32)
    for j, col in enumerate(columns):
        amplitudes[:, j] = np.abs(df[col].apply(parse_csi_value).values)
    return timestamps, amplitudes


def l2_normalize(amp):
    # Scale each packet row to unit L2 norm
    norms = np.linalg.norm(amp, axis=1, keepdims=True) + 1e-8
    return (amp / norms).astype(np.float32)


def interpolate_to_grid(ts_us, X):
    # Resample normalised packets onto a fixed 256 x 52 grid at 128 Hz
    times       = ts_us.astype(np.float64) / 1e6
    query_times = times[0] + np.arange(N_SAMPLES) / TARGET_FS
    grid        = np.empty((N_SAMPLES, X.shape[1]), dtype=np.float32)
    for s in range(X.shape[1]):
        grid[:, s] = np.interp(query_times, times, X[:, s].astype(np.float64))
    return grid


# --------------------------------------------------------------------------- #
# Feature computation
# --------------------------------------------------------------------------- #

def _adjacent_corrs(X, lag=1):
    # Pearson correlation between every pair of subcarriers `lag` apart
    corrs = []
    for k in range(X.shape[1] - lag):
        a = X[:, k] - X[:, k].mean()
        b = X[:, k + lag] - X[:, k + lag].mean()
        denom = np.sqrt((a ** 2).sum() * (b ** 2).sum()) + 1e-12
        corrs.append((a * b).sum() / denom)
    return np.array(corrs)


def _mean_cov(X, lag=1):
    # Mean covariance between every pair of subcarriers `lag` apart
    covs = []
    for k in range(X.shape[1] - lag):
        a = X[:, k] - X[:, k].mean()
        b = X[:, k + lag] - X[:, k + lag].mean()
        covs.append((a * b).mean())
    return float(np.mean(covs))


def compute_features(csi_path):
    # Compute all 6 features for one window and return as a dict
    timestamps, amplitudes = unpack_amplitudes(csi_path)
    X = interpolate_to_grid(timestamps, l2_normalize(amplitudes))
    return X
    # return {
    #     'M_rho':        float(_adjacent_corrs(X, lag=1).mean()),
    #     'M_gamma':      _mean_cov(X, lag=1),
    #     'M_rho_k2':     float(_adjacent_corrs(X, lag=2).mean()),
    #     'M_gamma_k2':   _mean_cov(X, lag=2),
    #     'temporal_var': float(X.var(axis=0).mean()),
    #     'mean_roc':     float(np.abs(np.diff(X, axis=0)).mean()),
    # }


def csi_path_for(sample_id, session):
    # Full path to the raw CSI file for a given sample
    return BASE / session / 'csi' / f'{sample_id}.csv'