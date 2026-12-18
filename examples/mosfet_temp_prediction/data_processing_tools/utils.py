import pathlib

import numpy as np
import pandas as pd
from scipy import linalg

import settings as S


def read_csv(path: pathlib.Path):
    """Read a raw CSV; return (data DataFrame, (ambient, coolant, flow, sample_int)).

    Line 1 is a header; line 2 holds 3 data + 4 meta values; the rest hold 3 data values.
    """
    with path.open("r") as f:
        raw_vals = [line.strip().split(",") for line in f if line.strip()]

    data_rows = raw_vals[1:]

    first_row = data_rows[0]
    first_data = list(map(float, first_row[:3]))
    ambient = float(first_row[3])
    coolant_temp = float(first_row[4])
    flow_rate = float(first_row[5])
    samp_int = float(first_row[6])
    meta = (ambient, coolant_temp, flow_rate, samp_int)

    rest_data = [list(map(float, row[:3])) for row in data_rows[1:]]

    all_data = [first_data] + rest_data
    df = pd.DataFrame(
        np.array(all_data, dtype=float),
        columns=S.RAW_DATA_COLUMNS,
    )
    return df, meta


def estimate_linear_coeffs(y: np.ndarray, u: np.ndarray):
    """Least-squares fit of y[k] = a1*y[k-1] + b1*u[k].

    Returns a1, b1, std_a1, std_b1, err_rms, err_max, y_pred.
    """
    y_k = y[1:]
    y_k_1 = y[:-1]
    u_k = u[1:]

    Phi = np.column_stack((y_k_1, u_k))

    theta, *_ = linalg.lstsq(Phi, y_k, cond=None)
    a1, b1 = theta

    residuals = y_k - Phi @ theta
    sigma2 = np.mean(residuals ** 2)
    cov = sigma2 * linalg.inv(Phi.T @ Phi)

    y_pred = np.empty_like(y)
    y_pred[0] = y[0]
    for k in range(1, len(y)):
        y_pred[k] = a1 * y_pred[k - 1] + b1 * u[k]

    err = y_pred - y
    err_rms = np.sqrt(np.mean(err ** 2))
    err_max = np.max(np.abs(err))

    std_a1 = np.sqrt(cov[0, 0])
    std_b1 = np.sqrt(cov[1, 1])
    return float(a1), float(b1), float(std_a1), float(std_b1), float(err_rms), float(err_max), y_pred
