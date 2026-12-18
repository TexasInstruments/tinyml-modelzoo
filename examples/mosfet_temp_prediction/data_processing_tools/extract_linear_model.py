import numpy as np

from utils import read_csv, estimate_linear_coeffs


def fit_global_coefficients(csv_files):
    """Fit one global (a1, b1) across all CSV files."""
    y_all = []
    u_all = []

    for file_path in csv_files:
        df, _ = read_csv(file_path)
        y = df["T_case"].values - df["T_ntc"].values
        u = df["Power_loss"].values
        y_all.append(y)
        u_all.append(u)

    y_concat = np.concatenate(y_all)
    u_concat = np.concatenate(u_all)

    a1, b1, *_ = estimate_linear_coeffs(y_concat, u_concat)
    return a1, b1
