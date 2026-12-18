import numpy as np

from utils import read_csv
import settings as S


def build_samples_for_file(file_path, a1, b1):
    """Return (rows, meta, filename); each row is 45 columns: linear output, 43 features, residue."""
    df, meta = read_csv(file_path)
    ambient, coolant_temp, flow_rate, _ = meta

    t_ntc = df["T_ntc"].values.astype(float)
    t_case = df["T_case"].values.astype(float)
    power = df["Power_loss"].values.astype(float)

    y = t_case - t_ntc
    t_cn_hat = np.empty_like(y)
    t_cn_hat[0] = y[0]
    for k in range(1, len(y)):
        t_cn_hat[k] = a1 * t_cn_hat[k - 1] + b1 * power[k]
    t_lin_model = t_cn_hat + t_ntc

    num_frame = len(t_case)
    start = max(S.TEMP_FRAME_SIZE, S.POWER_FRAME_SIZE)

    rows = []
    for n in range(start, num_frame):
        temp_frame = t_ntc[n - S.TEMP_FRAME_SIZE + 1 : n + 1]
        power_frame = power[n - S.POWER_FRAME_SIZE + 1 : n + 1]
        residue = t_case[n] - t_lin_model[n]
        row = np.concatenate([
            [t_lin_model[n]],
            temp_frame,
            power_frame,
            [ambient, coolant_temp, flow_rate],
            [residue],
        ])
        rows.append(row)

    return rows, meta, file_path.name


def build_all_samples(csv_files, a1, b1):
    """Map output stem class_<N>_<split> to its list of sample dicts."""
    keyed = []
    for file_path in csv_files:
        _, meta = read_csv(file_path)
        keyed.append((meta[0], meta[1], meta[2], file_path))
    keyed.sort(key=lambda k: k[:3])

    samples_by_file = {}
    for idx, (_, _, _, file_path) in enumerate(keyed):
        rows, meta, filename = build_samples_for_file(file_path, a1, b1)
        stem = f"class_{idx}_{S.SPLIT_BY_CLASS[idx]}"
        samples_by_file[stem] = [
            {
                "row": np.asarray(row, dtype=np.float32),
                "meta": meta,
                "filename": filename,
            }
            for row in rows
        ]
    return samples_by_file
