"""Write per-file sample CSVs and split annotation lists."""
import numpy as np
from pathlib import Path

import settings as S

NL = chr(10)


def _header():
    cols = ["Linear_model_output"]
    cols += [f"T_ntc_{i}" for i in range(S.TEMP_FRAME_SIZE)]
    cols += [f"Power_loss_{i}" for i in range(S.POWER_FRAME_SIZE)]
    cols += ["Ambient_temperature", "Coolant_temperature", "Coolant_flow_rate_L_min", "Target"]
    return ",".join(cols)


def write_sample_csvs(samples_by_file, out_dir):
    """Write one CSV per stem to out_dir; return row counts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("class_*.csv"):
        stale.unlink()

    counts = {}
    for stem, samples in samples_by_file.items():
        out_path = out_dir / f"{stem}.csv"
        if not samples:
            out_path.write_text(_header() + "\n")
            counts[stem] = 0
            continue
        data = np.stack([np.asarray(s["row"], dtype=np.float64).reshape(-1) for s in samples], axis=0)
        np.savetxt(out_path, data, delimiter=",", fmt="%.8g", header=_header(), comments="")
        counts[stem] = data.shape[0]
    return counts


def write_annotations(stems, ann_dir):
    """Write file_list.txt and instances_{train,val,test}_list.txt from stems class_<N>_<split>."""
    ann_dir = Path(ann_dir)
    ann_dir.mkdir(parents=True, exist_ok=True)
    names = sorted(stems, key=lambda t: int(t.split("_")[1]))
    (ann_dir / "file_list.txt").write_text(NL.join(f"{n}.csv" for n in names))
    for split in ("train", "val", "test"):
        sel = [f"{n}.csv" for n in names if n.endswith("_" + split)]
        (ann_dir / f"{S.ANNOTATION_PREFIX}_{split}_list.txt").write_text(NL.join(sel))
