"""ModelZoo custom_data_prep_script: raw MOSFET CSVs -> files/ + annotations/ (45-col residue dataset).

Use variables: [1..43] in config.yaml; column 0 (Linear_model_output) is not a model input.
"""
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

_TOOLS = _HERE / "data_processing_tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import extract_linear_model   # noqa: E402
import build_dataset          # noqa: E402
import write_samples          # noqa: E402
import settings               # noqa: E402


def _banner(msg):
    print(f"[mosfet_temp] {msg}", flush=True)


def main(dataset_dir):
    dataset_dir = str(dataset_dir)
    dataset_path = Path(dataset_dir)

    _banner("starting MOSFET temperature data preprocessing")

    output_subdir = dataset_path / settings.FILES_SUBDIR
    csv_files = sorted(
        p for p in dataset_path.rglob("*.csv")
        if p.is_file()
        and output_subdir not in p.parents
        and settings.FILES_SUBDIR not in p.relative_to(dataset_path).parts[:-1]
        and settings.ANNOTATIONS_SUBDIR not in p.relative_to(dataset_path).parts[:-1]
    )
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found under {dataset_dir}. "
            "Expecting raw MOSFET temperature CSVs (T_case, T_ntc, Power_loss + meta row)."
        )
    _banner(f"found {len(csv_files)} raw CSV file(s)")

    _banner("fitting global linear model (a1, b1) across all files")
    a1, b1 = extract_linear_model.fit_global_coefficients(csv_files)
    _banner(f"global coefficients: a1 = {a1:.6f}, b1 = {b1:.6f}")

    _banner("building 43-feature residue frames")
    samples_by_file = build_dataset.build_all_samples(csv_files, a1, b1)
    total = sum(len(v) for v in samples_by_file.values())
    _banner(f"built {total} sample(s) across {len(samples_by_file)} file(s)")

    out_dir = dataset_path / settings.FILES_SUBDIR
    counts = write_samples.write_sample_csvs(samples_by_file, out_dir)
    _banner(f"wrote {len(counts)} CSV(s) to {out_dir}")
    write_samples.write_annotations(counts.keys(), dataset_path / settings.ANNOTATIONS_SUBDIR)
    _banner("wrote annotations/ (file_list + instances_{train,val,test}_list.txt)")

    _banner("MOSFET temperature preprocessing complete")
    return counts


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python mosfet_temp_data_ops.py <dataset_dir>", file=sys.stderr)
        sys.exit(1)
    main(sys.argv[1])
