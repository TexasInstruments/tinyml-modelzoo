"""
Turns a multi-setup few-shot dataset (annotations/<setup>/instances_{train,val,test}_list.txt next to one shared classes/)
into one independent dataset folder per setup, the layout FewShotTSDatasetClassification expects:

  <out_root>/<setup>/
    classes/       -> symlink to the source classes/ (use --copy to copy the files instead)
    annotations/
      instances_train_list.txt   source domain
      instances_val_list.txt     source domain
      instances_test_list.txt    target domain

Run: python split_setups.py /path/to/preprocessed_data /path/to/out_root [--copy]
Then point dataset.input_data_path at <out_root>/<setup> (one training run per setup).
"""
import argparse
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data_root', help='multi-setup dataset (classes/ + annotations/<setup>/)')
    parser.add_argument('out_root', help='parent folder that receives one dataset folder per setup')
    parser.add_argument('--copy', action='store_true', help='copy classes/ instead of symlinking it')
    args = parser.parse_args()

    root, out_root = Path(args.data_root).resolve(), Path(args.out_root).resolve()
    setups = sorted(d for d in (root / 'annotations').iterdir() if d.is_dir())
    if not setups:
        raise SystemExit(f'no per-setup folders in {root / "annotations"}')
    for setup in setups:
        target = out_root / setup.name
        (target / 'annotations').mkdir(parents=True, exist_ok=True)
        for list_file in setup.glob('*_list.txt'):
            shutil.copy2(list_file, target / 'annotations' / list_file.name)
        classes = target / 'classes'
        if not classes.exists():
            if args.copy:
                shutil.copytree(root / 'classes', classes)
            else:
                classes.symlink_to(root / 'classes', target_is_directory=True)
        print(f'{setup.name} -> {target}')


if __name__ == '__main__':
    main()
