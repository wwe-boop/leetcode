import argparse
import json
from pathlib import Path
import numpy as np

# Reuse project modules
import sys
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / 'leo_nav_pinn'))

from src.utils.improved_data_generator import ImprovedDataGenerator


def save_npz(split_dir: Path, data_dict: dict, filename: str = 'dataset.npz'):
    split_dir.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for key in ['observations', 'ground_truth', 'timestamps', 'imu_data',
                'pseudoranges', 'sat_positions']:
        if key in data_dict:
            arrays[key] = data_dict[key].astype(np.float32)
    arrays['num_samples'] = np.array([len(data_dict.get('observations', []))], dtype=np.int64)
    np.savez_compressed(split_dir / filename, **arrays)

    norm = data_dict.get('normalization', {})
    norm_json = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in norm.items()}
    (split_dir / 'normalization.json').write_text(json.dumps(norm_json, indent=2))

    meta = {
        'keys': list(arrays.keys()),
        'shapes': {k: list(v.shape) for k, v in arrays.items() if isinstance(v, np.ndarray)},
    }
    (split_dir / 'meta.json').write_text(json.dumps(meta, indent=2))


def main():
    parser = argparse.ArgumentParser(description='Create synthetic train/val dataset into data folder')
    parser.add_argument('--out', type=str, default='data', help='Output root folder')
    parser.add_argument('--train_per_scale', type=int, default=20)
    parser.add_argument('--val_per_scale', type=int, default=8)
    parser.add_argument('--train_scales', type=int, nargs='+', default=[500, 1000])
    parser.add_argument('--val_scales', type=int, nargs='+', default=[750, 1500])
    parser.add_argument('--train_duration', type=int, default=60)
    parser.add_argument('--val_duration', type=int, default=45)
    parser.add_argument('--min_sats', type=int, default=4)
    parser.add_argument('--seed_train', type=int, default=42)
    parser.add_argument('--seed_val', type=int, default=123)
    args = parser.parse_args()

    out_root = Path(args.out)
    train_dir = out_root / 'train'
    val_dir = out_root / 'val'

    # Train split
    np.random.seed(args.seed_train)
    gen = ImprovedDataGenerator()
    train = gen.generate_multi_scale_training_data(
        num_trajectories_per_scale=args.train_per_scale,
        scales=args.train_scales,
        duration=args.train_duration,
        min_satellites=args.min_sats,
    )
    save_npz(train_dir, train, 'dataset.npz')

    # Val split (independent seed)
    np.random.seed(args.seed_val)
    gen_val = ImprovedDataGenerator()
    val = gen_val.generate_multi_scale_training_data(
        num_trajectories_per_scale=args.val_per_scale,
        scales=args.val_scales,
        duration=args.val_duration,
        min_satellites=args.min_sats,
    )
    save_npz(val_dir, val, 'dataset.npz')

    print(f"Saved train -> {train_dir}, val -> {val_dir}")


if __name__ == '__main__':
    main()

