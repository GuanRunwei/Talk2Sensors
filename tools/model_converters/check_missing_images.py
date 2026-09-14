#!/usr/bin/env python3
"""Check whether image files exist for a given VOD split."""
import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description='Scan a split list and report missing camera images.')
    parser.add_argument(
        '--dataset-root',
        default='data/vod/lidar',
        help='Root directory that contains training/image_2 etc.')
    parser.add_argument(
        '--split-file',
        default='data/vod/lidar/ImageSets/val.txt',
        help='Text file listing frame ids (one per line).')
    parser.add_argument(
        '--image-dir',
        default='training/image_2',
        help='Relative path (from dataset root) to image folder.')
    parser.add_argument(
        '--suffix',
        default='.png',
        help='Image suffix to check, defaults to KITTI-style .png.')
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.dataset_root)
    image_dir = root / args.image_dir
    split_path = Path(args.split_file)
    if not split_path.is_file():
        raise FileNotFoundError(f'Split file not found: {split_path}')
    if not image_dir.is_dir():
        raise FileNotFoundError(f'Image directory not found: {image_dir}')

    missing = []
    total = 0
    with split_path.open('r') as f:
        for line in f:
            token = line.strip()
            if not token:
                continue
            total += 1
            img_path = image_dir / f'{token}{args.suffix}'
            if not img_path.is_file():
                missing.append(str(img_path))

    if missing:
        print(f'Found {len(missing)} missing images out of {total} listed:')
        for path in missing:
            print(path)
    else:
        print(f'All {total} images listed in {split_path} exist under {image_dir}.')


if __name__ == '__main__':
    main()
