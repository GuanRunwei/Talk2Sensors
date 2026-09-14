#!/usr/bin/env python3
"""
Fix KITTI-style calib: copy P2 values into P0 when P0 is zero.

Context: Some datasets (e.g., TJ4D) provide P0 as all-zeros while images
come from image_2 with a valid P2. Downstream loaders that derive transforms
from P0 will fail due to singular matrices. This script updates calib files
in-place so that P0 matches P2.

IMPORTANT: Regenerate your infos .pkl after running this, since pkl stores
calibration matrices extracted at conversion time.

Usage:
  python tools/fix_calib_p0_from_p2.py --root ./data/TJ4D/lidar --apply

Options:
  --subdirs training,testing   Which split dirs to scan (default both)
  --calib-dir calib            Name of calib directory under each split
  --dry-run                    Show intended changes without writing
  --apply                      Actually write changes
  --only-if-zero               Only overwrite P0 if all zeros (default)
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple


def parse_line_values(line: str) -> Tuple[str, str]:
    """Split calib line into key (e.g., 'P0') and value string after colon."""
    if ':' not in line:
        return line.strip(), ''
    key, rest = line.split(':', 1)
    return key.strip(), rest.strip()


def values_all_zero(values_str: str, tol: float = 0.0) -> bool:
    parts = values_str.split()
    if not parts:
        return True
    try:
        return all(abs(float(p)) <= tol for p in parts)
    except ValueError:
        # Non-numeric content; treat as not-zero to avoid overwriting
        return False


def fix_file(path: Path, dry_run: bool, only_if_zero: bool) -> bool:
    """Return True if modified."""
    text = path.read_text(encoding='utf-8')
    lines = text.splitlines()
    p0_idx = p2_idx = None
    for i, ln in enumerate(lines):
        key, _ = parse_line_values(ln)
        if key == 'P0':
            p0_idx = i
        elif key == 'P2':
            p2_idx = i
    if p0_idx is None or p2_idx is None:
        return False

    _, p0_vals = parse_line_values(lines[p0_idx])
    _, p2_vals = parse_line_values(lines[p2_idx])

    if only_if_zero and not values_all_zero(p0_vals):
        return False

    new_p0 = f"P0: {p2_vals}"
    if lines[p0_idx].strip() == new_p0:
        return False

    if dry_run:
        print(f"[DRY] {path}:\n  OLD: {lines[p0_idx]}\n  NEW: {new_p0}")
        return False

    lines[p0_idx] = new_p0
    path.write_text("\n".join(lines) + "\n", encoding='utf-8')
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description='Copy P2 values into P0 for KITTI calib if P0 is zero.')
    ap.add_argument('--root', required=True, type=Path, help='KITTI-style dataset root (has training/, testing/)')
    ap.add_argument('--subdirs', type=str, default='training,testing', help='Comma-separated splits to process')
    ap.add_argument('--calib-dir', type=str, default='calib', help='Calib dir name under each split')
    ap.add_argument('--dry-run', action='store_true', help='Preview changes without writing files')
    ap.add_argument('--apply', action='store_true', help='Write changes to files')
    ap.add_argument('--only-if-zero', action='store_true', default=True, help='Only overwrite when P0 is all zeros')
    args = ap.parse_args()

    if not args.dry_run and not args.apply:
        print('No-op: specify --apply to write changes, or --dry-run to preview.')
        return 0

    root = args.root.resolve()
    splits = [s.strip() for s in args.subdirs.split(',') if s.strip()]
    total = changed = missing = 0
    for sp in splits:
        calib_dir = root / sp / args.calib_dir
        if not calib_dir.exists():
            print(f"[WARN] Missing: {calib_dir}")
            missing += 1
            continue
        for f in sorted(calib_dir.glob('*.txt')):
            total += 1
            try:
                modified = fix_file(f, dry_run=args.dry_run, only_if_zero=args.only_if_zero)
                if modified:
                    changed += 1
            except Exception as e:
                print(f"[ERROR] {f}: {e}")

    print('\nSummary:')
    print(f"  Scanned files: {total}")
    print(f"  Modified:     {changed}")
    print(f"  Missing dirs: {missing}")
    if args.apply:
        print('\nDone. Please re-run data conversion to regenerate infos .pkl.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

