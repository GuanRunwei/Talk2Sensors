import argparse
from pathlib import Path

import torch


def _matches_prefix(key, prefixes):
    """Return True if key starts with any prefix (handles module. prefixes)."""
    for prefix in prefixes:
        if key.startswith(prefix):
            return True
    return False


def pad_radar_linear_weights(state_dict, target_in_channels, prefixes):
    """Pad radar linear weights whose input dim is smaller than expected."""
    padded = []
    for key, tensor in state_dict.items():
        if (
            tensor.ndim != 2
            or not key.endswith("linear.weight")
            or not _matches_prefix(key, prefixes)
        ):
            continue
        in_channels = tensor.shape[1]
        if in_channels >= target_in_channels:
            continue
        pad_width = target_in_channels - in_channels
        zeros = tensor.new_zeros(tensor.shape[0], pad_width)
        state_dict[key] = torch.cat([tensor, zeros], dim=1)
        padded.append((key, in_channels, target_in_channels))
    return padded


def main():
    parser = argparse.ArgumentParser(
        description="Pad radar linear weights with extra zero columns."
    )
    parser.add_argument(
        "--src",
        required=True,
        help="Path to the fused checkpoint file that needs radar padding.",
    )
    parser.add_argument(
        "--dst",
        required=True,
        help="Output path for the padded checkpoint.",
    )
    parser.add_argument(
        "--target-in-channels",
        type=int,
        default=9,
        help="Expected radar linear input dimension after padding.",
    )
    parser.add_argument(
        "--radar-prefixes",
        nargs="+",
        default=("radar_", "module.radar_"),
        help="Prefixes that identify radar modules in the checkpoint.",
    )
    args = parser.parse_args()

    src_path = Path(args.src)
    dst_path = Path(args.dst)
    if not src_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {src_path}")

    checkpoint = torch.load(src_path, map_location="cpu")
    if "state_dict" not in checkpoint:
        raise KeyError(f"{src_path} does not contain a 'state_dict' entry")

    padded = pad_radar_linear_weights(
        checkpoint["state_dict"],
        target_in_channels=args.target_in_channels,
        prefixes=tuple(args.radar_prefixes),
    )

    if not padded:
        print("No radar linear layers required padding.")
    else:
        print("Padded the following radar weights:")
        for key, old_in, new_in in padded:
            print(f"  - {key}: {old_in} -> {new_in}")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, dst_path)
    print(f"Saved padded checkpoint to {dst_path}")


if __name__ == "__main__":
    main()


'''     
python tools/padding_radar_weights.py \
--src work_dirs/fused_checkpoints/lidar_radar_cam_fusion.pth \
--dst work_dirs/fused_checkpoints/lidar_radar_cam_fusion_padded.pth \
--target-in-channels 9
'''