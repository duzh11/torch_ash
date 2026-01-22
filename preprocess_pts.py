#!/usr/bin/env python3
"""
Preprocess script: project all depth maps to 3D world coordinates and export as PLY.

Usage:
    python preprocess_pts.py --path Data/Barn/samples --depth_type sensor --depth_thresh 3.0
    python preprocess_pts.py --path Data/scan24/samples --depth_thresh 0 --stride 2 --vis
"""

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

# ============================================================================
# Loading utilities (minimal subset from demo/data_provider.py)
# ============================================================================


def get_image_files(path: Path, folders: List[str], exts: List[str]) -> List[Path]:
    """Find image files in specified folders with given extensions."""
    for folder in folders:
        folder_path = path / folder
        if not folder_path.exists():
            continue
        for ext in exts:
            files = sorted(folder_path.glob(f"*.{ext}"))
            if len(files) > 0:
                return files
    raise ValueError(f"No images found in {path} with folders={folders}, exts={exts}")


def load_depth(path: Path) -> np.ndarray:
    """
    Load depth image as float32 array.
    Supports: .npz, .npy, .png, .pgm
    """
    if path.suffix == ".npz":
        data = np.load(str(path))["arr_0"].astype(np.float32)
        if data.ndim == 3 and data.shape[0] in [1, 3]:
            data = data.transpose((1, 2, 0))
        return data.squeeze()
    elif path.suffix == ".npy":
        data = np.load(str(path)).astype(np.float32)
        if data.ndim == 3 and data.shape[0] in [1, 3]:
            data = data.transpose((1, 2, 0))
        return data.squeeze()
    else:
        # .png, .pgm, etc.
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise FileNotFoundError(f"Cannot read depth: {path}")
        return depth.astype(np.float32)


def load_image(path: Path) -> np.ndarray:
    """Load RGB image as float32 array in [0, 1]."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    # BGR -> RGB, normalize to [0, 1]
    return img[..., ::-1].astype(np.float32) / 255.0


def find_depth_file(
    image_path: Path, depth_dir: Path, exts: List[str] = [".png", ".pgm", ".npz", ".npy"]
) -> Optional[Path]:
    """
    Find corresponding depth file for an image.
    Tries same basename with various extensions.
    """
    stem = image_path.stem
    for ext in exts:
        candidate = depth_dir / (stem + ext)
        if candidate.exists():
            return candidate
    return None


# ============================================================================
# Back-projection
# ============================================================================


def backproject_depth(
    depth: np.ndarray,
    intrinsic: np.ndarray,
    pose: np.ndarray,
    depth_scale: float = 1.0,
    stride: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Back-project depth map to 3D world coordinates.

    Args:
        depth: (H, W) depth map in raw pixel values
        intrinsic: (3, 3) camera intrinsic matrix
        pose: (4, 4) camera-to-world transformation
        depth_scale: multiplier to convert depth pixels to meters
        stride: pixel sampling stride (1 = all pixels, 2 = every other, etc.)

    Returns:
        points_world: (N, 3) 3D points in world coordinates
        pixel_indices: (N, 2) corresponding (row, col) indices for RGB lookup
    """
    H, W = depth.shape

    # Create pixel grid with stride
    vv, uu = np.meshgrid(
        np.arange(0, H, stride), np.arange(0, W, stride), indexing="ij"
    )
    uu = uu.flatten().astype(np.float32)
    vv = vv.flatten().astype(np.float32)

    # Sample depth at strided pixels
    depth_sampled = depth[vv.astype(int), uu.astype(int)] * depth_scale

    # Homogeneous pixel coordinates: (N, 3) as [u, v, 1]
    pixels_hom = np.stack([uu, vv, np.ones_like(uu)], axis=-1)  # (N, 3)

    # Back-project to camera coordinates: X_c = d * K^-1 * [u, v, 1]^T
    K_inv = np.linalg.inv(intrinsic)
    rays_cam = pixels_hom @ K_inv.T  # (N, 3)
    points_cam = rays_cam * depth_sampled[:, None]  # (N, 3)

    # Transform to world coordinates: X_w = R * X_c + t
    R = pose[:3, :3]
    t = pose[:3, 3]
    points_world = points_cam @ R.T + t  # (N, 3)

    # Return pixel indices for RGB lookup
    pixel_indices = np.stack([vv.astype(int), uu.astype(int)], axis=-1)

    return points_world, pixel_indices


# ============================================================================
# Main
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Project depth maps to 3D point cloud and export PLY"
    )
    parser.add_argument(
        "--path", type=str, required=True, help="Dataset root (contains image/, depth/)"
    )
    parser.add_argument(
        "--depth_type",
        type=str,
        default="sensor",
        choices=["sensor", "learned"],
        help="Depth type: sensor (depth/) or learned (omni_depth/)",
    )
    parser.add_argument(
        "--depth_thresh",
        type=float,
        default=0.0,
        help="Discard points with depth > thresh (0 = no filter)",
    )
    parser.add_argument(
        "--depth_min",
        type=float,
        default=0.0,
        help="Discard points with depth < min (0 = no filter)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Pixel sampling stride (1=all, 2=1/4 pixels, 4=1/16, etc.)",
    )
    parser.add_argument(
        "--max_points",
        type=int,
        default=0,
        help="Random downsample to max points (0 = no limit)",
    )
    parser.add_argument(
        "--out_ply",
        type=str,
        default=None,
        help="Output PLY path (default: {path}/points.ply)",
    )
    parser.add_argument(
        "--vis", action="store_true", help="Visualize point cloud with Open3D"
    )
    parser.add_argument(
        "--no_color", action="store_true", help="Skip RGB color (faster)"
    )
    args = parser.parse_args()

    root = Path(args.path)

    # --- Load intrinsic and poses ---
    intrinsic_path = root / "intrinsic.txt"
    poses_path = root / "poses.txt"
    if not intrinsic_path.exists():
        raise FileNotFoundError(f"Missing {intrinsic_path}")
    if not poses_path.exists():
        raise FileNotFoundError(f"Missing {poses_path}")

    intrinsic = np.loadtxt(intrinsic_path).reshape(3, 3)
    poses_all = np.loadtxt(poses_path).reshape(-1, 4, 4)
    print(f"Intrinsic:\n{intrinsic}")
    print(f"Loaded {len(poses_all)} poses from {poses_path}")

    # --- Find image and depth files ---
    image_files = get_image_files(root, folders=["image", "color"], exts=["png", "jpg"])
    print(f"Found {len(image_files)} images in {root}")

    if args.depth_type == "sensor":
        depth_folder = "depth"
        depth_scale_default = 1.0  # Barn uses meters directly (scale=1.0 in data_provider)
    else:
        depth_folder = "omni_depth"
        depth_scale_default = None  # Will load from depth_scales.txt

    depth_dir = root / depth_folder
    if not depth_dir.exists():
        raise FileNotFoundError(
            f"Depth folder not found: {depth_dir}\n"
            f"Make sure the dataset has a '{depth_folder}/' directory."
        )

    # Load per-frame depth scales for learned depth
    if args.depth_type == "learned":
        scales_path = root / "depth_scales.txt"
        if not scales_path.exists():
            raise FileNotFoundError(f"Missing {scales_path} for learned depth")
        depth_scales = np.loadtxt(scales_path)
        print(f"Loaded {len(depth_scales)} depth scales")
    else:
        depth_scales = None

    # --- Process frames ---
    all_points = []
    all_colors = []
    skipped = 0

    pbar = tqdm(image_files, desc="Processing frames")
    for img_path in pbar:
        # Get frame index from filename (e.g., "00012.png" -> 12)
        try:
            frame_idx = int(img_path.stem)
        except ValueError:
            print(f"  [SKIP] Cannot parse frame index from {img_path.name}")
            skipped += 1
            continue

        # Check pose validity
        if frame_idx >= len(poses_all):
            print(f"  [SKIP] Frame {frame_idx} exceeds pose count {len(poses_all)}")
            skipped += 1
            continue

        pose = poses_all[frame_idx]
        if np.isinf(pose).any() or np.isnan(pose).any():
            print(f"  [SKIP] Invalid pose for frame {frame_idx}")
            skipped += 1
            continue

        # Find depth file
        depth_path = find_depth_file(img_path, depth_dir)
        if depth_path is None:
            pbar.set_postfix(skip=f"no depth for {img_path.stem}")
            skipped += 1
            continue

        # Load depth
        depth = load_depth(depth_path)
        if depth_scales is not None:
            depth_scale = depth_scales[frame_idx]
        else:
            depth_scale = depth_scale_default

        # Back-project to world coordinates
        points, pixel_indices = backproject_depth(
            depth, intrinsic, pose, depth_scale=depth_scale, stride=args.stride
        )

        # Build validity mask
        depth_sampled = depth[pixel_indices[:, 0], pixel_indices[:, 1]] * depth_scale
        valid = np.isfinite(depth_sampled) & (depth_sampled > 0)

        if args.depth_min > 0:
            valid &= depth_sampled >= args.depth_min
        if args.depth_thresh > 0:
            valid &= depth_sampled <= args.depth_thresh

        points = points[valid]
        pixel_indices = pixel_indices[valid]

        if len(points) == 0:
            skipped += 1
            continue

        all_points.append(points)

        # Load RGB if needed
        if not args.no_color:
            rgb = load_image(img_path)
            colors = rgb[pixel_indices[:, 0], pixel_indices[:, 1]]
            all_colors.append(colors)

        pbar.set_postfix(pts=len(points), total=sum(len(p) for p in all_points))

    print(f"\nProcessed {len(image_files) - skipped} frames, skipped {skipped}")

    if len(all_points) == 0:
        print("No points collected. Check depth files and parameters.")
        return

    # --- Merge all points ---
    points = np.concatenate(all_points, axis=0)
    colors = np.concatenate(all_colors, axis=0) if all_colors else None
    print(f"Total points: {len(points)}")

    # --- Random downsample if requested ---
    if args.max_points > 0 and len(points) > args.max_points:
        print(f"Downsampling from {len(points)} to {args.max_points} points")
        indices = np.random.choice(len(points), args.max_points, replace=False)
        points = points[indices]
        if colors is not None:
            colors = colors[indices]

    # --- Export PLY ---
    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))

    if args.out_ply is None:
        suffix = f"_d{args.depth_thresh}" if args.depth_thresh > 0 else ""
        suffix += f"_s{args.stride}" if args.stride > 1 else ""
        out_ply = root / f"points{suffix}.ply"
    else:
        out_ply = Path(args.out_ply)

    o3d.io.write_point_cloud(str(out_ply), pcd)
    print(f"Saved: {out_ply}")

    # --- Visualize if requested ---
    if args.vis:
        print("Opening Open3D visualizer...")
        o3d.visualization.draw_geometries([pcd])


if __name__ == "__main__":
    main()
