#!/usr/bin/env python3
"""
Preprocess script: mask image pixels where depth > threshold, generate depth visualization,
and create a concatenated mp4 video using ffmpeg.

Usage:
    # Sensor depth (default depth folder, absolute threshold)
    python preprocess_depthmask.py --path Data/Barn/samples --depth_thresh 3.0
    
    # Metric3D depth with absolute threshold
    python preprocess_depthmask.py --path Data/Barn/samples --depth_folder metric3d --mask_mode absolute --depth_thresh 8.0
    
    # Metric3D depth with percentile threshold (adaptive per-frame)
    python preprocess_depthmask.py --path Data/Barn/samples --depth_folder metric3d --mask_mode percentile --mask_percentile 0.98
    
    # Metric3D depth with median-based threshold
    python preprocess_depthmask.py --path Data/Barn/samples --depth_folder metric3d --mask_mode median --median_ratio 2.0
"""

import argparse
import subprocess
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def load_depth(path: Path) -> np.ndarray:
    """Load depth image (sensor depth in meters as float32)."""
    if path.suffix == ".npz":
        data = np.load(str(path))['arr_0'].astype(np.float32)
        if data.ndim == 3 and data.shape[0] in [1, 3]:
            data = data.transpose((1, 2, 0))
        return data.squeeze()
    elif path.suffix == ".npy":
        data = np.load(str(path)).astype(np.float32)
        if data.ndim == 3 and data.shape[0] in [1, 3]:
            data = data.transpose((1, 2, 0))
        return data.squeeze()
    else:
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise FileNotFoundError(f"Cannot read depth: {path}")
        return depth.astype(np.float32)


def load_image(path: Path) -> np.ndarray:
    """Load BGR image."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def depth_to_jet(depth: np.ndarray) -> np.ndarray:
    """Convert depth to JET colormap (per-frame auto min/max normalization)."""
    valid = np.isfinite(depth) & (depth > 0)
    if valid.sum() == 0:
        return np.zeros((*depth.shape, 3), dtype=np.uint8)
    
    d_min, d_max = depth[valid].min(), depth[valid].max()
    if d_max - d_min < 1e-6:
        d_max = d_min + 1.0  # avoid division by zero
    
    norm = np.clip((depth - d_min) / (d_max - d_min), 0, 1)
    norm = (norm * 255).astype(np.uint8)
    jet = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    # Mark invalid pixels as black
    jet[~valid] = 0
    return jet


def compute_mask_threshold(depth: np.ndarray, args) -> Optional[float]:
    """
    Compute per-frame threshold for masking far depths.
    
    Args:
        depth: (H, W) depth map
        args: argparse args containing mask_mode, depth_thresh, mask_percentile, median_ratio
    
    Returns:
        Threshold value, or None if no valid depth pixels
    """
    valid = np.isfinite(depth) & (depth > 0)
    if valid.sum() == 0:
        return None
    
    if args.mask_mode == "absolute":
        return float(args.depth_thresh)
    
    d = depth[valid].astype(np.float32)
    
    if args.mask_mode == "percentile":
        q = float(args.mask_percentile)
        q = min(max(q, 0.0), 1.0)  # Clamp to [0, 1]
        return float(np.quantile(d, q))
    
    if args.mask_mode == "median":
        med = float(np.median(d))
        return float(med * args.median_ratio)
    
    raise ValueError(f"Unknown mask_mode: {args.mask_mode}")


def main():
    parser = argparse.ArgumentParser(description="Mask images by depth threshold and generate visualization video")
    parser.add_argument("--path", type=str, required=True, help="Dataset root (contains image/, <depth_folder>/)")
    parser.add_argument("--depth_folder", type=str, default="depth", help="Depth folder name (e.g., 'depth', 'metric3d')")
    
    # Masking mode and thresholds
    parser.add_argument(
        "--mask_mode",
        type=str,
        default="absolute",
        choices=["absolute", "percentile", "median"],
        help="How to compute masking threshold per frame (default: absolute)",
    )
    parser.add_argument(
        "--depth_thresh",
        type=float,
        default=3.0,
        help="Depth threshold in meters (used in 'absolute' mode)",
    )
    parser.add_argument(
        "--mask_percentile",
        type=float,
        default=0.95,
        help="Mask depths larger than this quantile (used in 'percentile' mode)",
    )
    parser.add_argument(
        "--median_ratio",
        type=float,
        default=1.0,
        help="Threshold = median(depth) * median_ratio (used in 'median' mode)",
    )
    
    parser.add_argument("--masked_dir", type=str, default="images_depthmask", help="Output dir for masked images")
    parser.add_argument("--depth_vis_dir", type=str, default="depth_vis", help="Output dir for depth visualization")
    parser.add_argument("--staging_dir", type=str, default="_staging", help="Staging dir for ffmpeg (sequential frames)")
    parser.add_argument("--out_video", type=str, default=None, help="Output video filename (default: auto-generated from depth_folder)")
    parser.add_argument("--fps", type=int, default=15, help="Output video FPS")
    parser.add_argument("--skip_video", action="store_true", help="Skip video generation (images only)")
    args = parser.parse_args()

    root = Path(args.path)
    image_dir = root / "image"
    depth_dir = root / args.depth_folder
    
    # Auto-generate suffix for default output names (similar to preprocess_pts.py)
    suffix = f"_d{args.depth_thresh}" if args.depth_thresh > 0 else ""
    
    # Apply suffix only when using default names
    masked_dir_name = args.masked_dir
    if args.masked_dir == "images_depthmask" and suffix:
        masked_dir_name = f"images_depthmask{suffix}"
    
    # Generate default output video name based on depth_folder
    if args.out_video is None:
        out_video_name = f"concat_rgb_mask_{args.depth_folder}{suffix}.mp4"
    else:
        out_video_name = args.out_video
    
    masked_dir = root / masked_dir_name
    depth_vis_dir = root / args.depth_vis_dir
    staging_dir = root / args.staging_dir
    out_video = root / out_video_name

    # Create output directories
    masked_dir.mkdir(parents=True, exist_ok=True)
    depth_vis_dir.mkdir(parents=True, exist_ok=True)
    (staging_dir / "image").mkdir(parents=True, exist_ok=True)
    (staging_dir / "masked").mkdir(parents=True, exist_ok=True)
    (staging_dir / "depth_vis").mkdir(parents=True, exist_ok=True)

    # Get sorted image files
    image_files = sorted(image_dir.glob("*.png"))
    if not image_files:
        image_files = sorted(image_dir.glob("*.jpg"))
    if not image_files:
        print(f"No images found in {image_dir}")
        return

    print(f"Found {len(image_files)} images in {image_dir}")
    if args.mask_mode == "absolute":
        print(f"Mask mode: absolute, threshold: {args.depth_thresh}m")
    elif args.mask_mode == "percentile":
        print(f"Mask mode: percentile, quantile: {args.mask_percentile}")
    elif args.mask_mode == "median":
        print(f"Mask mode: median, ratio: {args.median_ratio}")

    processed = 0
    skipped = 0
    frame_idx = 0

    for img_path in image_files:
        basename = img_path.name
        depth_path = depth_dir / basename

        if not depth_path.exists():
            # Try other extensions (common depth formats)
            for ext in [".npz", ".npy", ".png", ".pgm"]:
                alt_path = depth_dir / (img_path.stem + ext)
                if alt_path.exists():
                    depth_path = alt_path
                    break

        if not depth_path.exists():
            print(f"  [SKIP] No depth for {basename}")
            skipped += 1
            continue

        # Load image and depth
        img_bgr = load_image(img_path)
        depth = load_depth(depth_path)

        # Compute per-frame threshold
        thr = compute_mask_threshold(depth, args)
        if thr is None:
            print(f"  [SKIP] No valid depth for {basename}")
            skipped += 1
            continue

        # Create mask: pixels where depth > threshold
        mask = np.isfinite(depth) & (depth > 0) & (depth > thr)

        # Apply mask (set to black)
        img_masked = img_bgr.copy()
        img_masked[mask] = 0

        # Generate depth visualization (JET, per-frame auto)
        depth_jet = depth_to_jet(depth)

        # Save outputs
        masked_out = masked_dir / basename
        depth_vis_out = depth_vis_dir / basename
        cv2.imwrite(str(masked_out), img_masked)
        cv2.imwrite(str(depth_vis_out), depth_jet)

        # Copy/symlink to staging with sequential numbering for ffmpeg
        seq_name = f"{frame_idx:05d}.png"
        cv2.imwrite(str(staging_dir / "image" / seq_name), img_bgr)
        cv2.imwrite(str(staging_dir / "masked" / seq_name), img_masked)
        cv2.imwrite(str(staging_dir / "depth_vis" / seq_name), depth_jet)

        processed += 1
        frame_idx += 1

        if processed % 50 == 0:
            print(f"  Processed {processed} images...")

    print(f"\nDone: {processed} processed, {skipped} skipped")
    print(f"  Masked images -> {masked_dir}")
    print(f"  Depth vis     -> {depth_vis_dir}")

    if args.skip_video:
        print("Skipping video generation (--skip_video)")
        return

    if processed == 0:
        print("No frames to create video")
        return

    # Get frame size from first staging image
    first_frame = cv2.imread(str(staging_dir / "image" / "00000.png"))
    H, W = first_frame.shape[:2]

    print(f"\nGenerating video: {out_video}")
    print(f"  Frame size: {W}x{H}, FPS: {args.fps}, Frames: {frame_idx}")

    # Use ffmpeg to create hstack video
    # filter: hstack 3 inputs horizontally, then pad to even dimensions (required by libx264)
    filter_complex = "[0][1][2]hstack=inputs=3,pad=ceil(iw/2)*2:ceil(ih/2)*2"
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-framerate", str(args.fps),
        "-i", str(staging_dir / "image" / "%05d.png"),
        "-framerate", str(args.fps),
        "-i", str(staging_dir / "masked" / "%05d.png"),
        "-framerate", str(args.fps),
        "-i", str(staging_dir / "depth_vis" / "%05d.png"),
        "-filter_complex", filter_complex,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        str(out_video),
    ]

    print(f"  Running: {' '.join(ffmpeg_cmd[:6])} ...")
    result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)

    if result.returncode == 0:
        print(f"\nVideo saved: {out_video}")
    else:
        print(f"\nFFmpeg failed (exit {result.returncode}):")
        print(result.stderr[-2000:] if len(result.stderr) > 2000 else result.stderr)


if __name__ == "__main__":
    main()
