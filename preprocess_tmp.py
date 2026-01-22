#!/usr/bin/env python3
"""
Preprocess script: mask image pixels where depth > threshold, generate depth visualization,
and create a concatenated mp4 video using ffmpeg.

Usage:
    .venv/bin/python preprocess_tmp.py --path Data/Barn/samples --depth_thresh 3.0
"""

import argparse
import subprocess
from pathlib import Path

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


def main():
    parser = argparse.ArgumentParser(description="Mask images by depth threshold and generate visualization video")
    parser.add_argument("--path", type=str, required=True, help="Dataset root (contains image/, depth/)")
    parser.add_argument("--depth_thresh", type=float, default=3.0, help="Depth threshold in meters")
    parser.add_argument("--masked_dir", type=str, default="images_depthmask", help="Output dir for masked images")
    parser.add_argument("--depth_vis_dir", type=str, default="depth_vis", help="Output dir for depth visualization")
    parser.add_argument("--staging_dir", type=str, default="_staging", help="Staging dir for ffmpeg (sequential frames)")
    parser.add_argument("--out_video", type=str, default="concat_rgb_mask_depth.mp4", help="Output video filename")
    parser.add_argument("--fps", type=int, default=15, help="Output video FPS")
    parser.add_argument("--skip_video", action="store_true", help="Skip video generation (images only)")
    args = parser.parse_args()

    root = Path(args.path)
    image_dir = root / "image"
    depth_dir = root / "depth"
    masked_dir = root / args.masked_dir
    depth_vis_dir = root / args.depth_vis_dir
    staging_dir = root / args.staging_dir
    out_video = root / args.out_video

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
    print(f"Depth threshold: {args.depth_thresh}m")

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

        # Create mask: pixels where depth > threshold
        mask = np.isfinite(depth) & (depth > args.depth_thresh)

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
