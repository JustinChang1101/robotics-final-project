import argparse
import json
import shutil
import subprocess
from pathlib import Path


def count_frames(path: Path) -> int:
    result = subprocess.check_output([
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-count_frames",
        "-show_entries", "stream=nb_read_frames",
        "-of", "default=nokey=1:noprint_wrappers=1",
        str(path),
    ], text=True).strip()
    return int(result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Resize videos in a LeRobot dataset.")
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        default=Path("/home/robot/robotics-final-project/vla-framework/dataset"),
        help="Base directory containing lerobot_dataset.",
    )
    parser.add_argument(
        "--repo_id",
        default="advanced-control/piper_pickup_mug_to_tray",
        help="Dataset repository ID (namespace/name).",
    )
    parser.add_argument("--width", type=int, default=640, help="Output video width in pixels.")
    parser.add_argument("--height", type=int, default=360, help="Output video height in pixels.")
    parser.add_argument("--crf", type=int, default=18, help="H.264 quality factor (0–51).")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Replace the original dataset after resizing and validation succeed.",
    )
    args = parser.parse_args()
    if args.width <= 0 or args.height <= 0:
        parser.error("--width and --height must be positive integers")
    if not 0 <= args.crf <= 51:
        parser.error("--crf must be between 0 and 51")

    source = args.dataset_dir / "lerobot_dataset" / args.repo_id
    target = source.parent / f"{source.name}_resized"
    backup = source.parent / f"{source.name}_backup"
    if target.exists():
        raise FileExistsError(f"Target already exists: {target}")
    if args.replace and (backup.exists() or backup.is_symlink()):
        raise FileExistsError(f"Backup already exists: {backup}")

    # Copy metadata and non-video data
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("*.mp4"))

    video_files = sorted((source / "videos").rglob("*.mp4"))
    if not video_files:
        raise RuntimeError("No MP4 files found")

    # Resize every video, preserving frame count and timestamps
    for index, src in enumerate(video_files, 1):
        dst = target / src.relative_to(source)
        dst.parent.mkdir(parents=True, exist_ok=True)

        print(f"[{index}/{len(video_files)}] {src.relative_to(source)}")

        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", str(src),
            "-map", "0:v:0",
            "-vf", f"scale={args.width}:{args.height}:flags=lanczos",
            "-fps_mode", "passthrough",
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", str(args.crf),
            "-pix_fmt", "yuv420p",
            "-an",
            str(dst),
        ], check=True)

        if count_frames(src) != count_frames(dst):
            raise RuntimeError(f"Frame count mismatch: {src}")

    # Update video feature metadata
    info_path = target / "meta" / "info.json"

    with info_path.open() as f:
        metadata = json.load(f)

    for key, feature in metadata["features"].items():
        if feature.get("dtype") != "video":
            continue

        names = feature.get("names")
        if names and len(names) == len(feature["shape"]):
            dims = dict(zip(names, feature["shape"]))
            dims["height"] = args.height
            dims["width"] = args.width
            feature["shape"] = [dims[name] for name in names]
        else:
            raise ValueError(f"Unknown video shape format: {key}")

        video_info = feature.setdefault("info", {})
        video_info["video.height"] = args.height
        video_info["video.width"] = args.width
        video_info["video.codec"] = "h264"
        video_info["video.pix_fmt"] = "yuv420p"

        # Remove stale encoding configuration
        for field in (
            "video.g", "video.crf", "video.preset",
            "video.fast_decode", "video.extra_options"
        ):
            video_info.pop(field, None)

    with info_path.open("w") as f:
        json.dump(metadata, f, indent=4)

    if args.replace:
        source.rename(backup)
        try:
            target.rename(source)
        except BaseException:
            backup.rename(source)
            raise
        shutil.rmtree(backup)
        target = source

    print(f"Completed: {target}")


if __name__ == "__main__":
    main()
