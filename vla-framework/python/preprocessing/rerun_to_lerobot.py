import argparse
from pathlib import Path

from rerun_lerobot.lerobot.export import convert_rrd_dataset_to_lerobot
from rerun_lerobot.lerobot.types import (
    LeRobotConversionConfig,
    VideoSpec,
)

videos = [
    VideoSpec(
        key="camera_hand",
        path="/camera_hand/color",
    ),
    VideoSpec(
        key="camera_chest",
        path="/camera_chest/color",
    ),
    VideoSpec(
        key="camera_top",
        path="/camera_top/color",
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Rerun recordings to a LeRobot dataset.")
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        default=Path("/home/robot/robotics-final-project/vla-framework/dataset"),
        help="Base directory containing rerun_recordings and lerobot_dataset.",
    )
    parser.add_argument(
        "--repo_id",
        default="advanced-control/piper_pickup_mug_to_tray",
        help="Dataset repository ID (namespace/name).",
    )
    parser.add_argument("--fps", type=int, default=15, help="Output dataset frames per second.")
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps must be a positive integer")

    rrd_dir = args.dataset_dir / "rerun_recordings" / args.repo_id
    output_dir = args.dataset_dir / "lerobot_dataset" / args.repo_id
    config = LeRobotConversionConfig(
        fps=args.fps,
        index_column="log_time",
        action="/joint_cmd/positions:Scalars:scalars",
        state=[
            "/joint_states/positions:Scalars:scalars",
            "/pour_done:Scalars:scalars",
        ],
        task=None,
        videos=videos,
    )

    convert_rrd_dataset_to_lerobot(
        rrd_dir=rrd_dir,
        output_dir=output_dir,
        dataset_name="rerun_to_lerobot_conversion",
        repo_id=args.repo_id,
        config=config,
    )


if __name__ == "__main__":
    main()
