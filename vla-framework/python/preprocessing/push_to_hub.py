import argparse
from pathlib import Path

from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload a local LeRobot dataset to the Hub.")
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        default=Path("/home/robot/robotics-final-project/vla-framework/dataset"),
        help="Base directory containing lerobot_dataset.",
    )
    parser.add_argument(
        "--repo_id",
        default="advanced-control/piper_test",
        help="Dataset repository ID (namespace/name).",
    )
    args = parser.parse_args()

    dataset = LeRobotDataset(
        repo_id=args.repo_id,
        root=args.dataset_dir / "lerobot_dataset" / args.repo_id,
    )
    dataset.push_to_hub()


if __name__ == "__main__":
    main()
