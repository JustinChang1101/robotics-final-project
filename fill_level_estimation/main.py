from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import yaml

from detection.fill_detector import FillDetector
from estimation.height_estimator import HeightEstimator
from estimation.temporal_filter import TemporalFilter
from control.pouring_controller import PouringController


CHEST_IMAGE_TOPIC = "/camera_chest/color/image_raw"


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def find_best(instances, class_name):
    candidates = [
        item for item in instances
        if item.class_name == class_name and item.mask is not None
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.confidence)


def create_chest_camera():
    """
    Create a ROS 2 subscriber for the chest camera.

    Returns:
        node: ROS 2 node that stores the latest BGR frame
        rclpy: imported ROS 2 Python module
    """
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
        from cv_bridge import CvBridge
    except ImportError as exc:
        raise RuntimeError(
            "Could not import ROS 2 image dependencies. "
            "Run this script in the ROS 2-enabled Pixi environment "
            "with rclpy, sensor_msgs, and cv_bridge available."
        ) from exc

    class ChestCameraNode(Node):
        def __init__(self):
            super().__init__("fill_level_estimation_chest_camera")
            self.bridge = CvBridge()
            self.latest_frame = None
            self.received_frames = 0

            self.subscription = self.create_subscription(
                Image,
                CHEST_IMAGE_TOPIC,
                self.image_callback,
                qos_profile_sensor_data,
            )

            self.get_logger().info(
                f"Subscribing to chest camera topic: {CHEST_IMAGE_TOPIC}"
            )

        def image_callback(self, msg):
            try:
                frame = self.bridge.imgmsg_to_cv2(
                    msg,
                    desired_encoding="bgr8",
                )
                self.latest_frame = frame
                self.received_frames += 1
            except Exception as exc:
                self.get_logger().error(
                    f"Failed to convert chest camera image: {exc}"
                )

    if not rclpy.ok():
        rclpy.init()

    node = ChestCameraNode()
    return node, rclpy


def draw_overlay(
    frame,
    cup,
    filled,
    estimate,
    display_ratio,
    target,
    enough,
    decision,
):
    output = frame.copy()

    if cup is not None:
        x1, y1, x2, y2 = cup.bbox_xyxy
        cv2.rectangle(output, (x1, y1), (x2, y2), (255, 180, 0), 2)
        cv2.putText(
            output,
            "cup",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 180, 0),
            2,
        )

    if filled is not None and filled.mask is not None:
        overlay = output.copy()
        overlay[filled.mask] = (40, 190, 70)
        output = cv2.addWeighted(output, 0.75, overlay, 0.25, 0)

    if estimate.valid and estimate.cup_top is not None:
        cv2.line(
            output,
            (estimate.cup_left, estimate.cup_top),
            (estimate.cup_right, estimate.cup_top),
            (0, 255, 255),
            2,
        )
        cv2.line(
            output,
            (estimate.cup_left, estimate.cup_bottom),
            (estimate.cup_right, estimate.cup_bottom),
            (255, 0, 0),
            2,
        )
        if estimate.surface_y is not None:
            cv2.line(
                output,
                (estimate.cup_left, estimate.surface_y),
                (estimate.cup_right, estimate.surface_y),
                (0, 0, 255),
                2,
            )

    if display_ratio is None:
        level_text = "Fill: unavailable"
    else:
        level_text = f"Fill (peak): {display_ratio * 100:.1f}%"

    cv2.putText(
        output, level_text, (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3,
    )
    cv2.putText(
        output, level_text, (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 1,
    )

    status_text = f"Decision: {decision.status}"
    cv2.putText(
        output, status_text, (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3,
    )
    cv2.putText(
        output, status_text, (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 1,
    )

    enough_text = (
        f"Target: {target * 100:.1f}% | Enough: {str(enough).lower()}"
    )
    cv2.putText(
        output, enough_text, (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3,
    )
    cv2.putText(
        output, enough_text, (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 1,
    )

    return output


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Estimate container fill level from a video, "
            "OpenCV camera, or ROS 2 chest camera."
        )
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
    )
    parser.add_argument(
        "--source",
        default=None,
        help=(
            "Input source: 'chest' for the ROS 2 chest camera, "
            "an integer for an OpenCV camera index, or a video path."
        ),
    )
    parser.add_argument(
        "--target",
        type=float,
        default=None,
        help="Override target fill ratio, for example 0.8.",
    )
    parser.add_argument(
        "--stop-latency",
        type=float,
        default=0.0,
        help="Estimated stop-command latency in seconds.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    source = args.source if args.source is not None else cfg["camera"]["source"]

    if isinstance(source, str) and source.isdigit():
        source = int(source)

    use_chest_camera = isinstance(source, str) and source.lower() == "chest"

    model_cfg = cfg["model"]
    detector = FillDetector(
        weights=model_cfg["weights"],
        class_names=cfg["classes"],
        confidence=model_cfg["confidence"],
        iou=model_cfg["iou"],
        image_size=model_cfg["image_size"],
        device=model_cfg.get("device", ""),
        tracker=model_cfg["tracker"],
    )

    est_cfg = cfg["estimation"]
    estimator = HeightEstimator(
        side_margin_ratio=est_cfg["side_margin_ratio"],
        row_occupancy_threshold=est_cfg["row_occupancy_threshold"],
        central_band_ratio=est_cfg["central_band_ratio"],
        min_confidence=est_cfg["min_confidence"],
    )
    temporal_filter = TemporalFilter(
        alpha=est_cfg["ema_alpha"],
        max_frame_jump=est_cfg["max_frame_jump"],
    )

    pour_cfg = cfg["pouring"]
    target = (
        args.target
        if args.target is not None
        else pour_cfg["target_ratio"]
    )

    if args.target is None:
        entered_target = input(
            f"Target fill ratio [0.0-1.0, Enter = {target:.2f}]: "
        ).strip()
        if entered_target:
            try:
                target = float(entered_target)
            except ValueError as exc:
                raise ValueError(
                    "Target fill ratio must be a number from 0.0 to 1.0"
                ) from exc

    if not 0.0 <= target <= 1.0:
        raise ValueError("Target fill ratio must be between 0.0 and 1.0")

    controller = PouringController(
        target_ratio=target,
        lead_ratio=pour_cfg["lead_ratio"],
        confirm_frames=pour_cfg["confirm_frames"],
        latch_stop=pour_cfg["latch_stop"],
    )

    output_cfg = cfg["output"]
    Path("outputs").mkdir(exist_ok=True)

    jsonl_path = Path(output_cfg["jsonl_path"])
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    # Initialize either the ROS chest camera or an OpenCV video/camera.
    chest_node = None
    rclpy = None
    cap = None

    if use_chest_camera:
        chest_node, rclpy = create_chest_camera()
        print(f"Using ROS 2 chest camera: {CHEST_IMAGE_TOPIC}")
    else:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")

        requested_width = cfg["camera"].get("width", 1280)
        requested_height = cfg["camera"].get("height", 720)
        if isinstance(source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, requested_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, requested_height)

    writer = None
    valid_frames = 0
    frame_index = 0
    peak_fill_ratio = None
    target_reached = False
    target_reached_ratio = None

    try:
        with jsonl_path.open("w", encoding="utf-8") as log_file:
            while True:
                if use_chest_camera:
                    # Process incoming ROS messages and update latest_frame.
                    rclpy.spin_once(chest_node, timeout_sec=0.01)
                    frame = chest_node.latest_frame

                    # Wait for the first camera frame.
                    if frame is None:
                        continue
                else:
                    ok, frame = cap.read()
                    if not ok:
                        break

                frame_index += 1
                timestamp = time.monotonic()
                instances = detector.detect(frame)

                cup = find_best(instances, cfg["classes"]["cup"])
                filled = find_best(instances, cfg["classes"]["filled_region"])

                estimate = None
                filtered_ratio = None

                if cup is not None and filled is not None:
                    estimate = estimator.estimate(
                        cup.mask,
                        filled.mask,
                        cup_confidence=cup.confidence,
                        filled_confidence=filled.confidence,
                    )

                    if estimate.valid and estimate.raw_ratio is not None:
                        filtered_ratio = temporal_filter.update(
                            estimate.raw_ratio
                        )

                        if filtered_ratio is not None:
                            valid_frames += 1
                            peak_fill_ratio = (
                                filtered_ratio
                                if peak_fill_ratio is None
                                else max(peak_fill_ratio, filtered_ratio)
                            )

                if (
                    not target_reached
                    and filtered_ratio is not None
                    and valid_frames >= pour_cfg["min_valid_frames"]
                    and filtered_ratio >= target
                ):
                    target_reached = True
                    target_reached_ratio = filtered_ratio

                if target_reached:
                    from control.pouring_controller import PouringDecision

                    decision = PouringDecision(
                        "enough",
                        True,
                        target,
                        target_reached_ratio,
                        "target_reached_latched",
                    )
                elif (
                    filtered_ratio is not None
                    and valid_frames >= pour_cfg["min_valid_frames"]
                ):
                    decision = controller.update(
                        filtered_ratio,
                        timestamp,
                        stop_latency=args.stop_latency,
                    )
                else:
                    from control.pouring_controller import PouringDecision

                    decision = PouringDecision(
                        "monitoring",
                        False,
                        max(0.0, target - pour_cfg["lead_ratio"]),
                        None,
                        "waiting_for_valid_measurements",
                    )

                enough = target_reached

                if estimate is None:
                    from estimation.height_estimator import HeightEstimate

                    estimate = HeightEstimate(
                        False,
                        None,
                        "cup_or_contents_not_detected",
                    )

                annotated = draw_overlay(
                    frame,
                    cup,
                    filled,
                    estimate,
                    peak_fill_ratio,
                    target,
                    enough,
                    decision,
                )

                record = {
                    "timestamp": timestamp,
                    "frame_index": frame_index,
                    "source": "chest" if use_chest_camera else str(source),
                    "cup_detected": cup is not None,
                    "filled_region_detected": filled is not None,
                    "measurement_valid": bool(
                        estimate.valid and filtered_ratio is not None
                    ),
                    "raw_fill_ratio": estimate.raw_ratio,
                    "filtered_fill_ratio": filtered_ratio,
                    "peak_fill_ratio": peak_fill_ratio,
                    "target_fill_ratio": target,
                    "enough": enough,
                    "status": decision.status,
                    "stop_pouring": decision.stop_pouring,
                    "reason": decision.reason,
                }

                log_file.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )
                log_file.flush()

                if output_cfg["save_video"]:
                    if writer is None:
                        height, width = annotated.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(
                            output_cfg["video_path"],
                            fourcc,
                            cfg["camera"].get("fps", 30),
                            (width, height),
                        )
                    writer.write(annotated)

                if output_cfg["show_window"]:
                    cv2.imshow("Fill Level Estimation", annotated)
                    key = cv2.waitKey(1) & 0xFF

                    if key == ord("q"):
                        break

                    if key == ord("r"):
                        temporal_filter.reset()
                        controller.reset()
                        valid_frames = 0
                        peak_fill_ratio = None
                        target_reached = False
                        target_reached_ratio = None

                if decision.stop_pouring:
                    # Software recommendation only; connect this to a safe robot controller.
                    print(
                        "STOP_POURING:",
                        json.dumps(record, ensure_ascii=False),
                    )

    finally:
        if cap is not None:
            cap.release()

        if writer is not None:
            writer.release()

        cv2.destroyAllWindows()

        if chest_node is not None:
            chest_node.destroy_node()

        if rclpy is not None and rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()