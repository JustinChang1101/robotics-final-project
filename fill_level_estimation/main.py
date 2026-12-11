from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from detection.fill_detector import FillDetector
from estimation.height_estimator import HeightEstimator
from estimation.rgbd_height_estimator import RGBDHeightEstimator
from estimation.temporal_filter import TemporalFilter
from control.pouring_controller import PouringController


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


def create_chest_camera(rgbd_cfg: dict):
    """
    Create ROS 2 subscribers for the chest RGB-D camera.

    Returns:
        node: ROS 2 node that stores the latest RGB-D frame bundle
        rclpy: imported ROS 2 Python module
    """
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import (
            QoSDurabilityPolicy,
            QoSProfile,
            QoSReliabilityPolicy,
            qos_profile_sensor_data,
        )
        from sensor_msgs.msg import CameraInfo, Image
        from orbbec_camera_msgs.msg import Extrinsics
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
            self.latest_depth_m = None
            self.latest_camera_matrix = None
            self.latest_camera_distortion = None
            self.latest_depth_matrix = None
            self.latest_depth_distortion = None
            self.depth_to_color_rotation = None
            self.depth_to_color_translation_m = None
            self.latest_color_time = None
            self.latest_depth_time = None
            self.frame_sequence = 0

            self.color_subscription = self.create_subscription(
                Image,
                rgbd_cfg["color_topic"],
                self.color_callback,
                qos_profile_sensor_data,
            )
            self.camera_info_subscription = self.create_subscription(
                CameraInfo,
                rgbd_cfg["color_camera_info_topic"],
                self.camera_info_callback,
                qos_profile_sensor_data,
            )
            self.depth_subscription = self.create_subscription(
                Image,
                rgbd_cfg["depth_topic"],
                self.depth_callback,
                qos_profile_sensor_data,
            )
            self.depth_info_subscription = self.create_subscription(
                CameraInfo,
                rgbd_cfg["depth_camera_info_topic"],
                self.depth_camera_info_callback,
                qos_profile_sensor_data,
            )
            # The Orbbec extrinsics topic is a latched (transient-local) value.
            # Match that QoS so this node also receives the one published before
            # it started.
            extrinsics_qos = QoSProfile(
                depth=1,
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            )
            self.extrinsics_subscription = self.create_subscription(
                Extrinsics,
                rgbd_cfg["depth_to_color_extrinsics_topic"],
                self.extrinsics_callback,
                extrinsics_qos,
            )

            self.get_logger().info(
                "Subscribing to chest RGB-D topics: "
                f"color={rgbd_cfg['color_topic']}, "
                f"depth={rgbd_cfg['depth_topic']}"
            )

        @staticmethod
        def _stamp_to_seconds(msg):
            return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        def color_callback(self, msg):
            try:
                self.latest_frame = self.bridge.imgmsg_to_cv2(
                    msg,
                    desired_encoding="bgr8",
                )
                self.latest_color_time = self._stamp_to_seconds(msg)
                self.frame_sequence += 1
            except Exception as exc:
                self.get_logger().error(
                    f"Failed to convert chest RGB image: {exc}"
                )

        def depth_callback(self, msg):
            try:
                depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
                if depth.dtype == np.uint16:
                    depth = depth.astype("float32") * rgbd_cfg["uint16_depth_scale_m"]
                else:
                    depth = depth.astype("float32")
                self.latest_depth_m = depth
                self.latest_depth_time = self._stamp_to_seconds(msg)
            except Exception as exc:
                self.get_logger().error(
                    f"Failed to convert chest depth image: {exc}"
                )

        def camera_info_callback(self, msg):
            matrix = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)
            if matrix[0, 0] > 0.0 and matrix[1, 1] > 0.0:
                self.latest_camera_matrix = matrix
                self.latest_camera_distortion = np.asarray(msg.d, dtype=np.float64)

        def depth_camera_info_callback(self, msg):
            matrix = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)
            if matrix[0, 0] > 0.0 and matrix[1, 1] > 0.0:
                self.latest_depth_matrix = matrix
                self.latest_depth_distortion = np.asarray(msg.d, dtype=np.float64)

        def extrinsics_callback(self, msg):
            self.depth_to_color_rotation = np.asarray(
                msg.rotation, dtype=np.float64
            ).reshape(3, 3)
            # Orbbec publishes raw OBExtrinsic translation in millimetres.
            self.depth_to_color_translation_m = (
                np.asarray(msg.translation, dtype=np.float64)
                * rgbd_cfg["extrinsics_translation_scale_m"]
            )

        def project_depth_to_color(self):
            """Register raw depth pixels in the color-camera image plane."""
            depth = self.latest_depth_m
            depth_matrix = self.latest_depth_matrix
            color_matrix = self.latest_camera_matrix
            if any(value is None for value in (
                self.depth_to_color_rotation,
                self.depth_to_color_translation_m,
                depth_matrix,
                color_matrix,
            )):
                return None

            fy, fx = np.indices(depth.shape)
            z = depth.reshape(-1).astype(np.float64)
            u = fx.reshape(-1).astype(np.float64)
            v = fy.reshape(-1).astype(np.float64)
            valid = np.isfinite(z) & (z > 0.0)
            if not np.any(valid):
                return None

            pixels = np.column_stack((u[valid], v[valid])).reshape(-1, 1, 2)
            rays = cv2.undistortPoints(
                pixels, depth_matrix, self.latest_depth_distortion
            ).reshape(-1, 2)
            depth_points = np.column_stack((rays[:, 0] * z[valid], rays[:, 1] * z[valid], z[valid]))
            color_points = (
                depth_points @ self.depth_to_color_rotation.T
                + self.depth_to_color_translation_m
            )
            in_front = color_points[:, 2] > 0.0
            if not np.any(in_front):
                return None

            projected, _ = cv2.projectPoints(
                color_points[in_front], np.zeros(3), np.zeros(3),
                color_matrix, self.latest_camera_distortion,
            )
            projected = np.rint(projected.reshape(-1, 2)).astype(np.int32)
            z_color = color_points[in_front, 2]
            height, width = self.latest_frame.shape[:2]
            inside = (
                (projected[:, 0] >= 0) & (projected[:, 0] < width)
                & (projected[:, 1] >= 0) & (projected[:, 1] < height)
            )
            if not np.any(inside):
                return None

            pixel_indices = projected[inside, 1] * width + projected[inside, 0]
            registered = np.full(height * width, np.inf, dtype=np.float32)
            # Keep the closest point when several depth pixels land on one color pixel.
            np.minimum.at(registered, pixel_indices, z_color[inside].astype(np.float32))
            registered[~np.isfinite(registered)] = np.nan
            return registered.reshape(height, width)

        def latest_rgbd(self):
            """Return the latest RGB frame plus compatible depth and intrinsics."""
            if self.latest_frame is None:
                return None, None, None, None, "waiting_for_color"
            if not rgbd_cfg.get("enabled", True):
                return self.latest_frame, None, None, None, "rgbd_disabled"
            if self.latest_depth_m is None:
                return self.latest_frame, None, None, None, "waiting_for_depth"
            if self.latest_camera_matrix is None:
                return self.latest_frame, None, None, None, "waiting_for_camera_info"
            if abs(self.latest_color_time - self.latest_depth_time) > rgbd_cfg["sync_slop_seconds"]:
                return self.latest_frame, None, None, None, "rgbd_timestamps_not_synced"
            if (
                rgbd_cfg.get("depth_is_aligned_to_color", False)
                and self.latest_depth_m.shape == self.latest_frame.shape[:2]
            ):
                return (
                    self.latest_frame,
                    self.latest_depth_m,
                    self.latest_camera_matrix,
                    self.latest_camera_distortion,
                    "depth_registered_by_driver",
                )
            registered_depth = self.project_depth_to_color()
            if registered_depth is None:
                return self.latest_frame, None, None, None, "depth_to_color_projection_unavailable"
            return (
                self.latest_frame,
                registered_depth,
                self.latest_camera_matrix,
                self.latest_camera_distortion,
                "depth_projected_to_color",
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
    measurement_mode,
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

    geometry_text = f"Measurement: {measurement_mode}"
    cv2.putText(
        output, geometry_text, (20, 140),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 3,
    )
    cv2.putText(
        output, geometry_text, (20, 140),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 1,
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
    rgbd_cfg = cfg["rgbd"]
    rgbd_estimator = RGBDHeightEstimator(
        central_band_ratio=rgbd_cfg["central_band_ratio"],
        sample_half_height_px=rgbd_cfg["sample_half_height_px"],
        min_depth_samples=rgbd_cfg["min_depth_samples"],
        min_depth_m=rgbd_cfg["min_depth_m"],
        max_depth_m=rgbd_cfg["max_depth_m"],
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
        chest_node, rclpy = create_chest_camera(rgbd_cfg)
        print(f"Using ROS 2 chest RGB-D camera: {rgbd_cfg['color_topic']}")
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
    last_chest_frame_sequence = -1

    try:
        with jsonl_path.open("w", encoding="utf-8") as log_file:
            while True:
                if use_chest_camera:
                    # Process incoming ROS messages and use each RGB frame once.
                    rclpy.spin_once(chest_node, timeout_sec=0.01)
                    if chest_node.frame_sequence == last_chest_frame_sequence:
                        continue
                    last_chest_frame_sequence = chest_node.frame_sequence
                    frame, depth_m, camera_matrix, camera_distortion, rgbd_status = chest_node.latest_rgbd()
                    if frame is None:
                        continue
                else:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    depth_m = None
                    camera_matrix = None
                    camera_distortion = None
                    rgbd_status = "not_chest_camera"

                frame_index += 1
                timestamp = time.monotonic()
                instances = detector.detect(frame)

                cup = find_best(instances, cfg["classes"]["cup"])
                filled = find_best(instances, cfg["classes"]["filled_region"])

                estimate = None
                filtered_ratio = None
                raw_2d_ratio = None
                rgbd_refinement = None
                measurement_mode = "2D"

                if cup is not None and filled is not None:
                    estimate = estimator.estimate(
                        cup.mask,
                        filled.mask,
                        cup_confidence=cup.confidence,
                        filled_confidence=filled.confidence,
                    )

                    if estimate.valid and estimate.raw_ratio is not None:
                        raw_2d_ratio = estimate.raw_ratio
                        if use_chest_camera and depth_m is not None:
                            rgbd_refinement = rgbd_estimator.refine(
                                cup.mask, depth_m, camera_matrix, estimate,
                                camera_distortion,
                            )
                            if rgbd_refinement.valid:
                                estimate.raw_ratio = rgbd_refinement.ratio
                                estimate.reason = "ok_rgbd"
                                measurement_mode = "RGB-D 3D"
                            else:
                                measurement_mode = "2D fallback"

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
                    measurement_mode,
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
                    "measurement_mode": measurement_mode,
                    "rgbd_status": rgbd_status,
                    "raw_fill_ratio": estimate.raw_ratio,
                    "raw_2d_fill_ratio": raw_2d_ratio,
                    "filtered_fill_ratio": filtered_ratio,
                    "peak_fill_ratio": peak_fill_ratio,
                    "target_fill_ratio": target,
                    "enough": enough,
                    "status": decision.status,
                    "stop_pouring": decision.stop_pouring,
                    "reason": decision.reason,
                }
                if rgbd_refinement is not None:
                    record["rgbd_reason"] = rgbd_refinement.reason
                    record["top_depth_m"] = rgbd_refinement.top_depth_m
                    record["surface_depth_m"] = rgbd_refinement.surface_depth_m
                    record["bottom_depth_m"] = rgbd_refinement.bottom_depth_m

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
