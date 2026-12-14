"""Capture one timestamp-matched pair of chest RGB and raw depth images.

The images are deliberately saved in their native camera coordinates: raw
depth is not pixel-aligned to RGB. This is a diagnostic, not a fill estimator.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from cv_bridge import CvBridge


def stamp_ns(message):
    return message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec


def info_dict(message):
    return {
        "frame_id": message.header.frame_id,
        "width": message.width,
        "height": message.height,
        "distortion_model": message.distortion_model,
        "d": list(message.d),
        "k": list(message.k),
        "r": list(message.r),
        "p": list(message.p),
    }


class CaptureNode(Node):
    def __init__(self):
        super().__init__("chest_rgbd_diagnostic")
        self.colors = deque(maxlen=20)
        self.depths = deque(maxlen=20)
        self.color_info = None
        self.depth_info = None
        self.subscriptions_ = [
            self.create_subscription(Image, "/camera_chest/color/image_raw", self.on_color, qos_profile_sensor_data),
            self.create_subscription(Image, "/camera_chest/depth/image_raw", self.on_depth, qos_profile_sensor_data),
            self.create_subscription(CameraInfo, "/camera_chest/color/camera_info", self.on_color_info, qos_profile_sensor_data),
            self.create_subscription(CameraInfo, "/camera_chest/depth/camera_info", self.on_depth_info, qos_profile_sensor_data),
        ]

    def on_color(self, msg):
        self.colors.append(msg)

    def on_depth(self, msg):
        self.depths.append(msg)

    def on_color_info(self, msg):
        self.color_info = msg

    def on_depth_info(self, msg):
        self.depth_info = msg

    def matching_pair(self, max_delta_ns):
        if not self.colors or not self.depths or self.color_info is None or self.depth_info is None:
            return None
        candidates = [(abs(stamp_ns(c) - stamp_ns(d)), c, d)
                      for c in self.colors for d in self.depths
                      if stamp_ns(c) > 0 and stamp_ns(d) > 0]
        if not candidates:
            return None
        delta, color, depth = min(candidates, key=lambda item: item[0])
        return (color, depth, delta) if delta <= max_delta_ns else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, help="New directory for captured data")
    parser.add_argument("--max-delta-ms", type=float, default=50.0)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--depth-scale-m", type=float, default=0.001,
                        help="Metres per uint16 depth unit; verify with a known-distance object")
    args = parser.parse_args()
    if args.max_delta_ms < 0 or args.timeout <= 0 or args.depth_scale_m <= 0:
        parser.error("timing and depth scale must be positive")
    output = Path(args.output_dir)
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")

    rclpy.init()
    node = CaptureNode()
    try:
        deadline = time.monotonic() + args.timeout
        pair = None
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            pair = node.matching_pair(int(args.max_delta_ms * 1_000_000))
            if pair is not None:
                break
        if pair is None:
            raise TimeoutError("No synchronized RGB/depth pair and camera infos; check topics, ROS_DOMAIN_ID, and --max-delta-ms")
        color_msg, depth_msg, delta = pair
        if depth_msg.encoding != "16UC1":
            raise ValueError(f"Expected 16UC1 depth; got {depth_msg.encoding!r}")
        bridge = CvBridge()
        color = bridge.imgmsg_to_cv2(color_msg, desired_encoding="bgr8")
        depth = bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
        if depth.ndim != 2 or depth.dtype != np.uint16:
            raise ValueError(f"Expected uint16 single-channel depth; got {depth.dtype}, {depth.shape}")
        if (color.shape[1], color.shape[0]) != (node.color_info.width, node.color_info.height):
            raise ValueError("Color CameraInfo dimensions do not match color image")
        if (depth.shape[1], depth.shape[0]) != (node.depth_info.width, node.depth_info.height):
            raise ValueError("Depth CameraInfo dimensions do not match depth image")
        valid = depth > 0
        scaled = depth.astype(np.float32) * args.depth_scale_m
        preview = np.zeros(depth.shape, dtype=np.uint8)
        if valid.any():
            low, high = np.percentile(scaled[valid], [2, 98])
            if high > low:
                preview[valid] = np.clip((scaled[valid] - low) * 255 / (high - low), 0, 255).astype(np.uint8)
        preview = cv2.applyColorMap(preview, cv2.COLORMAP_TURBO)
        preview[~valid] = 0
        metadata = {
            "color_stamp_ns": stamp_ns(color_msg),
            "depth_stamp_ns": stamp_ns(depth_msg),
            "timestamp_delta_ms": delta / 1_000_000,
            "color_frame_id": color_msg.header.frame_id,
            "depth_frame_id": depth_msg.header.frame_id,
            "depth_encoding": depth_msg.encoding,
            "depth_scale_m_assumed": args.depth_scale_m,
            "valid_depth_fraction_full_image": float(valid.mean()),
            "color_camera_info": info_dict(node.color_info),
            "depth_camera_info": info_dict(node.depth_info),
            "note": "Raw RGB and depth are not registered; validity is for the full depth image, not specifically the cup.",
        }
        output.mkdir(parents=True, exist_ok=False)
        for name, image in [("color.png", color), ("depth_raw_16bit.png", depth), ("depth_preview.png", preview)]:
            if not cv2.imwrite(str(output / name), image):
                raise RuntimeError(f"Could not write {output / name}")
        with (output / "metadata.json").open("x", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2, ensure_ascii=False)
        print(f"Saved to {output}; timestamp difference: {metadata['timestamp_delta_ms']:.1f} ms")
        print(f"Full-image nonzero depth: {metadata['valid_depth_fraction_full_image'] * 100:.1f}% (not cup-specific)")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
