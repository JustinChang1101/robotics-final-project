#!/usr/bin/env python3
import sys
import time
from pathlib import Path
import yaml

import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult

DEFAULT_WAYPOINTS = Path(__file__).resolve().parent / "waypoints.yaml"


def build_pose_stamped(
    navigator: BasicNavigator, x: float, y: float, z: float, w: float
) -> PoseStamped:
    """建立 map 座標系下的目標姿態訊息"""
    pose = PoseStamped()
    pose.header.frame_id = "map"
    pose.header.stamp = navigator.get_clock().now().to_msg()
    pose.pose.position.x = float(x)
    pose.pose.position.y = float(y)
    pose.pose.position.z = 0.0
    pose.pose.orientation.x = 0.0
    pose.pose.orientation.y = 0.0
    pose.pose.orientation.z = float(z)
    pose.pose.orientation.w = float(w)
    return pose


def navigate_to_waypoint(
    navigator: BasicNavigator,
    waypoint_name: str,
    waypoints_file: Path = DEFAULT_WAYPOINTS,
) -> bool:
    """導航至指定名稱的地點，抵達回傳 True，失敗或取消回傳 False"""
    data = yaml.safe_load(waypoints_file.read_text(encoding="utf-8"))
    waypoints = data.get("waypoints", {})
    if waypoint_name not in waypoints:
        raise KeyError(
            f"找不到地點 '{waypoint_name}'，可用地點：{list(waypoints.keys())}"
        )

    wp = waypoints[waypoint_name]
    goal_pose = build_pose_stamped(navigator, wp["x"], wp["y"], wp["z"], wp["w"])
    print(f"[Nav2] 開始導航至 '{waypoint_name}' (x={wp['x']}, y={wp['y']})...")
    navigator.goToPose(goal_pose)

    i = 0
    while not navigator.isTaskComplete():
        i += 1
        feedback = navigator.getFeedback()
        if feedback and i % 10 == 0:
            print(f"[Nav2] 距離目標剩餘: {feedback.distance_remaining:.2f} 公尺")
        time.sleep(0.1)

    result = navigator.getResult()
    if result == TaskResult.SUCCEEDED:
        print(f"[Nav2] 成功抵達 '{waypoint_name}'！")
        return True
    if result == TaskResult.CANCELED:
        print(f"[Nav2] 導航至 '{waypoint_name}' 已被取消。")
        return False

    print(f"[Nav2] 導航至 '{waypoint_name}' 失敗（狀態碼: {result}）。")
    return False


def main() -> int:
    target = sys.argv[1] if len(sys.argv) > 1 else "pickup_station"

    rclpy.init()
    navigator = BasicNavigator()
    try:
        success = navigate_to_waypoint(navigator, target)
        return 0 if success else 1
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
