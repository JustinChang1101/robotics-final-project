import rclpy
from rclpy.node import Node

from std_msgs.msg import Bool
from geometry_msgs.msg import PoseStamped
from quest2ros.msg import OVR2ROSInputs

import numpy as np

from teleop.utils.pose import Pose

class TeleopControlNode(Node):
    def __init__(self):
        super().__init__('teleop_control_node')

        self.declare_parameter("control_mode", "local") # "local" or "global"
        self.control_mode = self.get_parameter("control_mode").value

        # joystick and end-effector poses
        self.joystick_pose = None
        self.ee_pose = None
        self.joystick_pose_start = None
        self.ee_pose_start = None

        self.joystick_to_ee = Pose.from_matrix(
            np.array([
                [ 0.0, 0.0, -1.0, 0.0],
                [ 0.0, 1.0,  0.0, 0.0],
                [ 1.0, 0.0,  0.0, 0.0],
                [ 0.0, 0.0,  0.0, 1.0],
            ])
        )

        self.joystick_trigger_state = False

        # subscriber
        self.create_subscription(OVR2ROSInputs, 'q2r_right_hand_inputs', self.joystick_inputs_callback, 10)
        self.create_subscription(PoseStamped, 'q2r_right_hand_pose', self.joystick_pose_callback, 10)
        self.create_subscription(PoseStamped, 'ee_pose', self.ee_pose_callback, 10)
        # publisher
        self.teleop_target_pub = self.create_publisher(PoseStamped, 'teleop_target', 10)

        # control loop timer
        if self.control_mode == "local":
            self.timer = self.create_timer(0.01, self.control_loop_local)
        else:
            self.timer = self.create_timer(0.01, self.control_loop_global)

    def control_loop_global(self):
        if self.joystick_pose is None or self.ee_pose is None:
            return

        if not self.joystick_trigger_state:
            self.joystick_pose_start = self.joystick_pose.copy()
            self.ee_pose_start = self.ee_pose.copy()
            return

        if self.joystick_pose_start is None or self.ee_pose_start is None:
            return

        delta_xyz = self.joystick_pose.xyz - self.joystick_pose_start.xyz
        delta_q = Pose.quat_multiply(
            self.joystick_pose.wxyz,
            Pose.quat_conjugate(self.joystick_pose_start.wxyz)
        )
        ee_target = Pose(
            xyz = self.ee_pose_start.xyz + delta_xyz,
            wxyz= Pose.quat_multiply(delta_q, self.ee_pose_start.wxyz)
        )
        self.teleop_target_pub.publish(ee_target.to_posestamped(stamp=self.get_clock().now().to_msg()))

    def control_loop_local(self):
        if self.joystick_pose is None or self.ee_pose is None:
            return

        if not self.joystick_trigger_state:
            self.joystick_pose_start = self.joystick_pose.copy()
            self.ee_pose_start = self.ee_pose.copy()
            return

        if self.joystick_pose_start is None or self.ee_pose_start is None:
            return

        joystick_delta = (
            self.joystick_pose_start.inverse()
            @ self.joystick_pose
        )

        ee_delta = (
            self.joystick_to_ee
            @ joystick_delta
            @ self.joystick_to_ee.inverse()
        )

        ee_target = (
            self.ee_pose_start
            @ ee_delta
        )

        self.teleop_target_pub.publish(ee_target.to_posestamped(stamp=self.get_clock().now().to_msg()))



    def joystick_inputs_callback(self, msg):
        self.joystick_trigger_state = msg.button_lower
    def joystick_pose_callback(self, msg):
        self.joystick_pose = Pose.from_posestamped(msg)
    def ee_pose_callback(self, msg):
        self.ee_pose = Pose.from_posestamped(msg)

def main(args=None):
    rclpy.init(args=args)
    node = TeleopControlNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()