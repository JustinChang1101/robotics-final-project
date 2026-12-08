import rclpy
from rclpy.node import Node

from std_msgs.msg import Float64MultiArray, Empty, Bool
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from ament_index_python.packages import get_package_share_path
from std_msgs.msg import Int32

from quest2ros.msg import OVR2ROSInputs

import numpy as np
import jax
import jax.numpy as jnp
import pyroki as pk
import yourdfpy
import viser
from viser.extras import ViserUrdf
import time

from  ._solve_ik import solve_ik
from ._jparse import jparse_step

from teleop.utils.pose import Pose
from teleop.utils.debug_tool import LatencyTraker


class BasicIKNode(Node):
    def __init__(self):
        super().__init__('basic_ik_node')
        # Load URDF
        urdf_dir = get_package_share_path('mira_description')
        self.urdf = yourdfpy.URDF.load(urdf_dir / 'mira.urdf', mesh_dir=urdf_dir)
        self.base_link_name = self.urdf.base_link

        # Logic control
        self.ik_method = 'jparse'
        self.joint_initialized = False
        self.simulation = False
        self.reset_active = False
        self.prev_button_upper = False
        self.prev_left_trigger = False
        self.pour_done = False          # Pour done flag
        self.prev_grip_pressed = False  # Previous state of the grip button
        self.current_episode_idx = 0
        self.zero_reset_mode = False

        # Create robot
        self.robot = pk.Robot.from_urdf(self.urdf)
        # Set up gripper
        self.gripper_joint_name = 'piper_joint7'
        self.gripper_joint_index = self.robot.joints.actuated_names.index(self.gripper_joint_name)
        self.gripper_width = self.robot.joints.upper_limits[self.gripper_joint_index]
        # Set up initial joint configuration(zero)
        self.gripper_value = 0.0
        custom_home_joints = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.init_joint_cfg = np.array(custom_home_joints + [0.0], dtype=float)
        self.ready_joint_cfg = np.array([-0.26, 2.02, -0.43, -0.02, -0.94, -0.07, self.gripper_width], dtype=float)
        # Set up joint configuration
        # self.gripper_value = self.gripper_width
        # custom_home_joints = [-0.26, 2.02, -0.43, -0.02, -0.94, -0.07]
        # self.init_joint_cfg = np.array(custom_home_joints + [self.gripper_width], dtype=float)
        # Same both
        self.current_joint_cfg = self.init_joint_cfg.copy()
        self.reset_target_cfg = self.init_joint_cfg.copy()
        # Set up target
        self.target_pose = None
        self.target_link_name = 'piper_gripper_base'
        self.target_link_index = self.robot.links.names.index(self.target_link_name)
        # Set up visualizer     
        self.server = viser.ViserServer(host='0.0.0.0')
        self.server.scene.add_grid('/ground', width=2, height=2)
        self.urdf_vis = ViserUrdf(self.server, self.urdf, root_node_name='/base')
        self.control_ik_target = self.server.scene.add_transform_controls(
            '/ik_target', scale=0.2, position=(0.61, 0.0, 0.56), wxyz=(0, 0, 1, 0)
        )
        self.timing_handle = self.server.gui.add_number("p99 latency (ms)", 0.001, disabled=True)
        # Create subscriber
        self.joint_sub = self.create_subscription(JointState, 'piper_joint_states', self.joint_state_callback, 10)
        self.teleop_target_sub = self.create_subscription(PoseStamped, 'teleop_target', self.teleop_target_callback, 10)
        self.create_subscription(OVR2ROSInputs, 'q2r_right_hand_inputs', self.joystick_inputs_callback, 10)
        self.create_subscription(Int32, '/current_episode_idx', self.episode_idx_callback, 10)
        self.create_subscription(OVR2ROSInputs, 'q2r_left_hand_inputs', self.left_joystick_inputs_callback, 10)
        # Create publisher
        self.ee_pose_pub = self.create_publisher(PoseStamped, 'ee_pose', 10)
        self.joint_pub = self.create_publisher(JointState, 'piper_joint_cmd', 10)
        self.pour_done_pub = self.create_publisher(Bool, 'pour_done', 10)
        self.policy_running = False
        self.prev_left_grip = False
        self.pause_pub = self.create_publisher(Bool, '/pause_policy', 10)
        self.create_subscription(Bool, '/pause_policy', self.pause_policy_callback, 10)
        # Create control loop timers
        self.teleop_timer = self.create_timer(0.02, self.teleop_control_loop, autostart=False)
        self.reset_timer = self.create_timer(0.02, self.reset_control_loop, autostart=True)

        # Debug tools
        self.latency_tracker = LatencyTraker()

        # Warm up
        if self.ik_method == 'jparse':
            _ = jparse_step(
                robot=self.robot,
                cfg=self.current_joint_cfg,
                target_link_index=self.target_link_index,
                target_position=self.control_ik_target.position,
                target_wxyz=self.control_ik_target.wxyz,
                position_gain=8.0,
                orientation_gain=5.0
            )
        else:
            _ = solve_ik(
                robot=self.robot,
                target_link_name=self.target_link_name,
                target_position=self.control_ik_target.position,
                target_wxyz=self.control_ik_target.wxyz
            )


    def teleop_control_loop(self):
        """
        Control loop for teleoperation
        Publish FK => Compute IK => Update 
        """
        if self.reset_active:
            return
        # Publish FK
        ee_wxyz_xyz = self.robot.forward_kinematics(jnp.array(self.current_joint_cfg))[self.target_link_index]
        ee_pose = Pose(xyz=ee_wxyz_xyz[4:], wxyz=ee_wxyz_xyz[:4])
        self.ee_pose_pub.publish(ee_pose.to_posestamped(stamp = self.get_clock().now().to_msg(), frame_id=self.base_link_name))

        if self.policy_running:
            return

        if self.simulation:
            self.target_pose = Pose(
                xyz=self.control_ik_target.position,
                wxyz=self.control_ik_target.wxyz,
            )

        # Compute IK
        if self.target_pose is None:
            return
        start_time = time.time()

        if self.ik_method == 'jparse': # jparse
            self.current_joint_cfg, info = jparse_step(
                robot=self.robot,
                cfg=self.current_joint_cfg,
                target_link_index=self.target_link_index,
                target_position=self.target_pose.xyz,
                target_wxyz=self.target_pose.wxyz,
                position_gain=8.0,
                orientation_gain=5.0
            )
        else: # basic ik
            self.current_joint_cfg = solve_ik(
                robot=self.robot,
                target_link_name=self.target_link_name,
                target_position=self.target_pose.xyz,
                target_wxyz=self.target_pose.wxyz
            )

        self.latency_tracker.add_latency(time.time() - start_time)
        self.timing_handle.value = self.latency_tracker.get_percentile_latency(99) * 1000

        # Apply gripper value
        self.current_joint_cfg[self.gripper_joint_index] = self.gripper_value

        # Update visualizer
        self.urdf_vis.update_cfg(self.current_joint_cfg)

        # Publish joints to real robot
        self._publish_joint(self.current_joint_cfg)

    def reset_control_loop(self):
        """
        Control loop for resetting the robot arm joints
        """
        if self.policy_running or not self.reset_active:
            return

        max_step = 0.02

        target = self.reset_target_cfg.copy()
        if self.zero_reset_mode and self.current_joint_cfg[1] >= 1.2:
            target[5] = 0.0
        
        diff = target - self.current_joint_cfg
        dist = np.max(np.abs(diff))

        if dist <= max_step and not (self.zero_reset_mode and self.current_joint_cfg[1] >= 1.2):
            self.current_joint_cfg = self.reset_target_cfg.copy()
            self.reset_active = False
            self.zero_reset_mode = False
        else:
            self.current_joint_cfg = self.current_joint_cfg + np.clip(diff, -max_step, max_step)

        # Update visualizer
        self.urdf_vis.update_cfg(self.current_joint_cfg)

        # Publish joints to real robot
        self._publish_joint(self.current_joint_cfg)

    def pause_policy_callback(self, msg):
        self.policy_running = not msg.data
        self.reset_active = False
        self.zero_reset_mode = False
        self.target_pose = None

    def teleop_target_callback(self, msg):
        self.target_pose = Pose.from_posestamped(msg)
        self.control_ik_target.position = self.target_pose.xyz
        self.control_ik_target.wxyz = self.target_pose.wxyz

    def joint_state_callback(self, msg):
        if not self.joint_initialized:
            self.current_joint_cfg = np.array(msg.position)
            self.urdf_vis.update_cfg(self.current_joint_cfg)
            self.joint_initialized = True
            self.teleop_timer.reset()
        if self.policy_running:
            self.current_joint_cfg = np.array(msg.position)

    def joystick_inputs_callback(self, msg):
        if msg.button_upper and not self.prev_button_upper:
            self.reset_target_cfg = self.init_joint_cfg.copy()
            self.reset_active = not self.reset_active
            self.target_pose = None
            if self.reset_active:
                self.pour_done = False
                self.gripper_value = 0.0
                self.zero_reset_mode = True
        self.prev_button_upper = msg.button_upper

        grip_pressed = bool(msg.press_middle > 0.5)

        if grip_pressed and not self.prev_grip_pressed:
            self.pour_done = True
            self.get_logger().info(f"Triggered [Episode {self.current_episode_idx:06d}]: Pouring Done -> Retracting phase")
        self.prev_grip_pressed = grip_pressed

        done_msg = Bool()
        done_msg.data = self.pour_done
        self.pour_done_pub.publish(done_msg)

        if self.reset_active:
            return
        
        self.gripper_value = self.gripper_width*(1.0 - msg.press_index)


    def _publish_joint(self, joint_cfg):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.robot.joints.actuated_names
        msg.position = joint_cfg.tolist()
        self.joint_pub.publish(msg)

    def episode_idx_callback(self, msg):
        self.current_episode_idx = msg.data

    def left_joystick_inputs_callback(self, msg):
        left_trigger_pressed = bool(msg.press_index > 0.5)
        if left_trigger_pressed and not self.prev_left_trigger:
            self.reset_target_cfg = self.ready_joint_cfg.copy()
            self.reset_active = not self.reset_active
            self.target_pose = None
            if self.reset_active:
                self.pour_done = False
                self.zero_reset_mode = False
                self.gripper_value = self.gripper_width
        self.prev_left_trigger = left_trigger_pressed
        left_grip_pressed = bool(msg.press_middle > 0.5)
        if left_grip_pressed and not self.prev_left_grip:
            self.pause_pub.publish(Bool(data=self.policy_running))
        self.prev_left_grip = left_grip_pressed


def main(args=None):
    jax.config.update("jax_platform_name", "cpu")
    rclpy.init(args=args)
    node = BasicIKNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
