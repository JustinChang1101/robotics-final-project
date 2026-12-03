import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile
from rclpy.callback_groups import ReentrantCallbackGroup
from sensor_msgs.msg import Image, JointState

import cv_bridge
import numpy as np
import cv2

class RobotDataCollector(Node):
    def __init__(self):
        super().__init__("deploy_topic_collector")
        # Subscriber
        self.subscribers = []
        self.subscribe("/piper_joint_states", JointState, self.joint_state_callback)
        self.subscribe("/camera_hand/color/image_raw/decoded", Image, self.camera_hand_callback)
        self.subscribe("/camera_top/color/image_raw/decoded", Image, self.camera_top_callback)
        self.subscribe("/camera_chest/color/image_raw/decoded", Image, self.camera_chest_callback)
        self.robot_data = {
            "joint_state": None,
            "camera_hand": None,
            "camera_top": None,
            "camera_chest": None,
        }
        # Publisher
        self.joint_cmd_pub = self.create_publisher(JointState, "/piper_joint_cmd", 10)
        # Utils
        self.cv_bridge = cv_bridge.CvBridge()

    def subscribe(self, topic, msg_type, callback):
        sub = self.create_subscription(
            msg_type=msg_type,
            topic=topic,
            callback=callback,
            qos_profile=10,
        )
        self.subscribers.append(sub)

    def publish_action(self, action, joint_names):
        msg = JointState()
        msg.name = joint_names
        msg.position = action.tolist()
        self.joint_cmd_pub.publish(msg)

    def resize_image(self, image):
        resized_image = cv2.resize(
            image,
            (640,360),
            interpolation=cv2.INTER_AREA
        )
        return resized_image

    def joint_state_callback(self, msg):
        self.robot_data["joint_state"] = np.array(msg.position, dtype=np.float32)

    def camera_hand_callback(self, msg):
        resized_image = self.resize_image(
            self.cv_bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        )
        self.robot_data["camera_hand"] = resized_image

    def camera_top_callback(self, msg):
        resized_image = self.resize_image(
            self.cv_bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        )
        self.robot_data["camera_top"] = resized_image

    def camera_chest_callback(self, msg):
        resized_image = self.resize_image(
            self.cv_bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        )
        self.robot_data["camera_chest"] = resized_image