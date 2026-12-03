
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile
from std_msgs.msg import Bool
from std_msgs.msg import Int32

from sensor_msgs.msg import JointState
from tf2_msgs.msg import TFMessage
from ffmpeg_image_transport_msgs.msg import FFMPEGPacket
from ament_index_python.packages import get_package_share_directory
from quest2ros.msg import OVR2ROSInputs


import rerun as rr
from pathlib import Path


class LoggerNode(Node):
    def __init__(self):
        super().__init__("logger")

        # ROS parameters
        self.declare_parameter("repo_id", "dididog/test")
        self.declare_parameter(
            "recording_root_folder",
            "/home/robot/robotics-final-project/vla-framework/dataset/rerun_recordings",
        )
        self.declare_parameter("start_idx", 0)

        self.subscribers = []

        # Load local URDF
        description_dir = Path(
            get_package_share_directory("mira_description")
        )
        self.urdf_path = description_dir / "mira.urdf"

        # Camera entity paths
        self.video_paths = [
            "/camera_hand/color",
            "/camera_top/color",
            "/camera_chest/color",
        ]

        # Live Rerun
        self.logger = rr.RecordingStream(
            application_id="robot_logger"
        )
        self.logger.spawn(memory_limit="10%")

        self.logger.log_file_from_path(
            str(self.urdf_path),
            entity_path_prefix="urdf",
            static=True,
        )

        # Initialize H.264 codec for live visualization
        for path in self.video_paths:
            self.logger.log(
                path,
                rr.VideoStream(codec=rr.VideoCodec.H264),
                static=True,
            )

        # Episode recording
        self.recording = None
        self.episode_idx = self.get_parameter("start_idx").value
        self.episode_idx_pub = self.create_publisher(Int32, '/current_episode_idx', 10)

        self.recording_folder = (
            Path(self.get_parameter("recording_root_folder").value)
            / self.get_parameter("repo_id").value
        )
        self.recording_folder.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Track whether each camera has reached a keyframe
        self.video_ready = {
            path: False for path in self.video_paths
        }

        # Controller recording logic
        self.subscribe(
            "q2r_left_hand_inputs",
            OVR2ROSInputs,
            self.quest_input_callback,
        )

        # Cameras: FFmpeg H.264
        self.subscribe(
            "/camera_hand/color/image_raw/ffmpeg",
            FFMPEGPacket,
            self.camera_hand_callback,
        )
        self.subscribe(
            "/camera_top/color/image_raw/ffmpeg",
            FFMPEGPacket,
            self.camera_top_callback,
        )
        self.subscribe(
            "/camera_chest/color/image_raw/ffmpeg",
            FFMPEGPacket,
            self.camera_chest_callback,
        )

        # Robot states
        self.subscribe(
            "/piper_joint_states",
            JointState,
            self.piper_joint_states_callback,
        )
        self.subscribe(
            "/tf",
            TFMessage,
            self.tf_callback,
        )

        # Robot actions
        self.subscribe(
            "/piper_joint_cmd",
            JointState,
            self.piper_joint_cmd_callback,
        )

        # Task phase / trigger signal
        self.subscribe(
            "/pour_done",
            Bool,
            self.pour_done_callback,
        )

        self.get_logger().info(
            "Logger initialized with H.264 VideoStream"
        )

    def subscribe(
        self,
        topic,
        msg_type,
        callback,
        latching=False,
    ):
        qos_profile = (
            QoSProfile(
                depth=1,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            )
            if latching
            else 10
        )

        sub = self.create_subscription(
            msg_type=msg_type,
            topic=topic,
            callback=callback,
            qos_profile=qos_profile,
        )
        self.subscribers.append(sub)

    # --------------------------------------------------
    # Quest controller
    # --------------------------------------------------

    def quest_input_callback(self, msg):
        if msg.button_lower:
            if self.recording is None:
                self.start_episode()
                idx_msg = Int32()
                idx_msg.data = self.episode_idx
                self.episode_idx_pub.publish(idx_msg)

        elif msg.button_upper:
            if self.recording is not None:
                self.stop_episode()

    # --------------------------------------------------
    # FFmpeg H.264 cameras
    # --------------------------------------------------

    @staticmethod
    def is_keyframe(msg):
        # FFmpeg AV_PKT_FLAG_KEY = 0x01
        return bool(msg.flags & 0x01)

    def log_video(self, entity_path, msg):
        # self.get_logger().info(
        #     f"{entity_path}: "
        #     f"encoding={msg.encoding}, "
        #     f"size={len(msg.data)}, "
        #     f"pts={msg.pts}, "
        #     f"flags={msg.flags}, "
        #     f"keyframe={bool(msg.flags & 0x01)}"
        # )

        sample = rr.VideoStream.from_fields(
            sample=bytes(msg.data),
            is_keyframe=bool(msg.flags & 0x01),
        )

        self.logger.log(entity_path, sample)

        if self.recording is not None:
            if not self.video_ready[entity_path]:
                if not (msg.flags & 0x01):
                    return
                self.video_ready[entity_path] = True

            self.recording.log(entity_path, sample)

    def camera_hand_callback(self, msg):
        self.log_video("/camera_hand/color", msg)

    def camera_top_callback(self, msg):
        self.log_video("/camera_top/color", msg)

    def camera_chest_callback(self, msg):
        self.log_video("/camera_chest/color", msg)

    # --------------------------------------------------
    # TF
    # --------------------------------------------------

    def tf_callback(self, tf_msg):
        for transform in tf_msg.transforms:
            self.log(
                "transforms",
                rr.Transform3D(
                    translation=[
                        transform.transform.translation.x,
                        transform.transform.translation.y,
                        transform.transform.translation.z,
                    ],
                    rotation=rr.Quaternion(
                        xyzw=[
                            transform.transform.rotation.x,
                            transform.transform.rotation.y,
                            transform.transform.rotation.z,
                            transform.transform.rotation.w,
                        ]
                    ),
                    parent_frame=transform.header.frame_id,
                    child_frame=transform.child_frame_id,
                ),
            )

    # --------------------------------------------------
    # Robot states
    # --------------------------------------------------

    def piper_joint_states_callback(self, joint_msg):
        self.log(
            "/joint_states/positions",
            rr.Scalars(joint_msg.position),
        )

    # --------------------------------------------------
    # Robot actions
    # --------------------------------------------------

    def piper_joint_cmd_callback(self, joint_msg):
        self.log(
            "/joint_cmd/positions",
            rr.Scalars(joint_msg.position),
        )

    # --------------------------------------------------
    # Task phase / trigger signal 
    # --------------------------------------------------

    def pour_done_callback(self, msg):
        self.log(
            "/pour_done",
            rr.Scalars([1.0 if msg.data else 0.0]),
        )

    # --------------------------------------------------
    # Rerun logging helpers
    # --------------------------------------------------

    def log(self, entity_path, data):
        # Live visualization
        self.logger.log(entity_path, data)

        # Episode recording
        if self.recording is not None:
            self.recording.log(entity_path, data)

    # --------------------------------------------------
    # Episode recording
    # --------------------------------------------------

    def start_episode(self):
        episode_id = f"episode_{self.episode_idx:06d}"

        self.recording = rr.RecordingStream(
            application_id="robot_recording",
            recording_id=episode_id,
        )

        self.recording.save(
            str(self.recording_folder / f"{episode_id}.rrd")
        )

        # Log URDF
        self.recording.log_file_from_path(
            str(self.urdf_path),
            entity_path_prefix="urdf",
            static=True,
        )

        # Reset keyframe status for each camera
        self.video_ready = {
            path: False for path in self.video_paths
        }

        # Initialize H.264 codec for this episode
        for path in self.video_paths:
            self.recording.log(
                path,
                rr.VideoStream(codec=rr.VideoCodec.H264),
                static=True,
            )

        self.recording.send_recording_name(episode_id)
        self.logger.send_recording_name(episode_id)

        self.get_logger().info(
            f"Started {episode_id}"
        )

    def stop_episode(self):
        if self.recording is None:
            return

        self.get_logger().info(
            f"Stopped episode_{self.episode_idx:06d}"
        )

        self.recording.flush()
        self.recording.disconnect()

        self.recording = None
        self.episode_idx += 1


def main(args=None):
    rclpy.init(args=args)

    node = LoggerNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        if node.recording is not None:
            node.stop_episode()

        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
