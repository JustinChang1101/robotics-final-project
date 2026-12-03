from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    arguments = [
        DeclareLaunchArgument(
            "policy_type",
            default_value="act",
            choices=["act", "dit"],
            description="Policy architecture to deploy.",
        ),
        DeclareLaunchArgument(
            "model",
            default_value="advanced-control/act_piper_pickup_mug_any_to_any",
            description="Policy model Hub repository ID or local checkpoint path.",
        ),
        DeclareLaunchArgument(
            "repo",
            default_value="advanced-control/piper_pickup_mug_any_to_any",
            description="Dataset Hub repository ID or local dataset path.",
        ),
        DeclareLaunchArgument(
            "task",
            default_value="Pick up the green-handled screwdriver and put it into a holder",
            description="Task description passed to policy inference.",
        ),
    ]

    cameras = [
        "camera_hand",
        "camera_top",
        "camera_chest",
    ]

    components = []

    for camera in cameras:
        topic = f"/{camera}/color/image_raw"

        components.append(
            ComposableNode(
                package="image_transport",
                plugin="image_transport::Republisher",
                name=f"{camera}_decoder",
                parameters=[{
                    "in_transport": "ffmpeg",
                    "out_transport": "raw",

                    # H.264 decoder
                    "ffmpeg_image_transport.decoders.h264":
                        "h264_cuvid,h264",

                    # H.265 decoder
                    "ffmpeg_image_transport.decoders.hevc":
                        "hevc_cuvid,hevc",
                }],
                remappings=[
                    ("in/ffmpeg", f"{topic}/ffmpeg"),
                    ("out", f"{topic}/decoded"),
                ],
            )
        )

    nodes = []
    nodes.append(
        Node(
            package="deploy",
            executable="deploy",
            name="deployed_policy",
            parameters=[{
                name: ParameterValue(LaunchConfiguration(name), value_type=str)
                for name in ("policy_type", "model", "repo", "task")
            }],
        )
    )

    container = ComposableNodeContainer(
        name="image_decoder_container",
        namespace="",
        package="rclcpp_components",
        executable="component_container_mt",
        composable_node_descriptions=components,
        output="screen",
    )

    return LaunchDescription(arguments + [container] + nodes)
