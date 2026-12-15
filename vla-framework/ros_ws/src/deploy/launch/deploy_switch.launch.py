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
            description="Model 0 (pour): Hub repository ID or local checkpoint path.",
        ),
        DeclareLaunchArgument(
            "repo",
            default_value="advanced-control/piper_pickup_mug_any_to_any",
            description="Model 0 (pour): dataset Hub repository ID or local dataset path.",
        ),
        DeclareLaunchArgument(
            "model2",
            default_value="none",
            description="Model 1 (return upright): Hub repository ID or local checkpoint path. 'none' = single model.",
        ),
        DeclareLaunchArgument(
            "repo2",
            default_value="none",
            description="Model 1 (return upright): dataset Hub repository ID or local dataset path. 'none' = single model.",
        ),
        DeclareLaunchArgument(
            "model3",
            default_value="none",
            description="Model 2 (pick sink cup): Hub repository ID or local checkpoint path.",
        ),
        DeclareLaunchArgument(
            "repo3",
            default_value="none",
            description="Model 2 (pick sink cup): dataset Hub repository ID or local dataset path.",
        ),
        DeclareLaunchArgument(
            "model4",
            default_value="none",
            description="Model 3 (hand over cup): Hub repository ID or local checkpoint path.",
        ),
        DeclareLaunchArgument(
            "repo4",
            default_value="none",
            description="Model 3 (hand over cup): dataset Hub repository ID or local dataset path.",
        ),
        DeclareLaunchArgument(
            "standby_pose",
            default_value="none",
            description="Standby joint pose in rad, comma separated (first N joints). Used to switch model 1 -> 2. 'none' = manual switch.",
        ),
        DeclareLaunchArgument(
            "standby_tol",
            default_value="0.05",
            description="Max |joint - standby| in rad to count as reached.",
        ),
        DeclareLaunchArgument(
            "standby_hold",
            default_value="10",
            description="Consecutive loop steps within tolerance before switching.",
        ),
        DeclareLaunchArgument(
            "handover_pose",
            default_value="none",
            description="Handover start joint pose in rad, comma separated. When model 2 reaches it, the policy pauses and /return_navigation is published. 'none' = manual.",
        ),
        DeclareLaunchArgument(
            "handover_tol",
            default_value="0.05",
            description="Max |joint - handover pose| in rad to count as reached.",
        ),
        DeclareLaunchArgument(
            "handover_hold",
            default_value="10",
            description="Consecutive loop steps within tolerance before pausing.",
        ),
        DeclareLaunchArgument(
            "handover_wait",
            default_value="3.0",
            description="Seconds to wait after pausing before publishing /return_navigation.",
        ),
        DeclareLaunchArgument(
            "n_action_steps",
            default_value="none",
            description="Override n_action_steps of all ACT models (actions executed per predicted chunk). 'none' = keep the model's value.",
        ),
        DeclareLaunchArgument(
            "blend_steps",
            default_value="15",
            description="Steps to blend from the current joints to the model output after a switch/resume. 0 disables it.",
        ),
        DeclareLaunchArgument(
            "return_j6",
            default_value="none",
            description="Before model 1 (return upright) starts, rotate joint 6 to this value in rad. 'none' = off.",
        ),
        DeclareLaunchArgument(
            "return_j6_ratio",
            default_value="none",
            description="Before model 1 starts, move joint 6 this fraction (0..1) of the way to joint 6 of standby_pose. Takes priority over return_j6. 'none' = off.",
        ),
        DeclareLaunchArgument(
            "preroll_sec",
            default_value="2.0",
            description="Seconds taken to rotate joint 6 to return_j6 before model 1 starts.",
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
            executable="deploy_switch",
            name="deployed_policy",
            parameters=[{
                name: ParameterValue(LaunchConfiguration(name), value_type=str)
                for name in (
                    "policy_type", "model", "repo", "model2", "repo2",
                    "model3", "repo3", "model4", "repo4",
                    "standby_pose", "standby_tol", "standby_hold",
                    "handover_pose", "handover_tol", "handover_hold", "handover_wait",
                    "n_action_steps", "blend_steps", "return_j6", "return_j6_ratio", "preroll_sec", "task",
                )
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
