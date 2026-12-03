from launch import LaunchDescription
from launch_ros.actions import Node
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    config = PathJoinSubstitution(
        [FindPackageShare("teleop"), "config", "teleop.yaml"]
    )
    nodes = []
    nodes.append(Node(
        executable = "ik",
        package = "teleop",
        name = "ik",
    ))
    nodes.append(Node(
        executable = "teleop_control", 
        package = "teleop",
        name = "teleop_control",
        parameters = [config]
    ))
    nodes.append(Node(
        executable = "default_server_endpoint",
        package = "ros_tcp_endpoint",
        name = "ros_tcp_endpoint",
        parameters = [config]
    ))
    return LaunchDescription(nodes)