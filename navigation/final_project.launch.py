from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def include(package, filename, **args):
    path = Path(get_package_share_directory(package)) / "launch" / filename
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(path)),
        launch_arguments=args.items(),
    )


def generate_launch_description():
    return LaunchDescription([
        # bringup 改為單獨啟動，方便排查硬體錯誤：
        # ros2 launch mobile_manipulator_bringup bringup.launch.py arm_controller_type:=trajectory
        include("mobile_manipulator_perception", "perception.launch.py"),
        include("mobile_manipulator_navigation", "navigation.launch.py", visualize="true"),
        # 需要 MoveIt 時取消下方註解（visualize 設 "false" 可避免多開一個 RViz 佔效能）
        # include("mobile_manipulator_moveit_config", "moveit.launch.py",
        #         visualize="false"),
    ])