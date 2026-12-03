# Robot Description

This ROS package contains the robot description files for the Mira robot.

## Generate the URDF

Use the following command to generate a URDF file from the Xacro file:

```bash
ros2 run xacro xacro mira_description/urdf/mira.xacro -o mira_description/mira.urdf
```

## Visualize the URDF

To visualize the URDF file in VS Code, you can use the [URDF Visualizer](https://marketplace.visualstudio.com/items?itemName=morningfrog.urdf-visualizer) extension.

Make sure to configure `.vscode/settings.json` correctly:

```json
{
  "urdf-visualizer.packages": {
    "mira_description": "ros_ws/src/mira_description"
  }
}
```