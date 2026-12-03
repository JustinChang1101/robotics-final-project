import rclpy

from .robot_data_collector import RobotDataCollector
from .act import ACT
from .dit import DiT

from .utils import FPSCounter


def main(args=None):
    rclpy.init(args=args)

    collector = RobotDataCollector()

    try:
        collector.declare_parameter("policy_type", "act")
        collector.declare_parameter(
            "model", "advanced-control/act_piper_pickup_mug_any_to_any"
        )
        collector.declare_parameter(
            "repo", "advanced-control/piper_pickup_mug_any_to_any"
        )
        collector.declare_parameter(
            "task", "Pick up the green-handled screwdriver and put it into a holder"
        )

        policy_type = collector.get_parameter("policy_type").value
        model = collector.get_parameter("model").value
        repo = collector.get_parameter("repo").value
        task = collector.get_parameter("task").value

        if policy_type == "act":
            policy = ACT(model=model, repo=repo)
        elif policy_type == "dit":
            policy = DiT(model=model, repo=repo)
        else:
            raise ValueError(
                f"Unsupported policy_type: {policy_type!r}. Expected 'act' or 'dit'."
            )

        counter = 1
        control_rate = 1.0 # execute action every N callbacks
        fps_counter = FPSCounter(window_size=10)

        while rclpy.ok():
            rclpy.spin_once(collector, timeout_sec = 0.01)

            joint_state = collector.robot_data["joint_state"]
            camera_hand = collector.robot_data["camera_hand"]
            camera_chest = collector.robot_data["camera_chest"]
            camera_top = collector.robot_data["camera_top"]

            if joint_state is None or camera_hand is None or camera_chest is None:
                collector.get_logger().warn("Waiting for data...")
                continue
            if counter % control_rate != 0:
                counter += 1
                continue

            observation = {
                "observation.state": joint_state,
                "observation.images.camera_hand": camera_hand,
                "observation.images.camera_chest": camera_chest,
                "observation.images.camera_top": camera_top,
            }

            action = policy.inference(observation, task = task)

            collector.publish_action(action, joint_names=[f"piper_joint{i+1}" for i in range(len(action))])
            fps_counter.update(rclpy.clock.Clock().now().nanoseconds * 1e-9)
            collector.get_logger().info(f"FPS: {fps_counter.get_fps():.2f}")
            counter = 1

    finally:
        collector.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
