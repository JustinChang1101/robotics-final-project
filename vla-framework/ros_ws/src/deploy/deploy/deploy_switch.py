import time

import rclpy

from .robot_data_collector import RobotDataCollector
from .act import ACT
from .dit import DiT

from .utils import FPSCounter
import numpy as np
from std_msgs.msg import Bool, Float32MultiArray, Int32

def main(args=None):
    rclpy.init(args=args)

    collector = RobotDataCollector()

    try:
        collector.declare_parameter("policy_type", "act")
        collector.declare_parameter(
            "model", "advanced-control/act_piper_pour_rice_1207"
        )
        collector.declare_parameter("repo", "advanced-control/piper_pour_rice_1207")
        collector.declare_parameter("task", "Pour rice")
        # Override n_action_steps of every ACT model (how many actions of one predicted chunk
        # are executed before re-planning from new images). "none" = keep the model's own value.
        collector.declare_parameter("n_action_steps", "none")
        # Steps used to blend from the last command to the model output after a switch/resume.
        collector.declare_parameter("blend_steps", "40")
        # Speed limit right after a model switch: max joint change per step in rad (joints 1-6).
        # 0 = off. Active only for the first blend_steps + max_step_tail steps after a switch.
        collector.declare_parameter("max_step", 0.0)
        collector.declare_parameter("max_step_tail", 60)  # extra steps the limit stays on after the blend ends
        collector.declare_parameter("blend_from_last", True)  # True: blend from last command (jerk fix); False: from current joints (original)
        # Pre-roll before model index 1: first rotate joint 6 back to an absolute value (rad).
        # "none" = off.
        collector.declare_parameter("return_j6", "none")
        # Safer alternative: move joint 6 this fraction (0..1) of the way from its current value
        # to joint 6 of standby_pose, so the direction can never be wrong. Takes priority over
        # return_j6. "none" = off.
        collector.declare_parameter("return_j6_ratio", "none")
        collector.declare_parameter("preroll_sec", "2.0")
        # Models 1-3 (index). "none" means unused: with only `model` set, a single model runs.
        #   model  (index 0): pour
        #   model2 (index 1): return upright
        #   model3 (index 2): pick the sink cup
        #   model4 (index 3): hand the cup to the person
        for name in ("model2", "repo2", "model3", "repo3", "model4", "repo4"):
            collector.declare_parameter(name, "none")
        # Standby pose used to switch index 1 -> 2: comma-separated joint values in rad
        # (first N joints), e.g. "0.0,1.2,-0.8,0.0,0.5,0.0". "none" = no automatic switch.
        collector.declare_parameter("standby_pose", "none")
        collector.declare_parameter("standby_tol", "0.05")  # max |joint - standby| in rad
        collector.declare_parameter("standby_hold", "10")  # consecutive loop steps within tol
        # Handover start pose (end of model index 2 = start of model index 3). When the arm
        # reaches it, the policy pauses itself, waits handover_wait seconds, then publishes
        # /return_navigation (Bool True). "none" = no automatic pause / navigation start.
        collector.declare_parameter("handover_pose", "none")
        collector.declare_parameter("handover_tol", "0.05")
        collector.declare_parameter("handover_hold", "10")
        collector.declare_parameter("handover_wait", "3.0")  # seconds
        # Cup-centre correction for the pour model (index 0), from /cup_target [u, v, conf].
        # cup_gain: rad of joint 1 per unit of u error (0 = off; find the sign by testing).
        collector.declare_parameter("cup_gain", 0.0)
        collector.declare_parameter("cup_u_ref", 0.5)       # u where the policy pours accurately
        collector.declare_parameter("cup_max", 0.15)        # max |offset| in rad
        collector.declare_parameter("cup_min_conf", 0.5)
        collector.declare_parameter("cup_start_step", 150)  # only after this many steps in model 0
        collector.declare_parameter("cup_ramp_steps", 30)
        collector.declare_parameter("cup_lpf", 0.9)         # 0..1, higher = smoother
        policy_type = collector.get_parameter("policy_type").value
        model = collector.get_parameter("model").value
        repo = collector.get_parameter("repo").value
        task = collector.get_parameter("task").value
        extra_models = [
            (
                collector.get_parameter(f"model{i}").value,
                collector.get_parameter(f"repo{i}").value,
            )
            for i in (2, 3, 4)
        ]
        standby_str = collector.get_parameter("standby_pose").value
        standby_tol = float(collector.get_parameter("standby_tol").value)
        standby_hold = int(collector.get_parameter("standby_hold").value)
        standby = (
            None
            if standby_str == "none"
            else np.array([float(x) for x in standby_str.split(",")], dtype=np.float32)
        )
        handover_str = collector.get_parameter("handover_pose").value
        handover_tol = float(collector.get_parameter("handover_tol").value)
        handover_hold = int(collector.get_parameter("handover_hold").value)
        handover_wait = float(collector.get_parameter("handover_wait").value)
        handover = (
            None
            if handover_str == "none"
            else np.array([float(x) for x in handover_str.split(",")], dtype=np.float32)
        )

        if policy_type == "act":
            policy_class = ACT
        elif policy_type == "dit":
            policy_class = DiT
        else:
            raise ValueError(
                f"Unsupported policy_type: {policy_type!r}. Expected 'act' or 'dit'."
            )

        # Index = order of the launch arguments that are not "none":
        # 0 pour, 1 return upright, 2 pick sink cup, 3 hand over
        model_list = [(model, repo)]
        for m, r in extra_models:
            if m != "none" and r != "none":
                model_list.append((m, r))
        model_names = [m for m, _ in model_list]
        policies = [policy_class(model=m, repo=r) for m, r in model_list]
        policy = policies[0]

        n_action_steps_str = collector.get_parameter("n_action_steps").value
        if n_action_steps_str != "none":
            n_act = int(n_action_steps_str)
            for p, name in zip(policies, model_names):
                cfg = getattr(p.model, "config", None) or p.config
                if getattr(cfg, "temporal_ensemble_coeff", None) is not None:
                    collector.get_logger().warn(
                        f"{name}: temporal ensembling is on, n_action_steps stays 1"
                    )
                    continue
                if not 1 <= n_act <= cfg.chunk_size:
                    raise ValueError(
                        f"n_action_steps={n_act} must be between 1 and chunk_size={cfg.chunk_size}"
                    )
                old = cfg.n_action_steps
                cfg.n_action_steps = n_act
                p.model.reset()  # rebuild the action queue with the new length
                collector.get_logger().info(
                    f"{name}: n_action_steps {old} -> {n_act} (chunk_size {cfg.chunk_size})"
                )
        current = 0  # index of the model that is running
        standby_hits = 0
        handover_hits = 0
        steps_in_model = 0  # inference steps since the last model switch
        HANDOVER_MIN_STEPS = 30  # ignore the handover pose right after the model starts
        return_nav_at = None  # time.monotonic() deadline for publishing /return_navigation
        return_nav_pub = collector.create_publisher(Bool, "/return_navigation", 10)
        # State markers (10 Hz) so a recorder can cut the recording afterwards:
        #   /policy_paused (Bool): True = policy paused (human may be teleoperating)
        #   /active_model  (Int32): index of the model that is selected
        paused_pub = collector.create_publisher(Bool, "/policy_paused", 10)
        active_model_pub = collector.create_publisher(Int32, "/active_model", 10)
        last_marker = 0.0

        counter = 1
        control_rate = 1.0  # execute action every N loop iterations
        fps_counter = FPSCounter(window_size=10)
        pour_done_flag = 0.0
        paused = True  # start paused

        # After a model switch or resume, blend from the last command (or current joints) to the
        # model output over BLEND_STEPS steps, so the arm does not jump when the first action is
        # far away. 0 disables it.
        BLEND_STEPS = int(collector.get_parameter("blend_steps").value)
        blend_left = 0
        blend_start = None
        last_cmd = None  # last command sent to the arm (7 values)
        cup_u, cup_conf, cup_t = None, 0.0, 0.0
        cup_target, cup_offset = 0.0, 0.0

        # Pre-roll state (see return_j6 above)
        return_j6_str = collector.get_parameter("return_j6").value
        return_j6 = None if return_j6_str == "none" else float(return_j6_str)
        ratio_str = collector.get_parameter("return_j6_ratio").value
        return_j6_ratio = None if ratio_str == "none" else float(ratio_str)
        if return_j6_ratio is not None:
            if not 0.0 <= return_j6_ratio <= 1.0:
                raise ValueError(f"return_j6_ratio={return_j6_ratio} must be between 0 and 1")
            if standby is None or len(standby) < 6:
                raise ValueError("return_j6_ratio needs standby_pose with at least 6 values")
        preroll_sec = float(collector.get_parameter("preroll_sec").value)
        preroll_active = False
        preroll_from = None  # joints when the pre-roll started
        preroll_t0 = None
        preroll_j6_target = None

        def switch_model(idx, reason):
            """Switch to model idx: clear its cache and blend from the current pose."""
            nonlocal policy, current, blend_left, blend_start, standby_hits
            nonlocal handover_hits, steps_in_model, return_nav_at
            nonlocal preroll_active, preroll_from, preroll_t0
            current = idx
            preroll_active = idx == 1 and (
                return_j6 is not None or return_j6_ratio is not None
            )
            preroll_from, preroll_t0 = None, None
            policy = policies[idx]
            policy.model.reset()  # clear the old action queue / temporal ensemble buffer
            blend_left = BLEND_STEPS
            # automatic switch: start from the last command, the arm lags behind it
            blend_start = None if (paused or last_cmd is None or not bool(collector.get_parameter("blend_from_last").value)) else last_cmd.copy()
            standby_hits = 0
            handover_hits = 0
            steps_in_model = 0
            return_nav_at = None  # cancel a pending navigation start
            collector.get_logger().info(
                f"{reason} -> model {idx} ({model_names[idx]}), cache reset!"
            )

        # 0 -> 1: /pour_done becomes True
        def pour_done_cb(msg):
            nonlocal pour_done_flag
            new_flag = 1.0 if msg.data else 0.0
            if new_flag == pour_done_flag:
                return
            pour_done_flag = new_flag
            collector.get_logger().info(f"pour_done -> {pour_done_flag}")
            if len(policies) < 2:
                switch_model(0, "pour_done")  # single model: only reset the cache
            elif new_flag and current == 0:
                switch_model(1, "pour_done")
            elif not new_flag and current in (0, 1):
                switch_model(0, "pour_done reset")  # start a new pour cycle

        # 2 -> 3: /handover_start becomes True (navigation back + person seen; manual for now)
        def handover_start_cb(msg):
            nonlocal paused
            if not msg.data:
                return
            if len(policies) < 4:
                collector.get_logger().warn("handover_start ignored: model 4 is not loaded")
                return
            if current != 2:
                collector.get_logger().warn(
                    f"handover_start ignored: running model {current}, expected 2"
                )
                return
            switch_model(3, "handover_start")
            paused = False

        def select_model_cb(msg):
            nonlocal paused
            if not 0 <= msg.data < len(policies):
                collector.get_logger().warn(f"No model {msg.data}")
                return
            switch_model(msg.data, "select_model")
            paused = True
            collector.get_logger().info("PAUSED")

        def pause_cb(msg):
            nonlocal paused, blend_left, blend_start, return_nav_at, last_cmd
            nonlocal preroll_from, preroll_t0
            if msg.data != paused:
                paused = msg.data
                # the arm may have been moved while paused: forget the old last command
                blend_left, blend_start, last_cmd = BLEND_STEPS, None, None
                preroll_from, preroll_t0 = None, None  # restart from the current joints
                if not paused:
                    return_nav_at = None  # resumed by hand: cancel a pending navigation start
                policy.model.reset()
                collector.get_logger().info("PAUSED" if paused else "RUNNING")

        collector.create_subscription(Bool, "/pour_done", pour_done_cb, 10)
        collector.create_subscription(Bool, "/handover_start", handover_start_cb, 10)
        collector.create_subscription(Int32, "/select_model", select_model_cb, 10)
        collector.create_subscription(Bool, "/pause_policy", pause_cb, 10)

        def cup_target_cb(msg):
            nonlocal cup_u, cup_conf, cup_t
            if len(msg.data) >= 3:
                cup_u, cup_conf, cup_t = float(msg.data[0]), float(msg.data[2]), time.monotonic()

        collector.create_subscription(Float32MultiArray, "/cup_target", cup_target_cb, 10)

        def control_step():
            nonlocal blend_left, blend_start, standby_hits, handover_hits
            nonlocal paused, steps_in_model, return_nav_at
            nonlocal preroll_active, preroll_from, preroll_t0, preroll_j6_target
            nonlocal last_cmd, cup_target, cup_offset
            if paused:
                return

            joint_state = collector.robot_data["joint_state"]
            camera_hand = collector.robot_data["camera_hand"]
            camera_chest = collector.robot_data["camera_chest"]
            camera_top = collector.robot_data["camera_top"]

            if (
                joint_state is None
                or camera_hand is None
                or camera_chest is None
                or camera_top is None
            ):
                missing = [
                    name
                    for name, value in (
                        ("joint_state", joint_state),
                        ("camera_hand", camera_hand),
                        ("camera_chest", camera_chest),
                        ("camera_top", camera_top),
                    )
                    if value is None
                ]
                collector.get_logger().warn(
                    f"Waiting for data... missing: {', '.join(missing)}",
                    throttle_duration_sec=1.0,
                )
                return

            # Pre-roll for model index 1: rotate joint 6 back first (time based), other joints
            # held, no inference. Then the model starts from this less extreme pose.
            if preroll_active:
                now = time.monotonic()
                if preroll_from is None:
                    preroll_from = np.asarray(joint_state[:7], dtype=np.float32)
                    preroll_t0 = now
                    if return_j6_ratio is not None:
                        ref = float(standby[5])
                        preroll_j6_target = float(
                            preroll_from[5] + return_j6_ratio * (ref - preroll_from[5])
                        )
                        how = f"{return_j6_ratio:.2f} of the way to standby joint 6 ({ref:.3f})"
                    else:
                        preroll_j6_target = return_j6
                        how = "absolute return_j6"
                    collector.get_logger().info(
                        f"pre-roll: joint 6 {preroll_from[5]:.3f} -> "
                        f"{preroll_j6_target:.3f} rad ({how}) over {preroll_sec:.1f} s"
                    )
                alpha = 1.0 if preroll_sec <= 0 else min(1.0, (now - preroll_t0) / preroll_sec)
                cmd = preroll_from.copy()
                cmd[5] = preroll_from[5] + (preroll_j6_target - preroll_from[5]) * alpha
                collector.publish_action(
                    cmd, joint_names=[f"piper_joint{i+1}" for i in range(7)]
                )
                last_cmd = cmd.copy()
                if alpha >= 1.0:
                    preroll_active = False
                    policy.model.reset()
                    blend_left, blend_start = BLEND_STEPS, cmd.copy()
                    collector.get_logger().info("pre-roll done, starting model 1")
                return

            # 1 -> 2: pour_done already triggered and the arm has reached the standby pose
            if (
                standby is not None
                and current == 1
                and pour_done_flag > 0.5
                and len(policies) > 2
            ):
                diff = float(
                    np.max(
                        np.abs(
                            np.asarray(joint_state[: len(standby)], dtype=np.float32)
                            - standby
                        )
                    )
                )
                standby_hits = standby_hits + 1 if diff < standby_tol else 0
                collector.get_logger().info(
                    f"waiting for standby pose: max joint diff {diff:.3f} rad "
                    f"({standby_hits}/{standby_hold})",
                    throttle_duration_sec=2.0,
                )
                if standby_hits >= standby_hold:
                    switch_model(2, "standby pose reached")

            # Model 2 finished: the arm is back at the handover start pose -> pause itself,
            # wait handover_wait seconds, then tell navigation to start (/return_navigation)
            if (
                handover is not None
                and current == 2
                and len(policies) > 3
                and steps_in_model >= HANDOVER_MIN_STEPS
            ):
                diff = float(
                    np.max(
                        np.abs(
                            np.asarray(joint_state[: len(handover)], dtype=np.float32)
                            - handover
                        )
                    )
                )
                handover_hits = handover_hits + 1 if diff < handover_tol else 0
                collector.get_logger().info(
                    f"waiting for handover pose: max joint diff {diff:.3f} rad "
                    f"({handover_hits}/{handover_hold})",
                    throttle_duration_sec=2.0,
                )
                if handover_hits >= handover_hold:
                    paused = True
                    policy.model.reset()
                    return_nav_at = time.monotonic() + handover_wait
                    collector.get_logger().info(
                        f"handover pose reached -> PAUSED, "
                        f"/return_navigation in {handover_wait:.1f} s"
                    )
                    return

            state = np.array(joint_state, dtype=np.float32)
            state = np.append(state, np.float32(pour_done_flag)).astype(np.float32)

            expected_dim = policy.config.robot_state_feature.shape[0]
            state_input = state[:expected_dim]

            with open("/tmp/state_check.log", "w") as f:
                f.write(
                    f"expected_dim={expected_dim}, shape={state_input.shape}, values={state_input.tolist()}\n"
                )

            collector.get_logger().info(
                f"expected_dim={expected_dim}, state_input shape={state_input.shape}, values={state_input}",
                once=True,
            )

            observation = {
                "observation.state": state_input,
                "observation.images.camera_hand": camera_hand,
                "observation.images.camera_chest": camera_chest,
                "observation.images.camera_top": camera_top,
            }

            action = policy.inference(observation, task=task)

            arm_action = np.asarray(action[:7], dtype=np.float32)

            if blend_left > 0 and BLEND_STEPS > 0:
                if blend_start is None:
                    blend_start = np.asarray(joint_state[:7], dtype=np.float32)
                if blend_left == BLEND_STEPS:  # first blended step: log once
                    diffs = np.abs(arm_action - blend_start)
                    collector.get_logger().info(
                        f"switch/resume: first action differs from start "
                        f"by max {float(np.max(diffs)):.3f} rad, per joint "
                        f"{np.round(diffs, 2).tolist()}, blending over {BLEND_STEPS} steps"
                    )
                alpha = (BLEND_STEPS - blend_left + 1) / BLEND_STEPS
                alpha = alpha * alpha * (3.0 - 2.0 * alpha)  # smoothstep: gentle start and end
                arm_action = blend_start + (arm_action - blend_start) * alpha
                blend_left -= 1

            # Cup-centre correction (pour model only), from /cup_target. cup_gain 0 = off.
            gain = float(collector.get_parameter("cup_gain").value)
            if gain != 0.0 and current == 0:
                u_ref = float(collector.get_parameter("cup_u_ref").value)
                cmax = float(collector.get_parameter("cup_max").value)
                start = int(collector.get_parameter("cup_start_step").value)
                ramp_n = max(1, int(collector.get_parameter("cup_ramp_steps").value))
                lpf = float(collector.get_parameter("cup_lpf").value)
                fresh = (
                    cup_u is not None and cup_u >= 0.0
                    and cup_conf >= float(collector.get_parameter("cup_min_conf").value)
                    and time.monotonic() - cup_t < 0.5
                )
                if steps_in_model >= start and fresh:  # lost detection: hold the last target
                    ramp = min(1.0, (steps_in_model - start) / ramp_n)
                    cup_target = float(np.clip(gain * (cup_u - u_ref), -cmax, cmax)) * ramp
                cup_offset = lpf * cup_offset + (1.0 - lpf) * cup_target
                arm_action = arm_action.copy()
                arm_action[0] += cup_offset
                collector.get_logger().info(
                    f"cup u={cup_u} offset={cup_offset:+.3f} rad (step {steps_in_model})",
                    throttle_duration_sec=1.0,
                )
            elif current != 0:
                cup_target, cup_offset = 0.0, 0.0

            # Speed limit only right after a model switch: blend period + max_step_tail extra steps.
            max_step = float(collector.get_parameter("max_step").value)
            tail = int(collector.get_parameter("max_step_tail").value)
            if (
                max_step > 0.0
                and last_cmd is not None
                and steps_in_model < BLEND_STEPS + tail
            ):
                arm_action = arm_action.copy()
                arm_action[:6] = last_cmd[:6] + np.clip(
                    arm_action[:6] - last_cmd[:6], -max_step, max_step
                )

            collector.publish_action(
                arm_action, joint_names=[f"piper_joint{i+1}" for i in range(7)]
            )
            last_cmd = arm_action.copy()
            steps_in_model += 1
            fps_counter.update(rclpy.clock.Clock().now().nanoseconds * 1e-9)
            collector.get_logger().info(f"FPS: {fps_counter.get_fps():.2f}")

        if len(policies) > 3 and handover is None:
            collector.get_logger().warn(
                "handover_pose not set: after model 2, pause with /pause_policy and "
                "start navigation by hand"
            )
        if len(policies) > 2 and standby is None:
            collector.get_logger().warn(
                "standby_pose not set: switch 1 -> 2 must be done manually "
                "with /select_model 2"
            )
        collector.get_logger().info(
            f"deploy_switch ready with {len(policies)} model(s) {model_names}, PAUSED. "
            "Press left grip to start."
        )

        # spin_once runs only ONE callback per call. Cameras, joint state, /pour_done and /pause_policy
        # all share one thread, so before each inference we drain every message that has already arrived;
        # otherwise /pour_done waits behind several camera messages and is received many loops late.
        DRAIN_MAX = 30

        while rclpy.ok():
            rclpy.spin_once(collector, timeout_sec=0.01)
            for _ in range(DRAIN_MAX):
                rclpy.spin_once(collector, timeout_sec=0.0)
            if time.monotonic() - last_marker >= 0.1:
                last_marker = time.monotonic()
                paused_pub.publish(Bool(data=paused))
                active_model_pub.publish(Int32(data=current))
            if return_nav_at is not None and time.monotonic() >= return_nav_at:
                return_nav_at = None
                return_nav_pub.publish(Bool(data=True))
                collector.get_logger().info("published /return_navigation")
            if counter % control_rate != 0:
                counter += 1
                continue
            control_step()
            counter = 1

    finally:
        collector.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()