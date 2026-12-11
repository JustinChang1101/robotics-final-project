import subprocess
import time
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint
from sensor_msgs.msg import JointState
import copy
from geometry_msgs.msg import PoseStamped
from moveit_msgs.srv import GetCartesianPath
from tf2_ros import Buffer, TransformListener

# 依據 mobile_manipulator.srdf 定義的規劃群組與關節名稱
ARM_GROUP = "arm"
ARM_JOINTS = [
    "piper_joint1",
    "piper_joint2",
    "piper_joint3",
    "piper_joint4",
    "piper_joint5",
    "piper_joint6",
]
GRIPPER_JOINT = "piper_joint7"

# 初始安全位置 (手臂收回、夾爪閉合)
INITIAL_JOINTS = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

# 下一個VLA的起始位置
FINAL_JOINTS = [-0.26, 2.02, -0.43, -0.02, -0.94, -0.07]

# 桌上固定放置點 (右半邊桌面的某個點)
PLACE_JOINTS = [
    -0.437390856,
    2.603883324,
    -1.373871996,
    -0.571081672,
    -1.1203409,
    0.0,
]

PARTIAL_OPEN_DELTA = 0.008  # 微開增量
FULL_OPEN_WIDTH = 0.035
RETREAT_DISTANCE_X = -0.08  # 沿 base_footprint 的 -X 方向水平往後撤退一點點

# 第六軸回正目標角度（弧度）與夾爪張開角度，數值為馬達轉動的弧度
UPRIGHT_JOINT6 = 0.0
GRIPPER_OPEN = 0.035


def stop_vla_process():
    """送出 SIGINT (等同 Ctrl+C) 安全停止 VLA 推論節點，讓手臂停留在當前傾斜位置"""
    print("[System] 正在停止 VLA 推論節點 (deployed_policy)...")
    subprocess.run(["pkill", "-INT", "-f", "deployed_policy"])
    time.sleep(0.5)


class MoveItTopicExecutor(Node):
    def __init__(self):
        super().__init__("moveit_topic_executor")

        # 1. 建立連線至 MoveIt 核心規劃器的 Action Client
        self._move_client = ActionClient(self, MoveGroup, "/move_action")

        # 2. 建立直接控制 Piper 手臂與夾爪的 Publisher（對接 /arm 節點）
        self._cmd_pub = self.create_publisher(JointState, "/piper_joint_cmd", 10)

        # 3. 訂閱即時關節狀態，用來讀取倒完料當下的 6 軸角度與夾爪握持寬度
        self.latest_joints = {}
        self._state_sub = self.create_subscription(
            JointState, "/piper_joint_states", self._joint_state_cb, 10
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.cartesian_client = self.create_client(
            GetCartesianPath, '/compute_cartesian_path'
        )

    def _joint_state_cb(self, msg: JointState):
        for name, pos in zip(msg.name, msg.position):
            self.latest_joints[name] = pos

    def wait_for_current_state(self, timeout_sec: float = 5.0):
        """等待並取得當下完整的 7 個關節（6軸手臂 + 1軸夾爪）即時角度"""
        required = ARM_JOINTS + [GRIPPER_JOINT]
        start_time = time.time()
        while not all(j in self.latest_joints for j in required):
            if time.time() - start_time > timeout_sec:
                raise RuntimeError("等待 /piper_joint_states 超時，請確認 ROS_DOMAIN_ID=1 與 /arm 驅動已開啟")
            rclpy.spin_once(self, timeout_sec=0.05)

        current_arm = [float(self.latest_joints[j]) for j in ARM_JOINTS]
        current_gripper = float(self.latest_joints[GRIPPER_JOINT])
        return current_arm, current_gripper

    def _publish_piper_cmd(self, arm_positions: list, gripper_pos: float):
        """組裝 7 軸 JointState 訊息並發送給 /piper_joint_cmd"""
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = ARM_JOINTS + [GRIPPER_JOINT]
        msg.position = [float(p) for p in arm_positions] + [float(gripper_pos)]
        self._cmd_pub.publish(msg)

    def plan_and_execute_arm(
        self,
        target_arm_joints: list,
        gripper_hold_pos: float,
        speed_scale: float = 0.2,
    ) -> bool:
        """請 MoveIt 規劃無碰撞軌跡 (plan_only=True)，再由 Python 依時間戳記逐點發布執行"""
        self._move_client.wait_for_server()

        goal_msg = MoveGroup.Goal()
        goal_msg.request.group_name = ARM_GROUP
        goal_msg.request.num_planning_attempts = 10
        goal_msg.request.allowed_planning_time = 5.0
        goal_msg.request.max_velocity_scaling_factor = speed_scale
        goal_msg.request.max_acceleration_scaling_factor = speed_scale

        constraints = Constraints()
        for name, angle in zip(ARM_JOINTS, target_arm_joints):
            jc = JointConstraint()
            jc.joint_name = name
            jc.position = float(angle)
            jc.tolerance_above = 0.01
            jc.tolerance_below = 0.01
            jc.weight = 1.0
            constraints.joint_constraints.append(jc)

        goal_msg.request.goal_constraints.append(constraints)
        goal_msg.planning_options.plan_only = True  # 只請 MoveIt 算軌跡，由本程式轉發給 /piper_joint_cmd

        self.get_logger().info(f"正在向 MoveIt 請求規劃 -> 目標: {[round(x, 4) for x in target_arm_joints]}")
        send_future = self._move_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self, send_future)

        goal_handle = send_future.result()
        if not goal_handle.accepted:
            self.get_logger().error("MoveIt 拒絕規劃請求（目標可能超出關節極限或發生碰撞）")
            return False

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        result = result_future.result().result

        if result.error_code.val != 1:
            self.get_logger().error(f"MoveIt 規劃失敗，錯誤碼: {result.error_code.val}")
            return False

        traj = result.planned_trajectory.joint_trajectory
        traj_joint_names = traj.joint_names
        points = traj.points
        self.get_logger().info(f"規劃成功！共 {len(points)} 個軌跡點，開始執行...")

        prev_time = 0.0
        for pt in points:
            curr_time = pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9
            dt = max(0.0, curr_time - prev_time)
            if dt > 0.0:
                time.sleep(dt)
            prev_time = curr_time

            pos_map = dict(zip(traj_joint_names, pt.positions))
            ordered_arm = [pos_map[j] for j in ARM_JOINTS]
            self._publish_piper_cmd(ordered_arm, gripper_hold_pos)

        self.get_logger().info("該段軌跡執行完畢！")
        return True

    def move_gripper_smoothly(self, target_gripper_pos: float, duration: float = 0.6, steps: int = 15):
        """鎖定當下手臂 6 軸角度，平滑開合夾爪"""
        current_arm, start_gripper = self.wait_for_current_state()
        self.get_logger().info(f"正在移動夾爪: {start_gripper:.4f} -> {target_gripper_pos:.4f}")

        dt = duration / steps
        for i in range(1, steps + 1):
            alpha = i / steps
            interp_gripper = start_gripper + (target_gripper_pos - start_gripper) * alpha
            self._publish_piper_cmd(current_arm, interp_gripper)
            time.sleep(dt)

    def retreat_backward(self, distance_x: float, hold_gripper_width: float) -> bool:
        """沿 base_footprint 水平往後直線撤退指定距離，同時維持指定夾爪寬度"""
        if not self.cartesian_client.wait_for_service(timeout_sec=2.0):
            self.get_logger().warn('/compute_cartesian_path 服務未就緒，略過直線後撤')
            return False

        try:
            # 取得目前末端連桿（piper_link6）在 base_footprint 下的空間座標
            trans = self.tf_buffer.lookup_transform(
                'base_footprint', 'piper_link6', rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=1.0)
            )
        except Exception as e:
            self.get_logger().warn(f'查詢末端座標失敗，略過直線後撤: {e}')
            return False

        start_pose = PoseStamped()
        start_pose.header.frame_id = 'base_footprint'
        start_pose.pose.position.x = trans.transform.translation.x
        start_pose.pose.position.y = trans.transform.translation.y
        start_pose.pose.position.z = trans.transform.translation.z
        start_pose.pose.orientation = trans.transform.rotation

        # 設定目標點：高度 Z 與姿態完全不變，僅在 X 軸往後退
        target_pose = copy.deepcopy(start_pose.pose)
        target_pose.position.x += distance_x

        req = GetCartesianPath.Request()
        req.header.frame_id = 'base_footprint'
        req.group_name = 'arm'
        req.link_name = 'piper_link6'
        req.waypoints = [target_pose]
        req.max_step = 0.01          # 每 1 cm 插值一個路徑點
        req.jump_threshold = 0.0
        req.avoid_collisions = True

        future = self.cartesian_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        res = future.result()

        if res is None or res.fraction < 0.8:
            self.get_logger().warn(f'直線後撤規劃完整度不足 ({getattr(res, "fraction", 0):.2f})')
            return False

        # 呼叫你原本用來播放 JointTrajectory 的函式，並保持微開寬度
        self.execute_trajectory(res.solution.joint_trajectory, gripper_width=hold_gripper_width)
        return True

    def release_and_finish(self, grabbed_gripper_width: float):
        """放下杯子後的三段式安全撤離流程"""
        # 步驟 1：微開夾爪（解除夾持力但保留側向防倒護欄）
        partial_width = min(grabbed_gripper_width + PARTIAL_OPEN_DELTA, FULL_OPEN_WIDTH)
        self.get_logger().info(f'1. 微開夾爪至 {partial_width:.4f} m，讓杯子平穩落桌...')
        self.send_gripper_only(partial_width)
        time.sleep(0.3)

        # 步驟 2：維持微開狀態，水平往後撤離杯身 8 cm
        self.get_logger().info('2. 水平往後撤退 8 cm 脫離杯身範圍...')
        self.retreat_backward(RETREAT_DISTANCE_X, hold_gripper_width=partial_width)

        # 步驟 3：完全張開夾爪，並移動到下一個 VLA 任務的起始姿勢 FINAL_JOINTS
        self.get_logger().info('3. 全開夾爪並前往 FINAL_JOINTS...')
        self.send_gripper_only(FULL_OPEN_WIDTH)
        time.sleep(0.2)
        self.plan_and_execute_joints(FINAL_JOINTS, gripper_width=FULL_OPEN_WIDTH)


def main():
    # 1. 收到視覺停止訊號後，先停掉 VLA 讓手臂停在當前位置
    stop_vla_process()

    rclpy.init()
    executor = MoveItTopicExecutor()

    try:
        # 2. 讀取倒完料當下的實際關節角度與夾爪寬度
        current_arm, hold_gripper = executor.wait_for_current_state()
        executor.get_logger().info(
            f"讀取到停機姿態 -> 前五軸保持: {[round(x, 4) for x in current_arm[:5]]}, "
            f"第六軸目前: {current_arm[5]:.4f} -> 目標: {UPRIGHT_JOINT6}, "
            f"夾爪維持寬度: {hold_gripper:.4f}"
        )

        # 3. 第一步：前五軸保持原地不動，只把第六軸 (index 5) 轉正為 0.0
        upright_joints = list(current_arm)
        upright_joints[5] = UPRIGHT_JOINT6
        if not executor.plan_and_execute_arm(upright_joints, gripper_hold_pos=hold_gripper, speed_scale=0.2):
            return

        # 4. 第二步：維持夾爪握持寬度，平穩移動到桌上固定放置點 (PLACE_JOINTS)
        if not executor.plan_and_execute_arm(PLACE_JOINTS, gripper_hold_pos=hold_gripper, speed_scale=0.2):
            return

        # 5. 第三步：先微開夾爪（解除夾持力，同時保留兩側護欄防倒）
        partial_gripper = min(hold_gripper + PARTIAL_OPEN_OFFSET, GRIPPER_OPEN)
        executor.get_logger().info(
            f"微開夾爪釋放杯子: {hold_gripper:.4f} -> {partial_gripper:.4f}"
        )
        executor.move_gripper_smoothly(partial_gripper, duration=0.4)

        # 6. 第四步：維持微開寬度，水平往後撤退 8 cm 脫離杯身範圍
        if not executor.plan_and_execute_retreat(dx=-0.08, gripper_hold_pos=partial_gripper, speed_scale=0.2):
            return

        # 7. 第五步：完全脫離杯身後，再將夾爪全開
        executor.move_gripper_smoothly(GRIPPER_OPEN, duration=0.4)

        # 8. 第六步：夾爪保持全開，安全抬升並回到下一個 VLA 的起始姿勢 (FINAL_JOINTS)
        executor.plan_and_execute_arm(FINAL_JOINTS, gripper_hold_pos=GRIPPER_OPEN, speed_scale=0.2)

    finally:
        executor.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()