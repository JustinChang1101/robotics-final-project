#!/usr/bin/env python3
"""
MIRA 期末專題整合主程式 (~/robotics-final-project/run_final_project.py)
執行環境：MIRA 主機 pixi 環境 (ROS_DOMAIN_ID=0)
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult

# 專案路徑設定
ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "voice"))
sys.path.insert(0, str(ROOT_DIR / "navigation"))

from voice_interaction import run_voice_command_loop, speak  # noqa: E402
from nav_to_goal import navigate_to_waypoint  # noqa: E402


# ==============================================================================
# 【使用者設定區】請在此填入 4 個 ACT 模型的權重與資料集名稱，以及階段二模式
# ==============================================================================
CONFIG = {
    # 階段二模式選擇：
    #   "moveit" -> 使用 manipulation/recover_and_place.py 固定軌跡回正並放杯
    #   "act"    -> 使用下方 stage2 ACT 模型回正並放杯
    "STAGE2_MODE": "moveit",

    # 4 個階段的 ACT 模型參數 (對應 vla-framework/README.md 的 deploy.launch.py)
    "STAGE1_ACT": {
        "policy_type": "act",
        "model": "advanced-control/act_stage1_pour",        # TODO: 換成階段一(抓杯+倒料)模型
        "repo": "advanced-control/piper_stage1_pour",       # TODO: 換成階段一資料集
        "default_task": "Pick up the bottle and pour into the cup",
    },
    "STAGE2_ACT": {
        "policy_type": "act",
        "model": "advanced-control/act_stage2_place",       # TODO: 換成階段二(回正+放杯)模型
        "repo": "advanced-control/piper_stage2_place",      # TODO: 換成階段二資料集
        "default_task": "Place the bottle back on the table",
    },
    "STAGE3_ACT": {
        "policy_type": "act",
        "model": "advanced-control/act_stage3_pickup_cup",  # TODO: 換成階段三(拿倒好的杯子)模型
        "repo": "advanced-control/piper_stage3_pickup_cup", # TODO: 換成階段三資料集
        "default_task": "Pick up the filled cup",
    },
    "STAGE4_ACT": {
        "policy_type": "act",
        "model": "advanced-control/act_stage4_handover",    # TODO: 換成階段四(遞杯給使用者)模型
        "repo": "advanced-control/piper_stage4_handover",   # TODO: 換成階段四資料集
        "default_task": "Hand over the cup to the user",
    },

    # 導航站點設定 (對應 navigation/waypoints.yaml)
    "PICKUP_WAYPOINT": "pickup_station",
    "PICKUP_APPROACH_DIST": 0.40,   # 到達桌子點後往前直線靠近距離 (公尺)
    "HANDOVER_WAYPOINT": "handover_zone",
    "HANDOVER_APPROACH_DIST": 0.00, # 到達使用者點後不再額外前衝，避免撞到人

    # ACT 結束判定參數
    "ARM_JOINTS": [
        "piper_joint1", "piper_joint2", "piper_joint3",
        "piper_joint4", "piper_joint5", "piper_joint6",
    ],
    "GRIPPER_JOINT": "piper_joint7",
    "GRIPPER_OPEN_THRESH": 0.025,   # 大於此值視為夾爪已張開 (放開物體)
    "GRIPPER_HOLD_THRESH": 0.028,   # 小於此值視為夾爪已閉合 (握住杯子)
    "STILL_DELTA_THRESH": 0.015,    # 連續取樣間最大關節變化量小於此弧度視為靜止
}
# ==============================================================================


class MiraOrchestratorNode(Node):
    """負責監控所有自訂 Bool Topic、關節狀態，並協調各模組切換的 ROS 2 節點"""

    def __init__(self):
        super().__init__("mira_final_project_orchestrator")

        # 自訂狀態旗標
        self.pour_done = False
        self.return_navigation = False
        self.handover_start = False
        self.policy_paused = False

        # 即時關節角度紀錄
        self.latest_joints: dict[str, float] = {}

        # Publishers
        self.pause_pub = self.create_publisher(Bool, "/pause_policy", 10)
        self.pour_done_pub = self.create_publisher(Bool, "/pour_done", 10)
        self.return_nav_pub = self.create_publisher(Bool, "/return_navigation", 10)
        self.handover_start_pub = self.create_publisher(Bool, "/handover_start", 10)

        # Subscribers
        self.create_subscription(Bool, "/pour_done", self._pour_done_cb, 10)
        self.create_subscription(Bool, "/return_navigation", self._return_nav_cb, 10)
        self.create_subscription(Bool, "/handover_start", self._handover_start_cb, 10)
        self.create_subscription(Bool, "/pause_policy", self._pause_policy_cb, 10)
        self.create_subscription(JointState, "/piper_joint_states", self._joint_cb, 10)

    def _pour_done_cb(self, msg: Bool):
        if msg.data and not self.pour_done:
            self.get_logger().info("[Topic 事件] 收到 /pour_done = True！")
        self.pour_done = msg.data

    def _return_nav_cb(self, msg: Bool):
        if msg.data and not self.return_navigation:
            self.get_logger().info("[Topic 事件] 收到 /return_navigation = True！")
        self.return_navigation = msg.data

    def _handover_start_cb(self, msg: Bool):
        if msg.data and not self.handover_start:
            self.get_logger().info("[Topic 事件] 收到 /handover_start = True！")
        self.handover_start = msg.data

    def _pause_policy_cb(self, msg: Bool):
        self.policy_paused = msg.data

    def _joint_cb(self, msg: JointState):
        for name, pos in zip(msg.name, msg.position):
            self.latest_joints[name] = float(pos)

    def publish_flag(self, pub, topic_name: str, value: bool):
        msg = Bool()
        msg.data = value
        pub.publish(msg)
        self.get_logger().info(f"[Topic 發布] {topic_name} -> {value}")

    def spin_sleep(self, seconds: float):
        """在等待期間持續處理 ROS 2 Callback"""
        end_t = time.time() + seconds
        while rclpy.ok() and time.time() < end_t:
            rclpy.spin_once(self, timeout_sec=0.05)

    def preflight_check(self) -> bool:
        """啟動前檢查底層硬體與 ROS 2 通訊是否全部就緒"""
        print("\n" + "=" * 65)
        print("[檢查 0/7] 正在進行系統連線與硬體就緒檢查 (Preflight Check)...")
        print("=" * 65)

        domain_id = os.environ.get("ROS_DOMAIN_ID", "0")
        print(f"  • 目前 ROS_DOMAIN_ID = {domain_id}")

        # 等待 1.5 秒收集網路節點資訊
        self.spin_sleep(1.5)

        arm_subs = self.count_subscribers("/piper_joint_cmd")
        arm_pubs = self.count_publishers("/piper_joint_cmd")
        state_pubs = self.count_publishers("/piper_joint_states")

        print(f"  • /piper_joint_cmd    -> 訂閱者(/arm): {arm_subs} | 發布者(佔用中): {arm_pubs}")
        print(f"  • /piper_joint_states -> 發布者(/arm): {state_pubs}")

        if arm_subs == 0 or state_pubs == 0:
            print("\n[錯誤] 偵測不到機械手臂底層驅動 (/arm)！")
            print("  請確認：")
            print("  1. isaac-ros 容器內已執行 final_project.launch.py 且 can_piper 正常。")
            print("  2. final_project.launch.py 中未將 /piper_joint_cmd 關閉 (若 arm_controller_type='trajectory' 導致無訂閱者請移除該參數)。")
            return False

        if arm_pubs > 0:
            print("\n[警告] 目前有其他節點正在發布 /piper_joint_cmd（可能是未關閉的 teleop/ik 或舊 ACT）！")
            print("  建議先關閉殘留節點，避免搶奪手臂控制權。")
            return False

        if CONFIG["STAGE2_MODE"] == "moveit":
            move_servers = self.count_subscribers("/move_action/_action/send_goal")
            print(f"  • MoveIt (/move_action) -> 伺服器在線數: {move_servers}")
            if move_servers == 0:
                print("\n[錯誤] STAGE2_MODE 設為 'moveit'，但偵測不到 MoveIt 規劃服務！")
                print("  請在 isaac-ros 容器內另開視窗執行：")
                print("  ros2 launch mobile_manipulator_moveit_config moveit.launch.py visualize:=false")
                return False

        print("[檢查通過] 底層手臂、感測器與規劃服務皆已正常連線！\n")
        return True

    def wait_until_arm_released(self, timeout_sec: float = 5.0) -> bool:
        """確保 /piper_joint_cmd 的發布者歸零，防止前後階段控制權重疊"""
        start_t = time.time()
        while rclpy.ok() and (time.time() - start_t < timeout_sec):
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.count_publishers("/piper_joint_cmd") == 0:
                return True
        print(f"[警告] 等待 {timeout_sec}s 後 /piper_joint_cmd 仍有殘留發布者！")
        return False

    def get_current_arm_and_gripper(self):
        required = CONFIG["ARM_JOINTS"] + [CONFIG["GRIPPER_JOINT"]]
        if not all(j in self.latest_joints for j in required):
            return None, None
        arm = [self.latest_joints[j] for j in CONFIG["ARM_JOINTS"]]
        gripper = self.latest_joints[CONFIG["GRIPPER_JOINT"]]
        return arm, gripper

    def wait_for_act_completion(
        self,
        stage_name: str,
        proc: subprocess.Popen,
        mode: str,
        min_sec: float = 4.0,
        still_hold_sec: float = 0.8,
        timeout_sec: float = 25.0,
    ) -> bool:
        """
        監控階段二、三、四 ACT 的執行狀態：
        - mode == 'place':    最小時間後，夾爪已張開 (>0.025) 且手臂靜止持續 still_hold_sec
        - mode == 'grasp':    最小時間後，夾爪已握住 (<0.028) 且手臂靜止持續 still_hold_sec
        - mode == 'handover': 最小時間後，夾爪張開(人接走) 或 手臂伸出靜止持續 still_hold_sec
        """
        start_t = time.time()
        still_since = None
        prev_arm = None
        last_print_t = 0.0

        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            elapsed = time.time() - start_t

            # 檢查子程序是否異常提前崩潰
            if proc.poll() is not None:
                print(f"[錯誤] {stage_name} 的 ACT 程序意外提前結束 (exit code={proc.returncode})！")
                return False

            if elapsed > timeout_sec:
                print(f"[提示] {stage_name} 達到最大運行時間 ({timeout_sec}s)，自動結束本階段。")
                return True

            arm, gripper = self.get_current_arm_and_gripper()
            if arm is None:
                continue

            max_delta = 999.0
            if prev_arm is not None:
                max_delta = max(abs(a - b) for a, b in zip(arm, prev_arm))
            prev_arm = arm

            # 檢查目標條件是否滿足
            is_still = max_delta < CONFIG["STILL_DELTA_THRESH"]
            if mode == "place":
                condition_ok = is_still and (gripper > CONFIG["GRIPPER_OPEN_THRESH"])
            elif mode == "grasp":
                condition_ok = is_still and (gripper < CONFIG["GRIPPER_HOLD_THRESH"])
            elif mode == "handover":
                # 人拿走杯子 (夾爪打開) 或 手臂穩穩遞在空中超過 still_hold_sec
                condition_ok = (gripper > CONFIG["GRIPPER_OPEN_THRESH"]) or is_still
            else:
                condition_ok = is_still

            if elapsed >= min_sec and condition_ok:
                if still_since is None:
                    still_since = time.time()
                elif time.time() - still_since >= still_hold_sec:
                    print(
                        f"[完成] {stage_name} 達成結束條件 (運行 {elapsed:.1f}s | "
                        f"夾爪={gripper:.4f} | 最大關節變化={max_delta:.4f} rad)"
                    )
                    return True
            else:
                still_since = None

            if time.time() - last_print_t >= 1.5:
                print(
                    f"  [{stage_name} 監控中] 已運行 {elapsed:.1f}s | "
                    f"夾爪={gripper:.4f} | 關節變化={max_delta:.4f} rad"
                )
                last_print_t = time.time()

        return False


def start_act_process(stage_cfg: dict, task_prompt: str) -> subprocess.Popen:
    """啟動 vla-framework 的 ACT 推論節點（建立獨立 Process Group 以便乾淨關閉）"""
    vla_dir = ROOT_DIR / "vla-framework"
    cmd = [
        "pixi", "run", "ros2", "launch", "deploy", "deploy.launch.py",
        f"policy_type:={stage_cfg['policy_type']}",
        f"model:={stage_cfg['model']}",
        f"repo:={stage_cfg['repo']}",
        f"task:={task_prompt}",
    ]
    print(f"[執行指令] (於 {vla_dir}) {' '.join(cmd)}")
    return subprocess.Popen(
        cmd,
        cwd=str(vla_dir),
        start_new_session=True,
    )


def stop_process_group(proc: subprocess.Popen | None, name: str):
    """發送 SIGINT 安全關閉整個子程序群組（包含 launch 衍生的所有節點）"""
    if proc is None or proc.poll() is not None:
        return
    print(f"[停止程序] 正在安全關閉 {name} (PGID={proc.pid})...")
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        proc.wait(timeout=6.0)
        print(f"[停止完成] {name} 已正常退出。")
    except subprocess.TimeoutExpired:
        print(f"[警告] {name} 未在 6 秒內退出，改送 SIGTERM 強制結束...")
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=3.0)
    except ProcessLookupError:
        pass


def pause_if_requested(step_mode: bool, next_step_desc: str):
    """若開啟 --step-by-step 模式，每階段前暫停等待使用者按 Enter 確認"""
    if step_mode:
        input(f"\n>>> [單步確認模式] 按下 Enter 鍵開始執行：{next_step_desc} ...")


def main() -> int:
    parser = argparse.ArgumentParser(description="MIRA 期末專題整合控制主程式")
    parser.add_argument(
        "--step-by-step",
        action="store_true",
        help="開啟單步測試模式：每個階段開始前暫停，按 Enter 才繼續執行",
    )
    parser.add_argument(
        "--skip-voice",
        action="store_true",
        help="測試用：跳過麥克風錄音，直接讀取現有的 voice/command.json",
    )
    args = parser.parse_args()

    rclpy.init()
    node = MiraOrchestratorNode()
    navigator = BasicNavigator()

    active_act_proc: subprocess.Popen | None = None
    fill_proc: subprocess.Popen | None = None

    try:
        # ======================================================================
        # 階段 0：系統連線與硬體檢查
        # ======================================================================
        if not node.preflight_check():
            return 1

        # 重置所有自訂旗標為 False
        node.publish_flag(node.pause_pub, "/pause_policy", False)
        node.publish_flag(node.pour_done_pub, "/pour_done", False)
        node.publish_flag(node.return_nav_pub, "/return_navigation", False)
        node.publish_flag(node.handover_start_pub, "/handover_start", False)

        # ======================================================================
        # 階段 1：語音辨識 (Voice Interaction)
        # ======================================================================
        pause_if_requested(args.step_by_step, "階段 1：語音辨識使用者需求")
        print("\n" + "=" * 65)
        print("[階段 1/7] 啟動語音互動模組，聆聽使用者指令...")
        print("=" * 65)

        cmd_json_path = ROOT_DIR / "voice" / "command.json"
        if args.skip_voice:
            if not cmd_json_path.exists():
                print(f"[錯誤] 找不到 {cmd_json_path}，無法使用 --skip-voice！")
                return 1
            voice_data = json.loads(cmd_json_path.read_text(encoding="utf-8"))
            print(f"[測試模式] 直接讀取現有 command.json: {voice_data}")
        else:
            voice_data = run_voice_command_loop()

        item = voice_data.get("item", "water")
        amount = voice_data.get("amount", "half")
        target_ratio = float(voice_data.get("amount_ratio", 0.5))
        # 安全上限保護 (對齊你們 README 的 0.8 上限)
        target_ratio = min(max(target_ratio, 0.1), 0.8)
        print(f"[階段 1 完成] 目標物品='{item}', 份量='{amount}' (目標液位比例={target_ratio:.2f})")

        # ======================================================================
        # 階段 2：導航前往工作桌 (Navigation -> pickup_station)
        # ======================================================================
        pause_if_requested(args.step_by_step, f"階段 2：導航至桌子 ({CONFIG['PICKUP_WAYPOINT']})")
        print("\n" + "=" * 65)
        print(f"[階段 2/7] 正在導航前往工作桌 ({CONFIG['PICKUP_WAYPOINT']})...")
        print("=" * 65)

        if not navigate_to_waypoint(navigator, CONFIG["PICKUP_WAYPOINT"]):
            print("[錯誤] 導航前往工作桌失敗，任務終止！")
            return 1

        if CONFIG["PICKUP_APPROACH_DIST"] > 0.0:
            print(f"[階段 2] 抵達準備點，低速直線靠近桌子 {CONFIG['PICKUP_APPROACH_DIST']} m...")
            navigator.driveOnHeading(
                dist=CONFIG["PICKUP_APPROACH_DIST"], speed=0.06, time_allowance=10
            )
            while not navigator.isTaskComplete():
                rclpy.spin_once(node, timeout_sec=0.05)
            if navigator.getResult() != TaskResult.SUCCEEDED:
                print("[警告] 低速靠近未回傳 SUCCEEDED，請確認車身與桌子距離是否安全。")

        print("[階段 2 完成] 已就定位於工作桌前！")

        # ======================================================================
        # 階段 3：執行階段一 ACT (抓杯並倒料) + 液位偵測停止 (/pour_done)
        # ======================================================================
        pause_if_requested(args.step_by_step, "階段 3：啟動倒料 ACT 與視覺液位監控")
        print("\n" + "=" * 65)
        print(f"[階段 3/7] 啟動階段一 ACT（抓取與倒料）及視覺液位估測（目標 {target_ratio*100:.0f}%）...")
        print("=" * 65)

        node.pour_done = False
        node.publish_flag(node.pause_pub, "/pause_policy", False)

        # 3A. 啟動 fill_level_estimation/main.py 監控胸前相機液位
        fill_dir = ROOT_DIR / "fill_level_estimation"
        fill_cmd = [
            "pixi", "run", "python", "main.py",
            "--source", "chest",
            "--target", str(target_ratio),
        ]
        print(f"[啟動視覺] {' '.join(fill_cmd)}")
        fill_proc = subprocess.Popen(
            fill_cmd,
            cwd=str(fill_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )

        # 用背景執行緒即時監看 fill_level_estimation 輸出 (相容尚未加 /pour_done 的版本)
        stdout_stop_triggered = threading.Event()

        def _watch_fill_stdout():
            assert fill_proc.stdout is not None
            for line in fill_proc.stdout:
                line_clean = line.strip()
                if line_clean:
                    print(f"  [視覺液位] {line_clean}")
                if "STOP_POURING:" in line_clean:
                    stdout_stop_triggered.set()

        threading.Thread(target=_watch_fill_stdout, daemon=True).start()

        # 3B. 啟動階段一 ACT 模型
        stage1_task = f"Pick up the {item} and pour to {amount}"
        active_act_proc = start_act_process(CONFIG["STAGE1_ACT"], stage1_task)

        # 3C. 等待 /pour_done == True 或視覺輸出 STOP_POURING
        print("[階段 3 監控中] 等待倒料達到目標液位...")
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)

            if active_act_proc.poll() is not None:
                print(f"[錯誤] 階段一 ACT 意外提前結束 (code={active_act_proc.returncode})！")
                return 1

            if node.pour_done or stdout_stop_triggered.is_set():
                print("[階段 3 觸發] 液位已達標！立即發布 /pause_policy = True 並停止倒料 ACT！")
                node.publish_flag(node.pause_pub, "/pause_policy", True)
                if not node.pour_done:
                    node.publish_flag(node.pour_done_pub, "/pour_done", True)
                break

        # 立即關閉階段一 ACT 與視覺液位程序，讓手臂停在當前角度
        stop_process_group(active_act_proc, "階段一 ACT (倒料)")
        active_act_proc = None
        stop_process_group(fill_proc, "視覺液位估測 (fill_level_estimation)")
        fill_proc = None
        node.wait_until_arm_released()
        print("[階段 3 完成] 倒料已停止且控制權已安全釋放！")

        # ======================================================================
        # 階段 4：手臂回正並把容器放回桌上 (MoveIt 或 階段二 ACT)
        # ======================================================================
        pause_if_requested(args.step_by_step, f"階段 4：手臂回正並放杯 (模式={CONFIG['STAGE2_MODE']})")
        print("\n" + "=" * 65)
        print(f"[階段 4/7] 執行手臂回正與放杯（目前模式: {CONFIG['STAGE2_MODE']}）...")
        print("=" * 65)

        if CONFIG["STAGE2_MODE"] == "moveit":
            recover_script = ROOT_DIR / "manipulation" / "recover_and_place.py"
            res = subprocess.run(["pixi", "run", "python", str(recover_script)], cwd=str(ROOT_DIR))
            if res.returncode != 0:
                print(f"[錯誤] recover_and_place.py 執行失敗 (exit code={res.returncode})！")
                return 1
        else:
            node.publish_flag(node.pause_pub, "/pause_policy", False)
            active_act_proc = start_act_process(
                CONFIG["STAGE2_ACT"], CONFIG["STAGE2_ACT"]["default_task"]
            )
            ok = node.wait_for_act_completion(
                "階段二 ACT (回正放杯)",
                active_act_proc,
                mode="place",
                min_sec=4.0,
                still_hold_sec=0.8,
                timeout_sec=25.0,
            )
            node.publish_flag(node.pause_pub, "/pause_policy", True)
            stop_process_group(active_act_proc, "階段二 ACT (回正放杯)")
            active_act_proc = None
            node.wait_until_arm_released()
            if not ok:
                return 1

        print("[階段 4 完成] 容器已安全放回桌面並退回安全起始姿勢！")

        # ======================================================================
        # 階段 5：執行階段三 ACT (拿起倒好的杯子並擺好遞送姿勢)
        # ======================================================================
        pause_if_requested(args.step_by_step, "階段 5：啟動階段三 ACT 拿起倒好的杯子")
        print("\n" + "=" * 65)
        print("[階段 5/7] 啟動階段三 ACT（夾取裝好飲料的杯子）...")
        print("=" * 65)

        node.return_navigation = False
        node.publish_flag(node.pause_pub, "/pause_policy", False)
        active_act_proc = start_act_process(
            CONFIG["STAGE3_ACT"], CONFIG["STAGE3_ACT"]["default_task"]
        )

        # 同時支援「外部節點發布 /return_navigation」或「自動偵測夾穩且靜止」
        ok = node.wait_for_act_completion(
            "階段三 ACT (夾取杯子)",
            active_act_proc,
            mode="grasp",
            min_sec=4.0,
            still_hold_sec=0.8,
            timeout_sec=25.0,
        )
        node.publish_flag(node.pause_pub, "/pause_policy", True)
        stop_process_group(active_act_proc, "階段三 ACT (夾取杯子)")
        active_act_proc = None
        node.wait_until_arm_released()
        if not ok:
            return 1

        node.publish_flag(node.return_nav_pub, "/return_navigation", True)
        print("[階段 5 完成] 已拿穩杯子並發布 /return_navigation = True！")

        # ======================================================================
        # 階段 6：導航返回使用者位置 (Navigation -> handover_zone)
        # ======================================================================
        pause_if_requested(args.step_by_step, f"階段 6：導航返回使用者處 ({CONFIG['HANDOVER_WAYPOINT']})")
        print("\n" + "=" * 65)
        print(f"[階段 6/7] 正在導航返回使用者位置 ({CONFIG['HANDOVER_WAYPOINT']})...")
        print("=" * 65)

        if not navigate_to_waypoint(navigator, CONFIG["HANDOVER_WAYPOINT"]):
            print("[錯誤] 返回使用者位置導航失敗，任務終止！")
            return 1

        if CONFIG["HANDOVER_APPROACH_DIST"] > 0.0:
            navigator.driveOnHeading(
                dist=CONFIG["HANDOVER_APPROACH_DIST"], speed=0.05, time_allowance=10
            )
            while not navigator.isTaskComplete():
                rclpy.spin_once(node, timeout_sec=0.05)

        node.publish_flag(node.handover_start_pub, "/handover_start", True)
        print("[階段 6 完成] 已抵達使用者面前並發布 /handover_start = True！")

        # ======================================================================
        # 階段 7：執行階段四 ACT (遞杯給使用者) + 語音播報完成
        # ======================================================================
        pause_if_requested(args.step_by_step, "階段 7：啟動階段四 ACT 遞杯並播報完成")
        print("\n" + "=" * 65)
        print("[階段 7/7] 啟動階段四 ACT（將杯子遞給使用者）...")
        print("=" * 65)

        node.publish_flag(node.pause_pub, "/pause_policy", False)
        active_act_proc = start_act_process(
            CONFIG["STAGE4_ACT"], CONFIG["STAGE4_ACT"]["default_task"]
        )

        ok = node.wait_for_act_completion(
            "階段四 ACT (遞杯給使用者)",
            active_act_proc,
            mode="handover",
            min_sec=5.0,
            still_hold_sec=1.5,
            timeout_sec=18.0,
        )
        node.publish_flag(node.pause_pub, "/pause_policy", True)
        stop_process_group(active_act_proc, "階段四 ACT (遞杯給使用者)")
        active_act_proc = None
        node.wait_until_arm_released()

        print("\n" + "=" * 65)
        print("[任務完成] 所有階段執行完畢！正在透過喇叭播報完成提示...")
        print("=" * 65)
        speak("任務已完成，請慢用。", lang="zh")
        return 0 if ok else 1

    except KeyboardInterrupt:
        print("\n[中斷] 收到 Ctrl+C，正在安全停止所有子程序與手臂動作...")
        node.publish_flag(node.pause_pub, "/pause_policy", True)
        return 130
    finally:
        stop_process_group(active_act_proc, "殘留 ACT 程序")
        stop_process_group(fill_proc, "殘留視覺液位程序")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
