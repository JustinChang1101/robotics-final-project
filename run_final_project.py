#!/usr/bin/env python3
"""
MIRA 期末專題整合主程式 (~/robotics-final-project/run_final_project.py)
執行環境：MIRA 主機 pixi 環境 (ROS_DOMAIN_ID=1)

系統分工架構：
- MIRA 主機 (本程式)：
  1. 語音互動辨識需求與目標液位 (voice/voice_interaction.py)
  2. 導航前往工作桌 (navigation/nav_to_goal.py -> pickup_station)
  2.5. 確認桌上的 source 是不是使用者要的 (vision/vlm_check.py)
  3. 抵達桌子後：啟動視覺液位估測 (fill_level_estimation/main.py) 並發布 /pause_policy = True
  4. 監控 /pour_done 與 /return_navigation（前三個 ACT 模型由另一台電腦的 deploy_switch.py 自動切換）
  5. 收到 /return_navigation = True 後，導航返回使用者位置 (target_waypoint，預設 bed)
  6. 抵達使用者面前後，發布 /handover_start = True 觸發第四個 ACT 遞杯，完成後語音播報結束
- 另一台電腦 (deploy_switch.py, ROS_DOMAIN_ID=1)：
  - 監聽 /pause_policy、/pour_done、/handover_start，負責切換執行 4 個 ACT 模型並發布 /return_navigation
"""

import argparse
import base64
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

# 確保在 rclpy.init() 之前就設定好 ROS_DOMAIN_ID=1（與另一台電腦的 deploy_switch.py 同步）
if os.environ.get("ROS_DOMAIN_ID") != "1":
    print(f"[環境設定] 偵測到 ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID')!r}，自動設定為 '1' 以對齊另一台電腦。")
    os.environ["ROS_DOMAIN_ID"] = "1"

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image, JointState
from std_msgs.msg import Bool
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult

# 專案路徑設定
ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "voice"))
sys.path.insert(0, str(ROOT_DIR / "navigation"))

from voice_interaction import (  # noqa: E402
    detect_language,
    run_voice_command_loop,
    speak,
    speak_completion,
)
from nav_to_goal import navigate_to_waypoint  # noqa: E402


# ==============================================================================
# 【使用者設定區】導航站點、視覺啟動緩衝與第四階段遞杯結束判定參數
# ==============================================================================
CONFIG = {
    # 導航站點設定 (對應 navigation/waypoints.yaml)
    "PICKUP_WAYPOINT": "pickup_station",
    "PICKUP_APPROACH_DIST": 0.45,   # 到達桌子點後往前直線靠近距離 (公尺)
    "HANDOVER_WAYPOINT": "bed",     # 未辨識或未提供地點時的預設站點 (床邊)
    "HANDOVER_APPROACH_DIST": 0.00,

    # 視覺液位估測設定 (fill_level_estimation/main.py)
    "FILL_WARMUP_SEC": 2.0,         # 啟動 YOLO 視覺後等待幾秒再發 /pause_policy=True，確保相機已開始收圖
    "FILL_STOP_AFTER_POUR": False,   # 收到 /pour_done=True 後是否關閉視覺節點以釋放 Thor GPU 資源

    # 第四階段 (遞杯給使用者) 結束判定參數
    "HANDOVER_MIN_SEC": 5.0,        # 發布 /handover_start 後至少等待幾秒才開始判定完成
    "HANDOVER_STILL_HOLD_SEC": 1.5, # 手臂遞出定點保持靜止幾秒視為遞杯完成
    "HANDOVER_TIMEOUT_SEC": 20.0,   # 遞杯階段最大等待秒數上限
    "ARM_JOINTS": [
        "piper_joint1", "piper_joint2", "piper_joint3",
        "piper_joint4", "piper_joint5", "piper_joint6",
    ],
    "GRIPPER_JOINT": "piper_joint7",
    "GRIPPER_OPEN_THRESH": 0.025,   # 大於此值視為夾爪已張開 (使用者已接走杯子)
    "STILL_DELTA_THRESH": 0.015,    # 連續取樣間最大關節變化量小於此弧度視為靜止
    # 階段 2.5：用 VLM 確認桌上的 source 是不是使用者要的
    "SOURCE_CHECK_ENABLED": True,
    "SOURCE_CHECK_ON_ERROR": "continue",  # 沒抓到畫面或網路錯誤時："continue" 放行，"stop" 視為不通過
    "CHEST_IMAGE_TOPIC": "/camera_chest/color/image_raw/decoded",
    "VLM_MODEL": "gpt-4o-mini",
}
ITEM_HINTS = [
    (("chocolate", "巧克力"),
     "small round chocolate balls (often wrapped in shiny foil, "
     "sometimes with a black-and-white soccer-ball pattern)"),
    (("cashew","nut", "cashew nut","堅果","腰果"),
     "cashew nuts (small pale-yellow curved kidney-shaped nuts)"),
    (("popcorn", "爆米花"),
     "popcorn (irregular puffy white or light-yellow pieces)"),
    (("koala", "bear", "無尾熊", "小熊"),
     "small light-brown koala-face biscuits (bite-sized cookies printed with koala faces)"),
    (("bone", "骨頭", "dog biscuit"),
     "small bone-shaped biscuits (light-brown dog-bone shaped cookies)"),
]


def describe_item(item: str) -> str:
    """Item name from command.json -> a visual description for the VLM prompt."""
    text = item.lower()
    for keys, description in ITEM_HINTS:
        if any(k in text for k in keys):
            return description
    return item
# ==============================================================================


class MiraOrchestratorNode(Node):
    """負責監控與發布所有跨電腦協調 Bool Topic 及手臂關節狀態的 ROS 2 節點"""

    def __init__(self):
        super().__init__("mira_final_project_orchestrator")

        # 自訂狀態旗標
        self.pour_done = False
        self.return_navigation = False
        self.handover_start = False
        self.pause_policy = False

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
            self.get_logger().info("[Topic 收到] /pour_done = True（倒料液位已達標）")
        self.pour_done = msg.data

    def _return_nav_cb(self, msg: Bool):
        if msg.data and not self.return_navigation:
            self.get_logger().info("[Topic 收到] /return_navigation = True（手臂已夾取杯子，準備返回）")
        self.return_navigation = msg.data

    def _handover_start_cb(self, msg: Bool):
        if msg.data and not self.handover_start:
            self.get_logger().info("[Topic 收到] /handover_start = True（開始執行第四階段遞杯）")
        self.handover_start = msg.data

    def _pause_policy_cb(self, msg: Bool):
        self.pause_policy = msg.data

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
        """啟動前檢查底層硬體、ROS_DOMAIN_ID 與另一台電腦的 deploy_switch.py 連線狀態"""
        print("\n" + "=" * 68)
        print("[檢查 0/5] 正在進行跨機器連線與硬體就緒檢查 (Preflight Check)...")
        print("=" * 68)

        domain_id = os.environ.get("ROS_DOMAIN_ID", "未設定")
        print(f"  • 目前 ROS_DOMAIN_ID = {domain_id} (預期為 1)")

        for _ in range(10):  # 最多等 5 秒
            self.spin_sleep(0.5)
            if (
                self.count_subscribers("/piper_joint_cmd") > 0
                and self.count_publishers("/piper_joint_states") > 0
            ):
                break

        arm_subs = self.count_subscribers("/piper_joint_cmd")
        state_pubs = self.count_publishers("/piper_joint_states")
        pause_subs = self.count_subscribers("/pause_policy")
        handover_subs = self.count_subscribers("/handover_start")
        return_pubs = self.count_publishers("/return_navigation")

        print(f"  • /piper_joint_cmd     -> 訂閱者(/arm驅動): {arm_subs}")
        print(f"  • /piper_joint_states  -> 發布者(/arm驅動): {state_pubs}")
        print(f"  • /pause_policy        -> 訂閱者(deploy_switch): {pause_subs}")
        print(f"  • /handover_start      -> 訂閱者(deploy_switch): {handover_subs}")
        print(f"  • /return_navigation   -> 發布者(deploy_switch): {return_pubs}")

        if arm_subs == 0 or state_pubs == 0:
            print("\n[錯誤] 偵測不到機械手臂底層驅動 (/arm)！")
            print("  請確認 isaac-ros 容器內已執行 final_project.launch.py 且 CAN 介面正常。")
            return False

        if pause_subs == 0 or handover_subs == 0:
            print("\n[警告] 尚未偵測到另一台電腦上的 deploy_switch.py 訂閱 /pause_policy 或 /handover_start！")
            print("  請確認：")
            print("  1. 另一台電腦已啟動 deploy_switch.py。")
            print("  2. 兩台電腦皆設定 export ROS_DOMAIN_ID=1 且處於同一區域網路。")
            ans = input("  是否仍要繼續執行主程式？(y/N): ").strip().lower()
            if ans != "y":
                return False

        print("[檢查通過] 系統與網路節點檢查完成！\n")
        return True

    def get_current_arm_and_gripper(self):
        required = CONFIG["ARM_JOINTS"] + [CONFIG["GRIPPER_JOINT"]]
        if not all(j in self.latest_joints for j in required):
            return None, None
        arm = [self.latest_joints[j] for j in CONFIG["ARM_JOINTS"]]
        gripper = self.latest_joints[CONFIG["GRIPPER_JOINT"]]
        return arm, gripper

    def grab_chest_jpeg(self, timeout: float = 5.0) -> bytes | None:
        """抓一張胸前相機影像並轉成 JPEG bytes；找不到 topic 或逾時回傳 None"""
        topic, msg_type = CONFIG["CHEST_IMAGE_TOPIC"], None
        for name, types in self.get_topic_names_and_types():
            if (topic and name == topic) or (topic is None and "chest" in name):
                if "sensor_msgs/msg/CompressedImage" in types:
                    topic, msg_type = name, CompressedImage
                    break
                if "sensor_msgs/msg/Image" in types:
                    topic, msg_type = name, Image
                    break
        if msg_type is None:
            print("[階段 2.5] 找不到胸前相機的影像 topic")
            return None
        print(f"[階段 2.5] 使用相機 topic: {topic} ({msg_type.__name__})")

        frames: list = []
        sub = self.create_subscription(msg_type, topic, frames.append, qos_profile_sensor_data)
        end_t = time.time() + timeout
        while rclpy.ok() and not frames and time.time() < end_t:
            rclpy.spin_once(self, timeout_sec=0.05)
        self.destroy_subscription(sub)
        if not frames:
            print("[階段 2.5] 逾時，沒有收到影像")
            return None

        msg = frames[0]
        if msg_type is CompressedImage:
            img = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
        else:
            ch = {"rgb8": 3, "bgr8": 3, "mono8": 1}.get(msg.encoding)
            if ch is None:
                print(f"[階段 2.5] 不支援的影像編碼: {msg.encoding}")
                return None
            img = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)
            img = img[:, : msg.width * ch]
            if ch == 3:
                img = img.reshape(msg.height, msg.width, 3)
                if msg.encoding == "rgb8":
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if img is None:
            return None
        ok, buf = cv2.imencode(".jpg", img)
        return buf.tobytes() if ok else None

    def wait_for_handover_completion(self) -> bool:
        """
        監控第四個 ACT（遞杯給使用者）是否完成：
        - 經過 HANDOVER_MIN_SEC 後，若夾爪已張開 (使用者接走杯子) 或手臂遞出定點保持靜止超過 HANDOVER_STILL_HOLD_SEC，即判定完成。
        """
        start_t = time.time()
        still_since = None
        prev_arm = None
        last_print_t = 0.0

        min_sec = CONFIG["HANDOVER_MIN_SEC"]
        still_hold_sec = CONFIG["HANDOVER_STILL_HOLD_SEC"]
        timeout_sec = CONFIG["HANDOVER_TIMEOUT_SEC"]

        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            elapsed = time.time() - start_t

            if elapsed > timeout_sec:
                print(f"[提示] 遞杯階段達到最大等待時間 ({timeout_sec}s)，自動判定遞杯完成。")
                return True

            arm, gripper = self.get_current_arm_and_gripper()
            if arm is None:
                continue

            max_delta = 999.0
            if prev_arm is not None:
                max_delta = max(abs(a - b) for a, b in zip(arm, prev_arm))
            prev_arm = arm

            is_still = max_delta < CONFIG["STILL_DELTA_THRESH"]
            gripper_opened = gripper > CONFIG["GRIPPER_OPEN_THRESH"]
            condition_ok = gripper_opened or is_still

            if elapsed >= min_sec and condition_ok:
                if still_since is None:
                    still_since = time.time()
                elif time.time() - still_since >= still_hold_sec:
                    reason = "使用者已接走杯子 (夾爪張開)" if gripper_opened else "手臂已穩定遞出至定點"
                    print(
                        f"[完成] 第四階段遞杯完成：{reason} "
                        f"(運行 {elapsed:.1f}s | 夾爪={gripper:.4f} | 最大關節變化={max_delta:.4f} rad)"
                    )
                    return True
            else:
                still_since = None

            if time.time() - last_print_t >= 1.5:
                print(
                    f"  [階段 5 監控中] 遞杯進行中 {elapsed:.1f}s | "
                    f"夾爪={gripper:.4f} | 關節變化={max_delta:.4f} rad"
                )
                last_print_t = time.time()

        return False


def stop_process_group(proc: subprocess.Popen | None, name: str):
    """發送 SIGINT 安全關閉子程序群組"""
    if proc is None or proc.poll() is not None:
        return
    print(f"[停止程序] 正在安全關閉 {name} (PGID={proc.pid})...")
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        proc.wait(timeout=5.0)
        print(f"[停止完成] {name} 已正常退出。")
    except subprocess.TimeoutExpired:
        print(f"[警告] {name} 未在 5 秒內退出，改送 SIGTERM 強制結束...")
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=3.0)
    except ProcessLookupError:
        pass


def pause_if_requested(step_mode: bool, next_step_desc: str):
    """若開啟 --step-by-step 模式，每階段前暫停等待使用者按 Enter 確認"""
    if step_mode:
        input(f"\n>>> [單步確認模式] 按下 Enter 鍵開始執行：{next_step_desc} ...")


def check_source_matches(node, item: str) -> bool:
    """用 VLM 判斷桌上的 source 容器是否為使用者要的 item。True = 通過"""
    on_error = CONFIG["SOURCE_CHECK_ON_ERROR"] == "continue" # continue : 錯誤不會有其他動作繼續執行 或 stop : 錯誤就停止任務
    try:
        jpeg = node.grab_chest_jpeg()
        if jpeg is None:
            print(f"[階段 2.5] 沒有取得影像，依設定處理 (通過={on_error})")
            return on_error
        (ROOT_DIR / "last_source_check.jpg").write_bytes(jpeg)  # 留檔，看 VLM 看到什麼

        from openai import OpenAI

        what = describe_item(item)

        prompt = (
            f'The user asked for {what}. The image is from a robot standing at a table. '
            "There are two similar transparent measuring cups with black handles. "
            "The SOURCE cup is the larger one, and its black handle points to the right. "
            "The other cup is smaller, its black handle points to the left, and it is only "
            "the receiving cup: ignore it completely. "
            f"Look only at the SOURCE cup. Does it contain {what}? "
            "Ignore how much is inside and whether the items are wrapped. "
            "Answer with exactly one word: yes or no."
        )
        b64 = base64.b64encode(jpeg).decode()
        resp = OpenAI(timeout=15.0, max_retries=1).chat.completions.create(
            model=CONFIG["VLM_MODEL"],
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"}},
                    ],
                }
            ],
        )
        answer = (resp.choices[0].message.content or "").strip().lower()
        print(f"[階段 2.5] VLM 回答: {answer!r} (item={item!r}, what={what!r})")
        return answer.startswith("yes")
    except Exception as exc:
        print(f"[階段 2.5] 檢查發生錯誤：{exc} (依設定處理，通過={on_error})")
        return on_error


def main() -> int:
    parser = argparse.ArgumentParser(description="MIRA 期末專題整合控制主程式 (搭配 deploy_switch.py)")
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

    fill_proc: subprocess.Popen | None = None

    try:
        # ======================================================================
        # 階段 0：跨電腦連線與硬體檢查 + 重置初始旗標
        # ======================================================================
        if not node.preflight_check():
            return 1

        node.publish_flag(node.pause_pub, "/pause_policy", True)
        node.publish_flag(node.pour_done_pub, "/pour_done", False)
        node.publish_flag(node.return_nav_pub, "/return_navigation", False)
        node.publish_flag(node.handover_start_pub, "/handover_start", False)

        # ======================================================================
        # 階段 1：語音辨識 (Voice Interaction)
        # ======================================================================
        pause_if_requested(args.step_by_step, "階段 1：語音辨識使用者需求")
        print("\n" + "=" * 68)
        print("[階段 1/5] 啟動語音互動模組，聆聽使用者指令...")
        print("=" * 68)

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
        user_lang = voice_data.get("language") or detect_language(
            voice_data.get("transcript", "")
        )
        target_ratio = float(voice_data.get("amount_ratio", 0.5))
        target_ratio = min(max(target_ratio, 0.1), 0.8)

        LOCATION_TO_WAYPOINT = {
            "bed": "bed", "room": "bed", "bedroom": "bed",
            "床": "bed", "床邊": "bed", "房間": "bed",
            "sofa": "sofa", "couch": "sofa", "living_room": "sofa", "living room": "sofa",
            "沙發": "sofa", "客廳": "sofa",
            "desk": "desk", "workspace": "desk", "work space": "desk",
            "書桌": "desk", "工作空間": "desk",
        }

        raw_loc = str(voice_data.get("location") or "").strip().lower()
        target_waypoint = LOCATION_TO_WAYPOINT.get(raw_loc)
        if target_waypoint:
            print(f"[地點] 導航目標站點='{target_waypoint}' (來源欄位='{raw_loc}')")
        else:
            target_waypoint = CONFIG["HANDOVER_WAYPOINT"]
            print(f"[地點] 未辨識或未提供地點 ('{raw_loc}')，預設導航至 '{target_waypoint}'")

        print(
            f"[階段 1 完成] 目標物品='{item}', 份量='{amount}' "
            f"(目標液位比例={target_ratio:.2f}, 語言='{user_lang}', 目標地點='{target_waypoint}')"
        )

        # ======================================================================
        # 階段 2：導航前往工作桌 (Navigation -> pickup_station)
        # ======================================================================
        pause_if_requested(args.step_by_step, f"階段 2：導航至桌子 ({CONFIG['PICKUP_WAYPOINT']})")
        print("\n" + "=" * 68)
        print(f"[階段 2/5] 正在導航前往工作桌 ({CONFIG['PICKUP_WAYPOINT']})...")
        print("=" * 68)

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
        # 階段 2.5：確認桌上的 source 是使用者要的，不是就回去告知使用者
        # ======================================================================
        if CONFIG["SOURCE_CHECK_ENABLED"]:
            print("\n[階段 2.5] 用 VLM 確認桌上的材料是否為使用者要的...")
            if not check_source_matches(node, item):
                print("[階段 2.5] 桌上的不是使用者要的，前往告知使用者，任務終止。")
                navigate_to_waypoint(navigator, target_waypoint)
                if user_lang == "zh":
                    speak(f"抱歉，桌上的不是您要的{item}，請確認後再試一次。", lang="zh")
                else:
                    speak(
                        f"Sorry, the container on the table is not the {item} you asked for. "
                        "Please check and try again.",
                        lang="en",
                    )
                return 1
            print("[階段 2.5 完成] 桌上的材料正確，繼續執行。")

        # ======================================================================
        # 階段 3：啟動視覺液位監控 & 發布 /pause_policy=False 觸發前三階段 ACT
        #         並等待 /return_navigation = True
        # ======================================================================
        pause_if_requested(
            args.step_by_step,
            "階段 3：啟動視覺液位估測，並發布 /pause_policy = False 啟動前三個 ACT 模型",
        )
        print("\n" + "=" * 68)
        print(f"[階段 3/5] 啟動視覺液位監控 (目標 {target_ratio*100:.0f}%) 並觸發 deploy_switch.py...")
        print("=" * 68)

        node.pour_done = False
        node.return_navigation = False

        # 3A. 啟動 fill_level_estimation/main.py（達標時會自動發布 /pour_done = True）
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

        def _watch_fill_stdout():
            assert fill_proc.stdout is not None
            for line in fill_proc.stdout:
                line_clean = line.strip()
                if line_clean:
                    print(f"  [視覺液位] {line_clean}")

        threading.Thread(target=_watch_fill_stdout, daemon=True).start()

        # 等待 YOLO 載入與相機訂閱就緒，再觸發開始倒料
        print(f"[階段 3] 等待 {CONFIG['FILL_WARMUP_SEC']} 秒讓視覺液位模組就緒...")
        node.spin_sleep(CONFIG["FILL_WARMUP_SEC"])

        # 3B. 發布 /pause_policy = False -> 通知另一台電腦的 deploy_switch.py 開始執行前三個模型
        node.publish_flag(node.pause_pub, "/pause_policy", False)
        print("[階段 3 進行中] 已發送 /pause_policy = False！前三個 ACT 模型開始自動切換運作...")
        print("  • 流程進度：(1) 抓瓶倒料 -> 等待 /pour_done=True -> (2) 放回瓶子 -> (3) 夾取倒好的杯子")

        # 3C. 持續等待 /return_navigation == True
        pour_handled = False
        last_status_t = time.time()

        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)

            # 監控 /pour_done 狀態（由 fill_level_estimation/main.py 發布）
            if node.pour_done and not pour_handled:
                pour_handled = True
                print("[階段 3 進度] 已收到 /pour_done = True！倒料完成，等待放瓶與拿取杯子...")
                if CONFIG["FILL_STOP_AFTER_POUR"] and fill_proc is not None:
                    # 稍等 1.5 秒確保 DDS 可靠傳輸完成後關閉視覺程式，釋放 Thor GPU
                    node.spin_sleep(1.5)
                    stop_process_group(fill_proc, "視覺液位估測 (fill_level_estimation)")
                    fill_proc = None

            # 監控 /return_navigation 狀態（由 deploy_switch.py 在第三個模型夾好杯子後發布）
            if node.return_navigation:
                print("[階段 3 完成] 收到 /return_navigation = True！手臂已拿好杯子，準備返回使用者處！")
                break

            if time.time() - last_status_t >= 3.0:
                stage_hint = "等待模型 2/3 完成放瓶與夾杯" if pour_handled else "等待模型 1 倒料達標 (/pour_done)"
                print(
                    f"  [階段 3 監控中] /pour_done={node.pour_done} | "
                    f"/return_navigation={node.return_navigation} ({stage_hint})"
                )
                last_status_t = time.time()

        # 確保視覺程序已關閉
        if fill_proc is not None:
            stop_process_group(fill_proc, "視覺液位估測 (fill_level_estimation)")
            fill_proc = None

        # ======================================================================
        # 階段 4：導航返回使用者位置 (Navigation -> target_waypoint)
        # ======================================================================
        pause_if_requested(args.step_by_step, f"階段 4：導航返回使用者處 ({target_waypoint})")
        print("\n" + "=" * 68)
        print(f"[階段 4/5] 正在導航返回使用者位置 ({target_waypoint})...")
        print("=" * 68)

        if not navigate_to_waypoint(navigator, target_waypoint):
            print("[錯誤] 返回使用者位置導航失敗，任務終止！")
            return 1

        if CONFIG["HANDOVER_APPROACH_DIST"] > 0.0:
            navigator.driveOnHeading(
                dist=CONFIG["HANDOVER_APPROACH_DIST"], speed=0.05, time_allowance=10
            )
            while not navigator.isTaskComplete():
                rclpy.spin_once(node, timeout_sec=0.05)

        print("[階段 4 完成] 已抵達使用者面前！")

        # ======================================================================
        # 階段 5：發布 /handover_start = True 觸發第四個 ACT 遞杯 + 語音播報完成
        # ======================================================================
        pause_if_requested(args.step_by_step, "階段 5：發布 /handover_start = True 觸發遞杯並播報完成")
        print("\n" + "=" * 68)
        print("[階段 5/5] 發布 /handover_start = True，通知最後一個 ACT 開始遞杯...")
        print("=" * 68)

        node.publish_flag(node.handover_start_pub, "/handover_start", True)

        ok = node.wait_for_handover_completion()

        print("\n" + "=" * 68)
        print("[任務完成] 所有階段執行完畢！正在透過喇叭播報完成提示...")
        print("=" * 68)
        speak_completion(user_lang)
        return 0 if ok else 1

    except KeyboardInterrupt:
        print("\n[中斷] 收到 Ctrl+C，正在安全停止子程序...")
        return 130
    finally:
        stop_process_group(fill_proc, "殘留視覺液位程序")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())