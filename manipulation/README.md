# Manipulation & Post-Pouring Recovery Module

本資料夾包含 MIRA 平台上的 Piper 機械手臂控制腳本（`recover_and_place.py`），用於在視覺系統偵測到目標滿度並停止 VLA（`deployed_policy`）後，透過 **MoveIt** 規劃無碰撞且平穩的軌跡，完成「**原地將第六軸轉正 $\rightarrow$ 移動至桌上固定放置點 $\rightarrow$ 鬆開夾爪 $\rightarrow$ 退回初始安全位置**」的自動化收尾流程。

---

## 1. 系統架構與控制邏輯

* **核心規劃器**：Docker 容器 (`isaac-ros`) 內的 MoveIt (`move_group` 節點，透過 `/move_action` 通訊)。
* **底層執行介面**：MIRA 主機上的 Python 腳本設定 `plan_only = True` 取得平滑軌跡後，依時間戳記逐點發布 `sensor_msgs/msg/JointState` 至 **`/piper_joint_cmd`**，直接驅動底層 `/arm` (`piper_single_ctrl`) 節點。
* **關鍵參數設定**（依據 `mobile_manipulator.srdf`）：
  * **手臂規劃群組 (`ARM_GROUP`)**：`arm`（關節 `piper_joint1` ～ `piper_joint6`）
  * **夾爪關節 (`GRIPPER_JOINT`)**：`piper_joint7`（閉合為 `0.0`、張開為 `0.035`）
  * **回正目標**：保留前五軸當前角度不動，僅將 `piper_joint6` 轉回 `0.0` rad。

---

## 2. 執行前準備（必做安全檢查）

在執行任何手臂控制程式前，**必須先關閉所有會發布 `/piper_joint_cmd` 的節點**（包含 VLA `deployed_policy`、Quest 3S `/teleop_control` 與 `/ik`），避免多個節點同時搶奪控制權導致手臂劇烈抖動。

### 2.1 檢查並關閉殘留控制節點

1. **在 MIRA 主機終端機檢查是否還有殘留程序**：
   ```bash
   ps aux | grep -E "teleop|ik|deployed_policy" | grep -v grep
   ```
   * 若左側使用者名稱顯示 **`robot`**（跑在主機端，例如 `deployed_policy`），在主機終端機執行：
     ```bash
     pkill -INT -f "deployed_policy"
     ```
   * 若左側使用者名稱顯示 **`admin`**（跑在 Docker 容器內，例如 `teleop` 與 `ik`），進入 `isaac-ros` 容器終端機執行：
     ```bash
     pkill -INT -f "teleop"
     pkill -INT -f "ik"
     ```

2. **驗證控制權已完全釋放**：
   ```bash
   export ROS_DOMAIN_ID=1
   ros2 topic info /piper_joint_cmd
   ```
   * **確認標準**：輸出必須顯示 **`Publisher count: 0`** 且 **`Subscription count: 1`**（僅底層 `/arm` 驅動在待機）。

---

## 3. 啟動 MoveIt 規劃服務（Docker 容器內）

MoveIt 核心節點 (`move_group`) 必須在線上才能提供軌跡規劃服務。

1. **開啟終端機並進入 `isaac-ros` Docker 容器**：
   ```bash
   cd ~/Documents/docker
   docker compose up -d
   docker exec -it isaac-ros bash
   ```

2. **載入 ROS 2 環境並啟動 MoveIt**（執行路徑：`/home/admin/ws`）：
   ```bash
   source /home/admin/ws/install/setup.bash
   export ROS_DOMAIN_ID=1

   # 啟動 MoveIt（若需開啟 RViz 視覺化介面，請加上 visualize:=true）
   ros2 launch mobile_manipulator_moveit_config moveit.launch.py visualize:=true
   ```
   *(註：剛啟動 MoveIt 時機械手臂不會移動，它只會被動等待 `/move_action` 的規劃請求。)*

---

## 4. 執行回正與放置自動化腳本（MIRA 主機端）

確認 MoveIt 已啟動且 `/piper_joint_cmd` 無其他發布者後，開啟新的 MIRA 主機終端機執行腳本。

1. **進入專案目錄與 `pixi` 環境**（執行路徑：`~/robotics-final-project`）：
   ```bash
   cd ~/robotics-final-project
   pixi shell
   export ROS_DOMAIN_ID=1
   ```

2. **執行 `recover_and_place.py`**：
   ```bash
   python manipulation/recover_and_place.py
   ```

### 程式執行順序說明
1. **停止 VLA**：自動發送 `SIGINT` 停止 `deployed_policy`，讓手臂凍結在當前傾斜位置。
2. **讀取當下姿態**：訂閱 `/piper_joint_states` 取得目前 6 軸角度與實際夾爪握持寬度 (`hold_gripper`)。
3. **第六軸原地回正**：前五軸保持原地不動，僅將 `piper_joint6` 轉回 `0.0`，避免水平移動時灑出內容物。
4. **移動至放置點 (`PLACE_JOINTS`)**：維持夾爪握持寬度，以 `20%` 速度平滑移動至桌上固定位置。
5. **鬆開杯子並復位**：平滑張開夾爪至 `0.035`，隨後退回初始安全位置 (`INITIAL_JOINTS`)。

---

## 5. 常用終端機手動操作與除錯指令

### 5.1 讀取目前機械手臂 7 軸即時關節角度（量測新點位用）
```bash
export ROS_DOMAIN_ID=1
ros2 topic echo /piper_joint_states --once
```
* 輸出的 `position` 前 6 項對應 `piper_joint1` ～ `piper_joint6`（單位：弧度），第 7 項對應夾爪 `piper_joint7`。

### 5.2 透過 Terminal 直接發送關節指令（不經過 MoveIt）
> **警告**：此指令會讓馬達以預設速度直接移動至目標角度，**不具備避障與降速功能**，測試時請務必將手放在 MIRA 紅色急停按鈕旁。

* **回到初始零點並張開夾爪**：
  ```bash
  ros2 topic pub --once /piper_joint_cmd sensor_msgs/msg/JointState "{name: ['piper_joint1', 'piper_joint2', 'piper_joint3', 'piper_joint4', 'piper_joint5', 'piper_joint6', 'piper_joint7'], position: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.035]}"
  ```

* **保持原點姿勢並閉合夾爪**：
  ```bash
  ros2 topic pub --once /piper_joint_cmd sensor_msgs/msg/JointState "{name: ['piper_joint1', 'piper_joint2', 'piper_joint3', 'piper_joint4', 'piper_joint5', 'piper_joint6', 'piper_joint7'], position: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}"
  ```

### 5.3 空杯模擬測試 SOP（不啟動 VLA）
1. 啟動 Quest 3S 遙操作 (`/teleop_control` 與 `/ik`)，操控手臂夾住空杯子並傾斜模擬倒料姿勢。
2. 在 `isaac-ros` 容器內執行 `pkill -INT -f "teleop"` 與 `pkill -INT -f "ik"`，確認手臂停在原位且 `ros2 topic info /piper_joint_cmd` 的 `Publisher count` 為 `0`。
3. 確認 MoveIt 正在容器內運行後，於主機端執行 `python manipulation/recover_and_place.py` 驗證軌跡與放置高度。