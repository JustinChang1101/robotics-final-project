# Navigation 自主導航模組

本模組透過 ROS 2 `nav2_simple_commander`（`BasicNavigator` API）控制 MIRA 移動至 `waypoints.yaml` 定義的目標站點，供後續骨架偵測與機械手臂遞交任務串接使用。

## 目錄結構

- `nav_to_goal.py`：讀取指定站點名稱並發送 `PoseStamped` 目標至 Nav2 `/navigate_to_pose` Action Server；抵達後再低速直線靠近。
- `waypoints.yaml`：存放地圖座標系（`map`）下的各站點平面位置 `(x, y)` 與四元數朝向 `(z, w)`。
- `README.md`：本模組完整操作手冊與常見問題排除指南。

---

## 系統架構與座標說明

### 1. 軟硬體分工架構
- **底盤與感測器驅動（MIRA 主機背景常駐）**：包含 `tracer_base`（底盤）、`sllidar_node`（光達）、`piper_single`（手臂）與深度相機，通訊頻道統一為 `ROS_DOMAIN_ID=1`。
- **地圖、定位與 Nav2 核心（`isaac-ros` Docker 容器內）**：
  - `mobile_manipulator_perception`：透過 `nav2_map_server` 載入 412 實驗室地圖（`occupancy_map.yaml`），使用 `slam_toolbox`（純定位模式，讀取 `slam_toolbox.posegraph`）進行定位，並以 **NVBLOX** 整合深度相機建立即時 3D 障礙物地圖（ESDF/TSDF）。
  - `mobile_manipulator_navigation`：啟動 Nav2 路徑規劃（`planner_server`）與區域控制（`controller_server`，採用 **Graceful Controller**，實機最高線速度 `0.5 m/s`、最高角速度 `3.0 rad/s`），不會盲目走直線，而是會依據地圖繞牆並即時閃避動態障礙物。
- **任務控制腳本（MIRA 主機 `pixi` 環境內）**：透過 `ROS_DOMAIN_ID=1` 與容器內的 Nav2 Action Server 跨環境通訊。

### 2. 兩段式移動流程
1. **Nav2 導航**至 `waypoints.yaml` 的站點（含路徑規劃與避障）。
2. 第一段成功後，以 `driveOnHeading` **直線前進** `0.05 m`（速度 `0.03 m/s`，時限 `10 s`）。

- 目前**所有站點**抵達後都會執行第二段，因此站點座標應設為目標物前方、車頭朝向目標物的**準備點**。
- 調整距離與速度請改 `nav_to_goal.py` 的 `main()`；`time_allowance` 必須大於 `dist / speed`。
- 第二段不繞路，只做直線前進與碰撞檢查。光達不一定掃得到桌面高度的障礙物，操作時須在旁監看。

### 3. `waypoints.yaml` 參數定義
機器人在 2D 平面移動，姿態由 4 個變動參數決定（其餘 `position.z`、`orientation.x`、`orientation.y` 皆固定為 `0.0`）：
- **`x`, `y`**：機器人在 `map` 地圖座標系上的平面座標（單位：公尺）。
- **`z`, `w`**：車頭平面旋轉角 $\theta$（Yaw）的四元數表示法，公式為 $z = \sin(\theta/2)$、$w = \cos(\theta/2)$（因三維四元數旋轉需經雙邊共軛乘法 $q v q^*$，角度會套用兩次，故定義時需取 $\theta/2$）。

以下數值為**格式範例**，實際座標請依步驟 4 量測。

```yaml
waypoints:
  pickup_station:
    x: 1.45
    y: -0.82
    z: 0.0
    w: 1.0
  handover_zone:
    x: 3.10
    y: 0.55
    z: 0.707
    w: 0.707
```

---

## 環境設定（首次設定或新機部署）

1. **安裝 Nav2 Python API（僅限機器人端 `robot` feature）**：
   ```bash
   cd ~/robotics-final-project
   pixi add --feature robot ros-jazzy-nav2-simple-commander
   ```
2. **設定 Pixi 專屬 `ROS_DOMAIN_ID=1`**（避免修改全域 `~/.bashrc` 影響學長程式）：
   確認專案根目錄 `pixi.toml` 底部包含以下設定，進入 `pixi shell` 時會自動套用：
   ```toml
   [feature.robot.activation.env]
   ROS_DOMAIN_ID = "1"
   ```

---

## 完整操作流程（SOP）

> **操作環境建議**：請直接透過**遠端桌面**登入 MIRA 開啟 Terminal 操作，以確保 X11 圖形介面（RViz）能正常顯示。

### 步驟 1：啟動 `isaac-ros` Docker 容器

在 MIRA 桌面開啟第一個系統終端機（**不要**進入 `pixi shell`），放行螢幕權限並啟動背景容器：

```bash
xhost +local:docker
cd ~/Documents/docker
docker compose up -d
docker exec -it isaac-ros bash
```
成功進入後，提示字元會變為 `admin@thor:/home/admin/ws$`。

### 步驟 2：啟動 412 地圖定位與 Nav2（需開兩個容器終端機）

**【容器終端機 A】啟動地圖伺服器、定位與 NVBLOX：**
```bash
source /home/admin/ws/install/setup.bash
export ROS_DOMAIN_ID=1
ros2 launch mobile_manipulator_perception perception.launch.py map:=/home/admin/data/maps/412
```
*(註：主機的 `~/Documents/docker/data` 掛載於容器內的 `/home/admin/data`，且 `map` 參數必須傳入**資料夾路徑**而非 `.yaml` 檔。)*

**【容器終端機 B】另開一個 MIRA 桌面 Terminal，進入同一個容器啟動 Nav2 與 RViz：**
```bash
docker exec -it isaac-ros bash
source /home/admin/ws/install/setup.bash
export ROS_DOMAIN_ID=1
ros2 launch mobile_manipulator_navigation navigation.launch.py visualize:=true
```
*(註：`visualize` 預設為 `false`，必須加上 `visualize:=true` 才會彈出 RViz 視窗。)*

### 步驟 3：在 RViz 完成初始定位（必要步驟）

1. 等待 RViz 視窗開啟並顯示 412 實驗室平面地圖。
2. 點擊上方工具列的 **2D Pose Estimate**，在地圖上 MIRA 目前實際停放的位置按下滑鼠左鍵，並往車頭朝向拖曳拉出箭頭。
3. 確認畫面上的光達掃描線（LaserScan）與地圖黑色牆壁輪廓重合。**完成此步驟後，終端機 A 的 NVBLOX 才會正式啟動。**

### 步驟 4：抓取新目標點座標（選用）

若需新增或調整 `waypoints.yaml` 中的站點座標：

> ⚠️ RViz 的 **2D Goal Pose** 會把目標送給 Nav2，**車子可能直接開過去**。取點前請先按下急停按鈕；取完點後在 RViz 點 `Cancel`，確認 `/cmd_vel` 沒有非零指令再放開急停。

1. 在 MIRA 上另開終端機進入專案環境並監聽 `/goal_pose`：
   ```bash
   cd ~/robotics-final-project
   pixi shell
   ros2 topic echo /goal_pose --once
   ```
2. 切換到 RViz 視窗，點擊上方工具列 **2D Goal Pose**，在目標位置按下左鍵並拉出期望的車頭方向。
3. 終端機將印出該點的 `position (x, y)` 與 `orientation (z, w)`，將數值填入 `navigation/waypoints.yaml` 即可。

### 步驟 5：執行導航程式與不移動車體的安全測試

**一般實機執行：**
```bash
cd ~/robotics-final-project
pixi shell
python navigation/nav_to_goal.py pickup_station
```

**不讓輪子轉動的安全驗證流程（推薦首次測試使用）：**
1. 確認 MIRA 電源與光達開啟、RViz 已完成初始定位後，**按下車身上的紅色急停按鈕（E-Stop）**切斷輪子動力。
2. 執行 `python navigation/nav_to_goal.py pickup_station`。
3. 觀察終端機是否開始回報 `距離目標剩餘: X.XX 公尺`，並確認 RViz 畫面上畫出通往目標點的規劃路徑線（亦可另開終端機執行 `ros2 topic echo /cmd_vel` 確認有非零速度指令輸出）。
4. **安全收尾**：測試完畢後，務必先在終端機按 `Ctrl + C` 停止程式（並在 RViz 點擊 `Cancel` 取消導航），**確認 Nav2 停止輸出指令後再放開急停按鈕**。

### 步驟 6：關閉導航與退出 Docker

測試結束後，依序執行以下動作釋放 NVIDIA Thor 的記憶體與 GPU 資源（此為共用主機，關閉容器前先確認沒有其他人正在使用）：

1. 在容器終端機 A 與 B 各按一次 **`Ctrl + C`**，等待所有 ROS 2 節點與 RViz 關閉。
2. 在兩個容器終端機輸入 **`exit`**（或按 `Ctrl + D`），回到 `robot@thor` 提示字元。
3. 關閉背景運作的 Docker 容器（掛載的主機程式碼與地圖資料不會被刪除）：
   ```bash
   cd ~/Documents/docker
   docker compose down
   ```

---

## 常見問題與排除指南（Troubleshooting）

### 1. `ros2 topic list` 只看得到 `/parameter_events` 與 `/rosout`
- **原因**：終端機的 `ROS_DOMAIN_ID` 未設為 `1`，導致與 MIRA 底盤及容器頻道隔離。
- **解法**：確認已在 `pixi shell` 內（`pixi.toml` 會自動設為 `1`），或在原生／容器終端機手動執行：
  ```bash
  export ROS_DOMAIN_ID=1
  ```
  *(注意：設定變數時變數名稱前面**不可**加 `$`，否則會報錯 `not a valid identifier`。)*

### 2. 在 `pixi shell` 內使用 `nano` 出現 `Segmentation fault (core dumped)`
- **原因**：Pixi 內建的終端機函式庫（`libncursesw` / `libtinfo`）與 Ubuntu 系統 `/usr/bin/nano` 在 ARM64 架構上發生 ABI 版本衝突。
- **解法**：改用 `vim` 編輯檔案，或執行時暫時清除函式庫路徑變數：
  ```bash
  env -u LD_LIBRARY_PATH nano navigation/waypoints.yaml
  ```

### 3. 執行 `xhost +local:docker` 出現 `unable to open display ""`
- **原因**：透過純 SSH 連線操作時，終端機未綁定桌面螢幕編號（`$DISPLAY` 為空）。
- **解法**：改用遠端桌面連進 MIRA 開啟 Terminal，或在 SSH 中手動指定桌面編號後再執行：
  ```bash
  export DISPLAY=:0
  xhost +local:docker
  ```

### 4. 執行 `docker compose exec -it isaac-ros bash` 顯示 `service "isaac-ros" is not running`
- **原因**：`isaac-ros` 是 `docker-compose.yaml` 設定的**容器名稱（`container_name`）**，而非 Compose 服務名稱。
- **解法**：改用原生的 `docker exec` 指令進入已啟動的容器：
  ```bash
  docker exec -it isaac-ros bash
  ```

### 5. 容器內執行 `ros2 launch` 顯示 `Package 'mobile_manipulator_navigation' not found`
- **原因**：容器內的工作區尚未編譯或尚未載入環境變數。
- **解法**：在容器內 `/home/admin/ws` 執行編譯並重新 `source`：
  ```bash
  cd /home/admin/ws
  colcon build --symlink-install --packages-up-to mobile_manipulator_perception mobile_manipulator_navigation
  source /home/admin/ws/install/setup.bash
  ```

### 6. 執行 `source install/setup.bash` 出現 `not found: ".../vla_interfaces/..."`
- **原因**：工作區 `install/` 索引留有先前套件的殘留紀錄，系統印出警告後仍會正常載入其他套件，**不影響導航功能**。

### 7. 剩餘距離顯示 `0.00` 後回報 `TaskResult.FAILED`
- **可能原因**：定位偏移，或最後的朝向／位置沒有通過到點判定。
- **檢查**：RViz 中光達掃描線是否貼合牆面（偏移時重做 2D Pose Estimate），並查看容器終端機 B 的 `ERROR` / `WARN` 訊息。

### 8. 送出目標後立刻回報 `FAILED`
- **可能原因**：目標點或車子目前位置落在障礙物範圍內、無法規劃路徑，或定位／TF 異常。
- **檢查**：查看容器終端機 B 的訊息，並在 RViz 確認 global costmap。

### 9. Git 上傳注意事項（避免誤推共用主機檔案）
- MIRA 專案根目錄下留有其他組員未追蹤的 `vla-framework/` 資料夾。推送程式碼時**嚴禁使用 `git add .`**，請務必明確指定檔案路徑：
  ```bash
  git add navigation/ pixi.toml pixi.lock
  git commit -m "feat(navigation): add Nav2 waypoint navigation module and README"
  git push -u origin feature/navigation
  ```