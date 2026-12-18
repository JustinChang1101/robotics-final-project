# Robotics Final Project - Voice-Guided Dispensing and Delivery of Granular Materials

本專案整合語音辨識與意圖解析 (Voice-to-JSON)、自主導航 (Navigation)、視覺液位估測 (Fill-Level Estimation) 與機械手臂操作 (ACT & MoveIt Manipulation)，部署於尖端控制實驗室 (Advanced Control Laboratory, ACL) MIRA 移動操作機器人平台。

---

## 1. 專案目錄結構與文件分工規範

### 1.1 目錄結構

```text
robotics-final-project/
├── README.md                 # [本檔案] 全組共用總手冊（含從零啟動步驟、雙機協作與 Git 規範）
├── run_final_project.py      # [核心主程式] MIRA 端任務總指揮（串接語音、導航、視覺與狀態協調）
├── pixi.toml                 # 全組共用的套件與環境變數設定檔（Thor 預設 ROS_DOMAIN_ID=1、DISPLAY=:1）
├── pixi.lock                 # 套件版本鎖定檔
├── voice/                    # 語音輸入與雙語互動模組
│   ├── README.md             # 語音模組專屬說明書（含麥克風與喇叭測試）
│   ├── voice_to_vla_json.py  # 錄音、轉錄與 JSON 意圖解析腳本
│   ├── voice_interaction.py  # 雙語語音回饋與追問確認主迴圈
│   └── command.json          # 語音解析後輸出的目標物品與份量 JSON
├── navigation/               # 自主導航模組
│   ├── README.md             # 導航模組說明書
│   ├── final_project.launch.py # 容器內啟動 SLAM 感知與 Nav2 導航（MoveIt 預設註解；bringup 獨立啟動）
│   ├── nav_to_goal.py        # 讀取站點並呼叫 Nav2 導航
│   └── waypoints.yaml        # 地圖座標系下的站點座標 (pickup_station / handover_zone)
├── fill_level_estimation/    # 視覺液位高度估測模組
│   ├── README.md             # 液位估測模組說明書
│   ├── config/config.yaml    # 視覺視窗開關 (show_window)、錄影與判定參數設定
│   └── main.py               # 訂閱胸前 RGB 相機即時計算杯內填充比例，達標時發布 /pour_done
├── manipulation/             # MoveIt 機械手臂回正與安全放置模組
│   ├── README.md             # 手臂控制與 MoveIt 測試說明書
│   └── recover_and_place.py  # 備用方案：固定軌跡將第 6 軸轉正、放回桌面並安全撤離
└── vla-framework/            # ACT / VLA 策略推論框架（deploy_switch.py / deploy_switch.launch.py 執行於 proart）
    └── README.md             # 資料收集、模型訓練與 deploy.launch.py 部署指南
```

### 1.2 協作與文件規範

1. **Branch 與資料夾的觀念區分**：在電腦硬碟中永遠只有同一個 `robotics-final-project` 資料夾。Branch（分支，如 `main`、`feature/voice`）是平行開發的版本狀態，切換分支時整個資料夾的檔案內容會隨之切換；子資料夾（如 `voice/`、`navigation/`、`manipulation/`）則是為了讓不同組員分開修改不同檔案、避免合併衝突而規劃的模組空間。
2. **單一來源原則（Launch 檔）**：`navigation/final_project.launch.py` 一律在主機 Git 專案內修改，再透過 `docker cp` 複製進 `isaac-ros` 容器執行，**不要直接在容器內改檔**，以免忘記同步回 GitHub 或容器重建時遺失。
3. **總手冊統一維護**：最外層的 `README.md` 僅在 `main` 分支維護，記錄主程式操作方式、全組共用的環境建置、金鑰設定與 Git 協作規範。
4. **子模組獨立說明**：各子系統（如 `voice/`、`manipulation/`）的硬體裝置參數、單獨測試與除錯方式，請寫在各自資料夾底下的 `README.md`。
5. **禁止上傳暫存檔**：測試產生的音訊檔（`.mp3`、`.wav`）、錄影檔（`.mp4`）、紀錄檔（`.jsonl`）或大型模型權重嚴禁上傳至 GitHub。

---

## 2. 系統整合與從頭啟動手冊 (`run_final_project.py`)

本專案採用**「雙機協作架構」**（**所有機器與容器必須統一設定 `ROS_DOMAIN_ID=1` 且連上同一區域網路**）：

* **MIRA 主機（Jetson Thor，`run_final_project.py` + `isaac-ros` Docker）**：
  * Docker 容器內：獨立啟動底層硬體驅動 (`bringup`)，以及感知與導航 (`final_project.launch.py`)。
  * 主機 Pixi 環境：執行語音互動、Nav2 導航控制、胸前相機液位監控，並透過 ROS 2 `Bool` Topic 協調任務切換。
* **推論電腦（`proart`，需透過 SSH 連線執行 `deploy_switch.launch.py`）**：
  * 載入並執行 4 個階段的 ACT / VLA 模型（內含 `deploy_switch.py` 節點），監聽 MIRA 發出的 `/pause_policy`、`/pour_done`、`/handover_start` 並發布 `/return_navigation`。

### 2.1 雙機協調流程總覽（共 5 階段）

```text
[階段 0] 跨機連線與硬體檢查 (Preflight Check, ROS_DOMAIN_ID=1)
   │     確認底層手臂 (/arm) 在線、proart 上的 deploy_switch 已連上線，
   │     並將初始旗標設為 /pause_policy = True（暫停待機）、其餘旗標為 False
   ▼
[階段 1] 語音辨識與雙語追問 (voice/voice_interaction.py)
   │     詢問使用者需求，解析出目標物品與填充比例 (上限 0.8，寫入 voice/command.json)
   ▼
[階段 2] 導航前往工作桌 (navigation/nav_to_goal.py -> pickup_station)
   │     導航至桌子準備點，並低速直線靠近 0.40 m 就定位
   ▼
[階段 3] 啟動視覺液位 & 觸發前三階段 ACT (fill_level_estimation + proart deploy_switch)
   │     1. 啟動視覺液位估測 (main.py --source chest --target <比例>)
   │     2. 等待暖機後發布 /pause_policy = False（解除暫停）-> 啟動前三個模型：
   │        • 模型 1：抓瓶倒料 -> 液位達標時由視覺模組自動發布 /pour_done = True
   │        • 模型 2：收到 /pour_done = True 後，將瓶子轉正放回桌上
   │        • 模型 3：夾取裝好飲料的杯子 -> 到達 handover_pose 暫停並發布 /return_navigation = True
   ▼
[階段 4] 導航返回使用者位置 (navigation/nav_to_goal.py -> handover_zone)
   │     收到 /return_navigation = True 後，帶著杯子導航回到使用者前方
   ▼
[階段 5] 觸發第四階段 ACT 遞杯 + 語音播報完成
         抵達使用者面前後，發布 /handover_start = True -> 通知最後一個 ACT 將杯子遞給使用者，
         偵測到使用者接走或遞出定點穩定後，透過喇叭播報「任務已完成，請慢用。」
```

### 2.2 從零啟動總覽表（要跑什麼、在哪裡跑）

建議使用 **`tmux`** 開啟多個分頁或視窗，依下列順序由上往下啟動（務必等前一步穩定沒報錯，再啟動下一步）：

| 順序 | 所在機器／終端機 | 執行目錄路徑 | 主要指令 | 目的 |
| :---: | :--- | :--- | :--- | :--- |
| **0** | MIRA 主機（Thor） | 任意路徑 | `docker start isaac-ros` | 開啟既有容器（**不要隨便用 `compose up` 重建**） |
| **1** | MIRA `isaac-ros` 容器（終端機 1） | 任意路徑（需已 `source`） | `ros2 launch mobile_manipulator_bringup bringup.launch.py arm_controller_type:=trajectory` | 單獨啟動底盤、相機、手臂驅動（最易出錯，獨立監看） |
| **2** | MIRA `isaac-ros` 容器（終端機 2） | 任意路徑（使用絕對路徑） | `RCUTILS_COLORIZED_OUTPUT=1 ros2 launch /home/admin/final_project.launch.py` | 啟動 SLAM 感知與 Nav2 導航（若主機改過檔需先 `docker cp`） |
| **3** | 從終端機 **SSH 進 `proart`**（終端機 3） | `proart` 的 ROS 2 工作區 | `ros2 launch deploy deploy_switch.launch.py ...` | 一次載入 4 個 ACT / VLA 模型並進入 `PAUSED` 待機 |
| **4** | MIRA 主機（Thor，終端機 4） | `~/robotics-final-project` | `pixi shell` → `python run_final_project.py --step-by-step` | 啟動總指揮主程式，串接語音、導航、視覺與任務切換 |

### 2.3 詳細啟動步驟

#### 步驟零：重開機後的硬體與環境確認（MIRA 主機）

1. **啟動 `isaac-ros` 容器**（在 MIRA 主機任意路徑執行）：
   ```bash
   docker start isaac-ros
   docker exec -it isaac-ros ls -l /home/admin/final_project.launch.py
   ```
   > **重要提醒**：`docker-compose.yaml` 中已註解掉多餘掛載與自動重啟設定。平時開機請一律使用 `docker start isaac-ros`（或 `cd ~/Documents/docker && docker compose start`），**避免誤用 `docker compose up -d` 重建容器**，以免容器內手動安裝的 ROS 套件、`.codex` 設定及 `docker cp` 進去的檔案被洗掉。

2. **（有接螢幕或 RustDesk 時）授權 OpenCV 視窗顯示**：
   在桌面原生終端機（`DISPLAY` 為 `:1`）執行一次：
   ```bash
   xhost +local:
   tmux set-environment -g DISPLAY ":1"
   [ -n "$XAUTHORITY" ] && tmux set-environment -g XAUTHORITY "$XAUTHORITY"
   ```
   若目前**無螢幕**（純 SSH 操作），請先編輯 `~/robotics-final-project/fill_level_estimation/config/config.yaml`，將 `show_window` 改為 `false`（可改開 `save_video: true` 事後回看錄影）。

3. **確認 2.4GHz 無線麥克風接收器已插上 Thor**：
   ```bash
   cd ~/robotics-final-project/voice
   pixi run python voice_to_vla_json.py --list-devices
   ```
   重開機或重插 USB 後麥克風裝置編號可能變動（常見為 `0` 或 `36`），若與 `voice/voice_interaction.py` 第 23 行的 `MIC_DEVICE` 不一致，請更新後再執行主程式。

#### 步驟一：在 `isaac-ros` 容器內單獨啟動底層硬體 `bringup`（終端機 1）

在 MIRA 主機任意路徑進入容器，載入 ROS 工作區後啟動底層驅動：

```bash
docker exec -it isaac-ros bash
export ROS_DOMAIN_ID=1
source /home/admin/ws/install/setup.bash
RCUTILS_COLORIZED_OUTPUT=1 ros2 launch mobile_manipulator_bringup bringup.launch.py arm_controller_type:=trajectory
```

> **重要檢查**：
> * 啟動後確認終端機**沒有**出現 `can_piper is loss` 或相機斷線錯誤。
> * 若有其他分頁開著 Quest 3S 遙操作（`/teleop_control` 或 `/ik`），**務必先關掉**，否則會跟 ACT 模型搶手臂控制權。
> * 將 `bringup` 拆開單獨啟動，是因為底層硬體最容易發生接線或 CAN 錯誤，獨立視窗方便快速重啟除錯。

#### 步驟二：在 `isaac-ros` 容器內啟動感知與導航 `final_project.launch.py`（終端機 2）

* **只有在主機上修改過 `navigation/final_project.launch.py`（或容器被重建）時**，才需先在 **MIRA 主機（容器外）** 執行一次複製：
  ```bash
  docker cp ~/robotics-final-project/navigation/final_project.launch.py isaac-ros:/home/admin/final_project.launch.py
  ```
* 接著另開終端機進入容器，**在任意路徑**下使用絕對路徑啟動（若需使用 MoveIt，請先在主機反註解 `final_project.launch.py` 中的 `moveit.launch.py` 並重新 `docker cp`）：
  ```bash
  docker exec -it isaac-ros bash
  export ROS_DOMAIN_ID=1
  source /home/admin/ws/install/setup.bash
  RCUTILS_COLORIZED_OUTPUT=1 ros2 launch /home/admin/final_project.launch.py
  ```
* 確認方式：終端機會印出帶 `[節點名稱-編號]` 前綴的 `perception` 與 `navigation` 啟動訊息，且另開容器終端機執行 `ros2 node list` 可看到對應節點。（若個別節點沒在螢幕印 log，可在容器內執行 `ros2 topic echo /rosout` 查看。）

#### 步驟三：透過 SSH 連線至 `proart` 啟動 VLA 模型切換器（終端機 3）

ACT / VLA 模型跑在另一台名為 **`proart`** 的電腦上，請另開終端機 **SSH 連進 `proart`**（將 `<user>` 與 `<proart_ip_or_host>` 換成實際帳號與 IP／主機名），確認與 MIRA 同處一區網且 **`ROS_DOMAIN_ID=1`**：

```bash
# 1. SSH 連線到 proart 電腦
ssh <user>@<proart_ip_or_host>

# 2. 切換到 proart 上的 ROS 2 工作區並載入環境
cd ~/Documents/vla-framework/
source ~/Documents/vla-framework/ros_ws/install/setup.bash && export ROS_DOMAIN_ID=1
或直接 pixi shell 進vla

# 3. 啟動 deploy_switch.launch.py（一次載入 4 個模型並於同程序內依序切換）
ros2 launch deploy deploy_switch.launch.py \
model:=advanced-control/act_piper_pour_rice_pour_merged      repo:=advanced-control/piper_pour_rice_pour_merged \
model2:=advanced-control/act_piper_pour_rice_return_merged    repo2:=advanced-control/piper_pour_rice_return_merged \
model3:=advanced-control/act_piper_pick_sinkcup_160   repo3:=advanced-control/piper_pick_sinkcup_160 \
model4:=advanced-control/act_piper_give_cup_different_env      repo4:=advanced-control/piper_give_cup_merged_living_room 

# 其他手動輔助
# 1. 開始（跑第 1 個模型：倒）
ros2 topic pub -1 -w 1 /pause_policy std_msgs/msg/Bool "{data: false}"

# 2. 倒完，切到第 2 個模型（回正）
ros2 topic pub -1 -w 1 /pour_done std_msgs/msg/Bool "{data: true}"

# 3. 回到待命姿勢後自動切到第 3 個模型，不用發

# 4. 回到全 0 姿勢後自動暫停，3 秒後發 /return_navigation，不用發
#    可以另開終端機看有沒有發出：
ros2 topic echo /return_navigation

# 5. 回到起點、人坐好了，手動發，切到第 4 個模型（遞杯子）
ros2 topic pub -1 -w 1 /handover_start std_msgs/msg/Bool "{data: true}"

# 可手動切換模型
ros2 topic pub -1 -w 1 /select_model std_msgs/msg/Int32 "{data: 2}"
```

看到下面這行代表 4 個模型載入完成，此時**手臂處於暫停狀態**，等待 MIRA 抵達工作桌後發布 `/pause_policy = False` 才會開始動作：

```text
deploy_switch ready with 4 model(s) [...], PAUSED. Press left grip to start.
```

> **提示**：若該終端機之後想直接在背景保留、避免 SSH 斷線中斷 VLA，建議先在 `proart` 內開啟 `tmux` 再執行上方 launch 指令。

##### `deploy_switch.launch.py` 參數說明

| 參數 | 說明 |
| :--- | :--- |
| `model` / `repo` ... `model4` / `repo4` | 依序為倒米、回正、夾水槽杯、遞杯。`model` 是訓練好的模型，`repo` 是**該模型訓練時用的資料集**（用來讀正規化統計值，不是模型名稱，填錯會出現 404 或動作偏掉）。 |
| `standby_pose` | 回正模型結束的待機姿勢（前 6 軸，rad）。手臂到達後才會切到夾杯模型。 |
| `standby_tol` | 判定到達待機姿勢的最大關節誤差（rad），預設 `0.05`。 |
| `handover_pose` | 夾杯模型結束、遞杯模型開始的姿勢（前 6 軸，rad）。 |
| `handover_tol` | 判定到達遞杯起始姿勢的最大關節誤差（rad），預設 `0.05`。 |
| `handover_wait` | 到達遞杯起始姿勢後，等待幾秒再發布 `/return_navigation`，預設 `3.0`。 |
| `blend_steps`（選用） | 切換模型後，從目前關節平滑過渡到模型輸出所用的步數，越大越平順，預設 `25`。 |
| `n_action_steps`（選用） | 每次預測的動作塊執行幾步後重新看影像，越小越會邊看邊修正，預設用模型自己的值。 |

##### 模型切換條件一覽

| 切換 | 觸發條件 |
| :--- | :--- |
| 待機 → 倒米 | 收到 `/pause_policy = False`（由 MIRA 抵達工作桌並完成視覺暖機後發布） |
| 倒米 → 回正 | 收到 `/pour_done = True`（由 `fill_level_estimation/main.py` 發布） |
| 回正 → 夾水槽杯 | `/pour_done` 已觸發，且手臂到達 `standby_pose` |
| 夾水槽杯 → 暫停 | 手臂到達 `handover_pose`：自動暫停，等 `handover_wait` 秒後發布 `/return_navigation = True`，通知 MIRA 導航回使用者位置 |
| 暫停 → 遞杯 | 導航抵達使用者面前，收到 `/handover_start = True` 後自動繼續 |

##### `proart` 端常見問題

* **一直顯示 `Waiting for data... missing: ...`**：後面列出的就是還沒收到資料的項目（`joint_state` 或某個相機），請確認 MIRA 容器內的 `bringup` 與相機話題有正常發布且兩機 `ROS_DOMAIN_ID=1`。
* **`FileNotFoundError ... meta/info.json` 或 HF 404**：`repo` 填成模型名稱或資料集不存在，請填訓練用的資料集名稱，且確認本機快取 `~/.cache/huggingface/lerobot/<repo>/` 存在。
* **一直停在 `waiting for standby pose`**：手臂停在待機姿勢附近但沒進公差內，可適度調大 `standby_tol`。
* **切換時動作卡頓**：調大 `blend_steps`（例如 `45`）。

#### 步驟四：在 MIRA 主機啟動整合主程式 `run_final_project.py`（終端機 4）

回到 **MIRA 主機（Thor，容器外）**，進入專案根目錄與 Pixi 環境（`pixi.toml` 的 `thor` 環境會自動設定 `ROS_DOMAIN_ID=1` 與 `DISPLAY=:1`），設定 OpenAI API 金鑰後執行：

```bash
cd ~/robotics-final-project
pixi shell
export OPENAI_API_KEY="sk-proj-貼上你的合法API金鑰"

# 方式 A：【推薦測試用】單步確認模式（每階段開始前暫停，按 Enter 才執行下一步）
python run_final_project.py --step-by-step

# 方式 B：【正式 Demo 用】全自動連續執行（從語音詢問一路跑到任務完成）
python run_final_project.py
```

##### 命令列參數說明（CLI Flags）

| 指令參數 | 說明 | 適用時機 |
| :--- | :--- | :--- |
| `python run_final_project.py` | **全自動模式**：所有階段依序自動執行不暫停。 | 正式 Demo 展示 |
| `--step-by-step` | **單步確認模式**：每個階段開始前會在終端機暫停並提示下一步動作，確認環境安全後按 `Enter` 才繼續。 | 整合測試、分段驗收 |
| `--skip-voice` | **跳過語音收音**：不開啟麥克風，直接沿用上一次寫入 `voice/command.json` 的物品與份量設定（可搭配 `--step-by-step` 一起使用）。 | 環境嘈雜或純測導航與手臂動作時 |

> **手動單獨測試視覺液位估測時注意**：必須先 `cd ~/robotics-final-project/fill_level_estimation` 再跑 `pixi run python main.py --source chest --target 0.7`，否則程式會找不到預設的相對路徑 `config/config.yaml`。

---

### 2.4 主程式內部可調整參數一覽 (`CONFIG` 區塊)

只要打開 `~/robotics-final-project/run_final_project.py` 上方的 **`CONFIG = { ... }`** 字典，即可調整導航距離、視覺暖機時間與遞杯結束判定門檻：

#### 1. 導航站點與靠近距離設定（對應 `navigation/waypoints.yaml`）

| 參數名稱 | 預設值 | 功能說明 |
| :--- | :--- | :--- |
| `PICKUP_WAYPOINT` | `"pickup_station"` | 工作桌在 `waypoints.yaml` 中的站點名稱。 |
| `PICKUP_APPROACH_DIST` | `0.40` (公尺) | 抵達桌子準備點後，低速直線往前靠近桌面的距離。 |
| `HANDOVER_WAYPOINT` | `"handover_zone"` | 使用者遞送點在 `waypoints.yaml` 中的站點名稱。 |
| `HANDOVER_APPROACH_DIST` | `0.00` (公尺) | 抵達使用者點後的額外前衝距離（預設 `0.0` 避免撞到使用者）。 |

#### 2. 視覺液位估測設定（對應 `fill_level_estimation/main.py`）

| 參數名稱 | 預設值 | 功能說明 |
| :--- | :--- | :--- |
| `FILL_WARMUP_SEC` | `2.0` (秒) | 啟動 YOLO 視覺程序後等待幾秒再發布 `/pause_policy=False` 開始倒料，確保胸前相機已開始收圖。 |
| `FILL_STOP_AFTER_POUR` | `True` | 收到 `/pour_done=True` 後（延遲 `1.5` 秒確保封包送達）自動關閉視覺程序，釋放 Thor GPU 資源。 |

#### 3. 階段五（遞杯給使用者）結束判定門檻

發布 `/handover_start = True` 後，主程式會即時監聽 `/piper_joint_states`，滿足以下條件時自動判定遞杯完成並播報結束語音：

| 參數名稱 | 預設值 | 功能說明 |
| :--- | :--- | :--- |
| `HANDOVER_MIN_SEC` | `5.0` (秒) | 發布 `/handover_start` 後至少等待幾秒才開始偵測是否完成（避免手臂剛起步就被誤判）。 |
| `HANDOVER_STILL_HOLD_SEC` | `1.5` (秒) | 手臂遞出定點保持靜止幾秒後視為遞杯完成。 |
| `HANDOVER_TIMEOUT_SEC` | `20.0` (秒) | 遞杯階段的最大等待秒數上限（超時自動結束）。 |
| `GRIPPER_OPEN_THRESH` | `0.025` (公尺) | 夾爪寬度 (`piper_joint7`) **大於**此值時，判定使用者已接走杯子。 |
| `STILL_DELTA_THRESH` | `0.015` (弧度) | 連續取樣之間 6 軸最大角度變化量**小於**此值時，判定手臂已抵達遞杯終點並停穩。 |

### 2.5 主程式常見錯誤與快速排除

* **錯誤 1：`[警告] 尚未偵測到另一台電腦上的 deploy_switch.py 訂閱 /pause_policy 或 /handover_start！`**
  * **原因**：還沒 SSH 進 `proart` 啟動 `deploy_switch.launch.py`，或兩台電腦 `ROS_DOMAIN_ID` 不一致（未設為 `1`）、防火牆阻擋 UDP 封包。
  * **解決**：確認兩台電腦在同一個 Wi-Fi / 區網下，且都設定 `export ROS_DOMAIN_ID=1` 並已啟動 `proart` 的 `deploy_switch.launch.py`。
* **錯誤 2：`[錯誤] 偵測不到機械手臂底層驅動 (/arm)！`**
  * **原因**：容器內的 `bringup.launch.py` 尚未啟動、未設定 `ROS_DOMAIN_ID=1`，或 `arm_controller_type:=trajectory` 參數把 `/piper_joint_cmd` 關掉了。
  * **解決**：在容器內執行 `export ROS_DOMAIN_ID=1` 並用 `ros2 topic info /piper_joint_cmd` 確認 `Subscription count: 1`（若為 `0`，請檢查或移除 `bringup.launch.py` 的 `arm_controller_type:=trajectory` 參數）。
* **錯誤 3：`qt.qpa.xcb: could not connect to display` 導致視覺程式閃退、一直沒發 `/pour_done=True`**
  * **原因**：在無螢幕 SSH 終端機執行時 `show_window` 仍為 `true`，或 `DISPLAY` 編號與目前桌面（Thor 為 `:1`）不符／未執行 `xhost +local:`。
  * **解決**：無螢幕時將 `fill_level_estimation/config/config.yaml` 的 `show_window` 設為 `false`；有螢幕時確認 `pixi.toml` 的 `[feature.thor.activation.env]` 為 `DISPLAY = ":1"` 並在桌面執行 `xhost +local:`。
* **錯誤 4：倒料時視覺已顯示達標，但手臂沒有停下來**
  * **原因**：`fill_level_estimation/main.py` 內設有經驗補償值 `FILL_OFFSET = 0.10`（實際液位高度須比目標值多 `10%` 才會觸發 `/pour_done = True`）。
  * **解決**：確認胸前相機沒有被手臂遮擋視線；若需微調觸發敏感度，可修改 `fill_level_estimation/main.py` 上方的 `FILL_OFFSET`。
* **錯誤 5：語音校準失敗 `ALSA error -22`（找不到裝置）**
  * **原因**：2.4GHz 無線麥克風 USB 接收器鬆脫，或重插後裝置編號已從 `36` 變成 `0` 等新編號。
  * **解決**：先執行 `pactl list short sources` 確認有 `alsa_input.usb-...`，再用 `python voice/voice_to_vla_json.py --list-devices` 確認最新編號並更新 `voice/voice_interaction.py` 第 23 行的 `MIC_DEVICE`（或暫時加上 `--skip-voice` 略過語音階段）。
* **緊急中斷方式**：任何時候只要按下 **`Ctrl + C`**（或拍下 MIRA 機身上的紅色實體急停按鈕），主程式會立刻安全關閉子程序。

---

## 3. Pixi 套件環境建置與驗證

本專案使用 Pixi 管理所有 Python 與系統相依套件，不需手動建立 Conda 或 venv，也不需使用 `sudo` 更改機器人系統環境。

### 3.1 在實驗室 Linux 主機（MIRA）安裝與啟動

打開 Bash 終端機，進入專案根目錄後執行：

```bash
cd ~/robotics-final-project
pixi install
pixi shell
```

進入環境後，終端機提示字元最前方會出現 `(robotics-final-project)`。若不進入 `pixi shell`，也可以直接用 `pixi run python <檔名.py>` 執行單一程式。

> **小提醒**：在 Thor 的 `pixi shell` 內直接執行 `nano` 若發生 `Segmentation fault (core dumped)`，是因為環境的 `LD_LIBRARY_PATH` / `TERMINFO` 與系統 `ncurses` 衝突。請改用 `env -u LD_LIBRARY_PATH -u TERMINFO nano <檔名>`，或直接使用 VS Code 編輯。

### 3.2 在個人 Windows 筆電安裝與啟動

打開 PowerShell，進入專案根目錄後執行（Windows 筆電無機器人底層驅動，需指定 `-e win` 環境）：

```powershell
cd <你的專案路徑>\robotics-final-project
pixi install -e win
pixi shell -e win
```

### 3.3 補裝新套件與驗證環境

若開發過程中需要新增套件，請務必使用 `pixi add`（嚴禁直接使用全域 `pip install`），這樣才會寫入 `pixi.toml` 並同步給其他組員：

```bash
# Linux (Bash) 安裝範例：
pixi add ffmpeg
pixi add --pypi edge-tts

# Windows (PowerShell) 安裝範例：
pixi add -e win ffmpeg
pixi add -e win --pypi edge-tts
```

安裝完成後，請執行以下指令確認核心套件與 GPU 加速狀態：

```bash
# 1. 檢查已安裝的套件清單
# Linux (Bash):
pixi list | grep -E "openai|whisper|mediapipe|edge-tts|ffmpeg"

# Windows (PowerShell):
pixi list | Select-String -Pattern "openai|whisper|mediapipe|edge-tts|ffmpeg"

# 2. 實際測試 Python 匯入與 CUDA GPU 狀態（MIRA 上 CUDA 必須為 True）
python -c "import openai, whisper, mediapipe, torch; print('套件匯入成功 | CUDA 可用:', torch.cuda.is_available())"
```

注意事項：
* 在 Python 程式中匯入 `openai-whisper` 時，模組名稱為 `whisper`。
* 若 MIRA 上顯示 `CUDA 可用: False`，代表抓到了純 CPU 版 PyTorch，請參考學長工作目錄（`~/Shaun/pixi.toml`）中的 Jetson Thor CUDA 設定區段進行修正。

---

## 4. 環境準備與 OpenAI API 金鑰設定

執行語音辨識或 LLM 解析相關程式前，必須先在當前終端機設定 `OPENAI_API_KEY` 環境變數。**嚴禁將金鑰直接寫死在 `.py` 程式碼或 `.md` 文件中上傳至 GitHub，否則金鑰會被自動停用。**

> 單純打 `export`（Linux）或 `$env:`（Windows）只對「當下這一個終端機視窗」有效；只要關掉視窗、或另外開一個新的分頁，金鑰就會消失，必須重新輸入。

### 4.1 在實驗室 Linux 主機（MIRA）設定

```bash
# 設定金鑰（注意等號前後不可有空格）
export OPENAI_API_KEY="sk-proj-貼上你的合法API金鑰"

# 驗證金鑰是否已成功寫入當前終端機（確認結尾字元正確）
echo \$OPENAI_API_KEY
```

### 4.2 在個人 Windows 筆電設定（PowerShell）

```powershell
# 設定金鑰（PowerShell 專用語法）
\$env:OPENAI_API_KEY="sk-proj-合法API金鑰"

# 驗證金鑰是否已成功寫入當前視窗
echo \$env:OPENAI_API_KEY
```

---

## 5. Git 團隊協作標準流程

在實驗室共用 MIRA 主機時，多位組員會輪流登入同一個 `robot` 帳號操作。每次開工前務必先確認當前分支與檔案狀態。

### 5.1 每日開工前標準流程

```bash
# 步驟 1：進入專案根目錄
cd ~/robotics-final-project    # Windows 請改為你的本機路徑

# 步驟 2：查看目前這台電腦停留在哪個分支（前面有 * 號代表目前位置）
git branch

# 步驟 3：向 GitHub 下載最新的分支清單與修改紀錄（不覆蓋本機檔案）
git fetch origin

# 步驟 4：切換到你要開發的分支（例如 feature/voice）
git switch feature/voice

# 步驟 5：將該分支在雲端的最新程式碼拉進本機資料夾
git pull

# 步驟 6：同步更新組員新安裝的 Pixi 套件
pixi install                   # Windows 請加上 -e win
```

### 5.2 每日收工上傳標準流程

上傳前請先清除測試產生的音訊暫存檔，並檢查修改清單：

```bash
# 步驟 1：回到專案最上層根目錄
cd ~/robotics-final-project    # Windows 請改為你的本機路徑

# 步驟 2：刪除測試產生的臨時音訊檔
# Linux (Bash):
rm -f voice/*.mp3 voice/*.wav
# Windows (PowerShell):
Remove-Item voice\*.mp3, voice\*.wav -ErrorAction SilentlyContinue

# 步驟 3：檢查目前分支與即將上傳的檔案清單（確認沒有誤加暫存檔或大檔案）
git branch
git status

# 步驟 4：將所有變更加入準備存檔區
git add .

# 步驟 5：建立本地端存檔紀錄並寫明修改內容
git commit -m "簡述本次修改內容"

# 步驟 6：推送到 GitHub 雲端
git push
```

若第一次推送新建的本地分支，終端機提示 `has no upstream branch`，請改用：

```bash
git push -u origin <你的分支名稱>
```

---

## 6. 常見 Git 與 Pixi 問題排解

### 問題 1：在 MIRA 上執行 `git pull` 後，資料夾裡沒出現組員新開分支的檔案
* **原因**：`git pull` 只會把雲端紀錄抓進隱藏資料庫，並更新「你目前所在分支（例如 `main`）」的檔案，不會自動幫你切換分支。
* **解決方式**：先執行 `git fetch origin` 取得新分支資訊，再執行 `git switch <組員的分支名稱>` 切換過去，檔案就會出現。

### 問題 2：不小心把測試用的 `.mp3` 或 `.wav` 執行了 `git add`，刪掉檔案後 `git status` 同時顯示綠色 `new file` 與紅色 `deleted`
* **原因**：在刪除檔案前就已經將它加入暫存區（Staging Area），直接 `commit` 仍會把舊檔推上 GitHub。
* **解決方式**：使用 `--staged` 參數將該檔案退回未加入狀態：
  ```bash
  git restore --staged voice/mira_reply.mp3 voice/mira_reply.wav
  git status
  ```

### 問題 3：不同分支都改到了最外層 `README.md`，導致合併衝突
* **原因**：`main` 與功能分支同時修改了同一份根目錄說明書。
* **解決方式**：先在 `main` 分支整合並推送最終版 `README.md`，接著切換到功能分支，直接用 `main` 的版本覆蓋過去：
  ```bash
  git switch feature/voice
  git pull
  git checkout main -- README.md
  git add README.md
  git commit -m "同步 main 分支的統一版 README"
  git push
  ```

### 問題 4：在 MIRA 上執行 `pixi install` 時出現不支援 `linux-aarch64` 平台錯誤
* **原因**：組員在 Windows 電腦修改 `pixi.toml` 時，覆蓋或遺漏了 `platforms` 欄位中的 `"linux-aarch64"`。
* **解決方式**：打開 `pixi.toml`，確認 `[workspace]` 或 `[project]` 區塊中包含所有團隊平台：
  ```toml
  platforms = ["linux-aarch64", "linux-64", "win-64"]
  ```

### 問題 5：執行語音程式時出現 `Error code: 401 - Incorrect API key provided`
* **原因**：當前終端機未設定金鑰，或 MIRA 系統環境變數中殘留了已失效的舊金鑰（例如結尾為 `QUMA` 的廢棄金鑰）。
* **解決方式**：
  1. 在當前終端機重新執行 `export OPENAI_API_KEY="你的新金鑰"`（Windows 為 `$env:OPENAI_API_KEY="你的新金鑰"`）。
  2. 若每次在 MIRA 開新終端機都會變回舊金鑰，請檢查啟動設定檔是否被寫死舊值：
     ```bash
     grep "OPENAI" ~/.bashrc ~/.zshrc
     ```
     若查出有舊的 `export OPENAI_API_KEY=...` 行，請用編輯器將其刪除。

### 問題 6：執行時出現 `command not found`（如 `edge-tts` 或 `ffmpeg` 找不到）
* **原因**：忘記先執行 `pixi shell` 進入獨立環境，或當前分支尚未安裝該套件。
* **解決方式**：確認終端機提示字元前方有 `(robotics-final-project)`，若無請先執行 `pixi shell`（Windows 請執行 `pixi shell -e win`），並執行 `pixi install`（Windows 加上 `-e win`）補齊套件。

---

## 7. GitHub Pull Request 合併（Merge）與後續開發規範

當功能分支（如 `feature/voice`）測試完成並準備併入 `main` 時，請在 GitHub 網頁發起 Pull Request，並依照以下規範操作。

### 7.1 Pull Request 三種合併方式選擇

點擊綠色 `Merge pull request` 按鈕時，統一使用預設的 **Create a merge commit**：

1. **Create a merge commit（預設推薦）**：完整保留功能分支的所有修改紀錄，並在 `main` 產生一個合併節點。支援合併後繼續沿用原分支進行下一階段開發。
2. **Squash and merge**：將所有修改紀錄壓縮成單一紀錄併入 `main`。因會改寫歷史紀錄，採用此方式後必須刪除原分支，不可繼續沿用。
3. **Rebase and merge**：將修改紀錄重新接在 `main` 尾端成單一直線。同樣會改寫紀錄編號，不建議在共用分支上使用。

### 7.2 合併後繼續沿用同一個分支開發（推薦流程）

若希望在合併後繼續使用原分支（例如在 `feature/voice` 繼續開發 ROS 2 Topic 串接功能）：

1. 在 GitHub 網頁按下 `Confirm merge` 完成合併後，**不要點擊隨後出現的 `Delete branch` 按鈕**。
2. 每次準備開始新一輪程式修改前，務必先在終端機（Linux Bash 或 Windows PowerShell 皆同）執行以下指令，將 `main` 的最新狀態同步回功能分支，避免下次合併時發生衝突：

```bash
# 步驟 1：切換回 main 分支
git switch main

# 步驟 2：將 GitHub 上剛合併完成的最新 main 拉回本機
git pull

# 步驟 3：切回你的功能分支
git switch feature/voice

# 步驟 4：將 main 的最新進度併入功能分支，對齊起跑點
git merge main

# 步驟 5：將對齊後的狀態同步推上 GitHub
git push
```
