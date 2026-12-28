# Voice-Guided Dispensing and Delivery of Granular Materials

本專案為國立臺灣大學機器人學期末專題（Group 15），整合**雙語語音辨識**、**自主導航 (Nav2)**、**VLM 來源材料確認**、**視覺液位估測 (YOLO11n-seg)** 與**四階段機械手臂操作 (ACT)**，部署於尖端控制實驗室（ACL）的 **MIRA** 移動操作機器人平台。

* **Demo 影片**：[YouTube](https://youtu.be/vvYJza8u1BQ)
* **GitHub 專案**：[JustinChang1101/robotics-final-project](https://github.com/JustinChang1101/robotics-final-project)

---

## 1. 系統流程總覽

本專案採用**雙機協作架構**（MIRA 主機 + `proart` GPU 推論電腦），**所有終端機與容器都必須設定 `ROS_DOMAIN_ID=1` 並處於同一區域網路**。

```text
[階段 1] 雙語語音辨識 (voice/)
   └─ 詢問需求，解析目標物品、份量比例 (0.1–0.8) 與送達地點 (bed / sofa / desk)
        │
[階段 2] 導航前往工作桌 (Nav2 -> pickup_station)
   └─ 抵達準備點後低速前進 0.5 m 就定位
        │
[階段 2.5] VLM 來源材料確認 (OpenAI gpt-4o-mini)
   └─ 確認桌上的大杯（把手朝右）是否為使用者要的材料；不符則返回通知並終止
        │
[階段 3] 倒料與取杯 (YOLO 視覺液位估測 + proart ACT 1–3)
   └─ 啟動液位監控 -> 發布 /pause_policy=False -> 倒料達標 (/pour_done=True)
      -> 放回大杯 -> 夾取接收杯並發布 /return_navigation=True
        │
[階段 4] 導航返回使用者位置 (Nav2 -> bed / sofa / desk)
   └─ 未指定地點時預設送到 bed
        │
[階段 5] 遞杯與語音完成通知 (proart ACT 4 + TTS)
   └─ 發布 /handover_start=True -> 偵測夾爪張開 (> 0.025 m) 或手臂穩定後播報完成
```

---

## 2. 快速啟動步驟（從零開始）

建議使用 `tmux` 開啟多個終端機視窗，**依序執行以下步驟**（前三個步驟的終端機都要確認 `export ROS_DOMAIN_ID=1`）。

### 步驟 1：啟動 `isaac-ros` 容器並開啟 MIRA 硬體（終端機 1）

先啟動既有容器（**請勿用 `docker compose up` 重建容器**，以免容器內檔案遺失）：

```bash
docker start isaac-ros
docker exec -it isaac-ros bash
```

進入容器後，確認 `ROS_DOMAIN_ID=1` 並啟動 `bringup.launch.py`：

```bash
export ROS_DOMAIN_ID=1
source /home/admin/ws/install/setup.bash
ros2 launch mobile_manipulator_bringup bringup.launch.py arm_controller_type:=trajectory
```

> 確認終端機沒有出現 `can_piper is loss` 或相機斷線錯誤；若其他分頁開著 Quest 3S 遙操作，請先關閉。

### 步驟 2：在 Docker 內啟動感知與導航（終端機 2）

另開終端機進入 `isaac-ros` 容器，確認 `ROS_DOMAIN_ID=1` 後啟動 `final_project.launch.py`：

```bash
docker exec -it isaac-ros bash
export ROS_DOMAIN_ID=1
source /home/admin/ws/install/setup.bash
ros2 launch /home/admin/final_project.launch.py
```

> 如果有在主機修改過 `navigation/final_project.launch.py`，請先在容器外執行：
> `docker cp ~/robotics-final-project/navigation/final_project.launch.py isaac-ros:/home/admin/final_project.launch.py`

### 步驟 3：SSH 進 `proart` 啟動 4 個 ACT 模型切換器（終端機 3）

另開終端機連線至 `proart` 推論電腦（將帳號與 IP 換成實際設定）：

```bash
ssh <user>@<proart_ip_or_host>
cd ~/Documents/vla-framework/
source ~/Documents/vla-framework/ros_ws/install/setup.bash
export ROS_DOMAIN_ID=1

ros2 launch deploy deploy_switch.launch.py \
  model:=advanced-control/act_piper_pour_rice_pour_merged \
  repo:=advanced-control/piper_pour_rice_pour_merged \
  model2:=advanced-control/act_piper_pour_rice_return_merged \
  repo2:=advanced-control/piper_pour_rice_return_merged \
  model3:=advanced-control/act_piper_pick_sinkcup_160 \
  repo3:=advanced-control/piper_pick_sinkcup_160 \
  model4:=advanced-control/act_piper_give_cup_different_env \
  repo4:=advanced-control/piper_give_cup_merged_living_room
```

看到 `deploy_switch ready with 4 model(s) [...], PAUSED.` 即代表載入完成，等待主程式發送啟動訊號。

### 步驟 4：進入 Pixi 環境、設定 API 金鑰並確認麥克風（終端機 4）

回到 **MIRA 主機（容器外）**，進入專案資料夾與 Pixi 環境，確認 `ROS_DOMAIN_ID=1` 並設定 OpenAI API 金鑰（語音辨識、LLM 解析與階段 2.5 的 VLM 檢查都會用到）：

```bash
cd ~/robotics-final-project
pixi shell
export ROS_DOMAIN_ID=1
export OPENAI_API_KEY="sk-proj-貼上你的合法API金鑰"
```

**跑主程式前，請先確認無線麥克風裝置編號是否與程式設定一致：**

```bash
cd ~/robotics-final-project/voice
python voice_to_vla_json.py --list-devices
```

重開機或重插 USB 後裝置編號可能會變動（常見為 `0` 或 `36`）。若與 `voice/voice_interaction.py` 中的 `MIC_DEVICE` 不一致，請修改後存檔，再回到專案根目錄。

### 步驟 5：執行主程式

```bash
cd ~/robotics-final-project

# 推薦測試用：每個階段開始前暫停，按 Enter 才繼續
python run_final_project.py --step-by-step

# 正式 Demo 用：全自動執行
python run_final_project.py
```

* 加上 `--skip-voice` 可跳過麥克風收音，直接沿用上次的 `voice/command.json`（適合純測導航或手臂動作）。
* 執行中隨時按 **`Ctrl + C`** 即可中斷。

---

## 3. 主程式可調參數 (`run_final_project.py` 的 `CONFIG`)

| 參數 | 預設值 | 說明 |
| :--- | :--- | :--- |
| `PICKUP_WAYPOINT` | `"pickup_station"` | 工作桌在 `navigation/waypoints.yaml` 的站點名稱 |
| `PICKUP_APPROACH_DIST` | `0.5` m | 抵達工作桌準備點後，低速直線靠近桌面的距離 |
| `HANDOVER_WAYPOINT` | `"bed"` | 未辨識或未指定地點時的預設送達站點 |
| `HANDOVER_APPROACH_DIST` | `0.00` m | 抵達使用者位置後的額外前衝距離 |
| `FILL_WARMUP_SEC` | `2.0` s | 啟動 YOLO 液位監控後等待幾秒再開始倒料 |
| `FILL_STOP_AFTER_POUR` | `False` | 收到 `/pour_done=True` 後是否立刻關閉視覺程式 |
| `HANDOVER_MIN_SEC` | `3.0` s | 發布 `/handover_start` 後至少等待幾秒才開始判定完成 |
| `HANDOVER_STILL_HOLD_SEC` | `1.5` s | 條件成立後需持續幾秒才視為遞杯完成 |
| `HANDOVER_TIMEOUT_SEC` | `20.0` s | 遞杯階段最大等待時間上限 |
| `GRIPPER_OPEN_THRESH` | `0.025` m | 夾爪 (`piper_joint7`) 大於此值視為已鬆開杯子 |
| `STILL_DELTA_THRESH` | `0.015` rad | 連續取樣間最大關節變化小於此值視為靜止 |
| `SOURCE_CHECK_ENABLED` | `True` | 是否啟用階段 2.5 的 VLM 來源材料確認 |
| `SOURCE_CHECK_ON_ERROR` | `"continue"` | VLM 沒抓到圖或連線錯誤時的策略（`"continue"` / `"stop"`） |
| `CHEST_IMAGE_TOPIC` | `"/camera_chest/color/image_raw/decoded"` | 階段 2.5 抓取影像的胸前相機 topic |
| `VLM_MODEL` | `"gpt-4o-mini"` | 階段 2.5 使用的 VLM 模型名稱 |

---

## 4. 常見問題快速排除

* **偵測不到手臂驅動 (`/arm`)**：確認步驟 1 已啟動且 `ROS_DOMAIN_ID=1`；有時候只是 DDS 探索較慢，直接重跑一次 `run_final_project.py` 即可（程式啟動檢查最多會等 5 秒）。
* **連不到 `proart` 的 `deploy_switch.py`**：確認兩台電腦在同一個區網、都設定 `ROS_DOMAIN_ID=1`，且步驟 3 已啟動完成。
* **視覺視窗報錯 `qt.qpa.xcb: could not connect to display`**：無螢幕（純 SSH）操作時，請將 `fill_level_estimation/config/config.yaml` 的 `show_window` 改為 `false`；有接螢幕時先在桌面執行 `xhost +local:`。
* **語音校準失敗 `ALSA error -22`**：檢查無線麥克風 USB 接收器是否插好，並用 `python voice/voice_to_vla_json.py --list-devices` 重確認 `MIC_DEVICE`。
* **OpenAI API 回報 `401`**：確認當前終端機已重新執行 `export OPENAI_API_KEY="你的金鑰"`（開新終端機需重新設定）。

---

## 5. 專案目錄與協作提醒

```text
robotics-final-project/
├── README.md                 # 本總手冊
├── run_final_project.py      # MIRA 端主控程式（含 VLM 材料確認邏輯）
├── pixi.toml / pixi.lock     # Pixi 環境與套件設定
├── voice/                    # 雙語語音辨識與 TTS 互動模組
├── navigation/               # Nav2 導航腳本、waypoints.yaml 與 final_project.launch.py
├── fill_level_estimation/    # YOLO11n-seg 液位估測模組
├── manipulation/             # 備用 MoveIt 回正與放置腳本
└── vla-framework/            # ACT 模型收集、訓練與部署指南
```

* **環境安裝**：首次使用請執行 `pixi install`（Windows 筆電請加 `-e win`）。新增套件請用 `pixi add`，勿直接使用全域 `pip install`。
* **請勿上傳的檔案**：測試音訊（`.mp3`、`.wav`）、錄影（`.mp4`）、VLM 檢查留檔（`last_source_check.jpg`）、模型權重與任何含 API 金鑰的檔案。
* **Git 規範**：開工前先 `git pull` 與 `pixi install`，收工前確認 `git status` 無暫存檔後再 `commit` 與 `push`。