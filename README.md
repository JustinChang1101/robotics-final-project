# Robotics Final Project - Voice-Guided Granular Portioning and Delivery

本專案整合語音辨識與意圖解析 (Voice-to-JSON)、自主導航 (Navigation)、視覺液位估測 (Fill-Level Estimation) 與機械手臂操作 (ACT & MoveIt Manipulation)，部署於尖端控制實驗室 (Advanced Control Laboratory, ACL) MIRA 移動操作機器人平台。

---

## 1. 專案目錄結構與文件分工規範

### 1.1 目錄結構

```text
robotics-final-project/
├── README.md                 # [本檔案] 全組共用總手冊（含主程式啟動與全組協作規範）
├── run_final_project.py      # [核心主程式] 串接語音、導航、液位偵測與四階段手臂動作的總指揮
├── pixi.toml                 # 全組共用的套件設定檔
├── pixi.lock                 # 套件版本鎖定檔
├── voice/                    # 語音輸入與雙語互動模組
│   ├── README.md             # 語音模組專屬說明書（含麥克風與喇叭測試）
│   ├── voice_to_vla_json.py  # 錄音、轉錄與 JSON 意圖解析腳本
│   ├── voice_interaction.py  # 雙語語音回饋與追問確認主迴圈
│   └── command.json          # 語音解析後輸出的目標物品與份量 JSON
├── navigation/               # 自主導航模組
│   ├── README.md             # 導航模組說明書
│   ├── final_project.launch.py # 容器內一鍵啟動底盤、相機、手臂驅動、SLAM 感知與 Nav2
│   ├── nav_to_goal.py        # 讀取站點並呼叫 Nav2 導航
│   └── waypoints.yaml        # 地圖座標系下的站點座標 (pickup_station / handover_zone)
├── fill_level_estimation/    # 視覺液位高度估測模組
│   ├── README.md             # 液位估測模組說明書
│   └── main.py               # 訂閱胸前 RGB-D 相機即時計算杯內填充比例
├── manipulation/             # MoveIt 機械手臂回正與安全放置模組
│   ├── README.md             # 手臂控制與 MoveIt 測試說明書
│   └── recover_and_place.py  # 倒料結束後將第 6 軸轉正、放回桌面並安全撤離
└── vla-framework/            # ACT / VLA 策略推論框架
    └── README.md             # 資料收集、模型訓練與 deploy.launch.py 部署指南
```

### 1.2 協作與文件規範

1. **Branch 與資料夾的觀念區分**：在電腦硬碟中永遠只有同一個 `robotics-final-project` 資料夾。Branch（分支，如 `main`、`feature/voice`）是平行開發的版本狀態，切換分支時整個資料夾的檔案內容會隨之切換；子資料夾（如 `voice/`、`navigation/`、`manipulation/`）則是為了讓不同組員分開修改不同檔案、避免合併衝突而規劃的模組空間。
2. **總手冊統一維護**：最外層的 `README.md` 僅在 `main` 分支維護，記錄主程式操作方式、全組共用的環境建置、金鑰設定與 Git 協作規範。
3. **子模組獨立說明**：各子系統（如 `voice/`、`manipulation/`）的硬體裝置參數、單獨測試與除錯方式，請寫在各自資料夾底下的 `README.md`。
4. **禁止上傳暫存檔**：測試產生的音訊檔（`.mp3`、`.wav`）、錄影檔或大型模型權重嚴禁上傳至 GitHub。

---

## 2. 系統整合主程式 (`run_final_project.py`) 使用手冊

`run_final_project.py` 是整個專題的**任務總指揮（狀態機）**，執行後會自動串接各組員的獨立程式，在每個階段自動切換控制權並印出即時進度，讓 MIRA 從接收語音指令開始，一路自動完成導航、倒料、收杯、送杯與語音回報。

### 2.1 主程式運作流程總覽（共 7 階段）

```text
[階段 0] 系統連線檢查 (Preflight Check)
   │     確認底層手臂 (/arm)、MoveIt 與頻道設定正常，且無殘留程式搶佔控制權
   ▼
[階段 1] 語音辨識與雙語追問 (voice/voice_interaction.py)
   │     詢問使用者需求，解析出目標物品與填充比例 (寫入 voice/command.json)
   ▼
[階段 2] 導航前往工作桌 (navigation/nav_to_goal.py -> pickup_station)
   │     導航至桌子準備點，並低速直線靠近 0.40 m 就定位
   ▼
[階段 3] 抓杯倒料 + 視覺液位監控 (STAGE1_ACT + fill_level_estimation/main.py)
   │     啟動階段一 ACT 抓取並倒料；一旦液位達標 (/pour_done 或 STOP_POURING)，
   │     立刻發布 /pause_policy = True 並關閉 ACT，讓手臂凍結在當前位置
   ▼
[階段 4] 手臂回正與安全放杯 (MoveIt recover_and_place.py 或 STAGE2_ACT)
   │     將傾斜的手腕轉正，把容器放回桌上固定點並安全撤回待機姿勢
   ▼
[階段 5] 夾取裝好飲料的杯子 (STAGE3_ACT)
   │     啟動階段三 ACT 夾起倒好的杯子並擺好遞送姿勢，完成後發布 /return_navigation = True
   ▼
[階段 6] 導航返回使用者位置 (navigation/nav_to_goal.py -> handover_zone)
   │     帶着杯子導航回到使用者前方，抵達後發布 /handover_start = True
   ▼
[階段 7] 遞杯給使用者 + 語音播報完成 (STAGE4_ACT + TTS)
         啟動階段四 ACT 將杯子遞給使用者，完成後關閉 ACT 並播放「任務已完成，請慢用」
```

### 2.2 上機啟動標準步驟（Demo / 測試必看）

整個系統分為**「Docker 容器內的底層常駐服務」**與**「MIRA 主機上的整合主程式」**兩部分，請依序啟動（兩邊皆使用預設 **`ROS_DOMAIN_ID=0`**）：

#### 步驟一：在 `isaac-ros` Docker 容器內啟動底層服務（需開 2 個終端機分頁）

1. **容器分頁 1 — 啟動底盤、相機、手臂驅動、SLAM 感知與 Nav2 導航**：
   ```bash
   docker exec -it isaac-ros bash
   source /home/admin/ws/install/setup.bash
   ros2 launch ~/robotics-final-project/navigation/final_project.launch.py
   ```
   > **重要檢查**：啟動後請確認終端機沒有出現 `can_piper is loss` 錯誤。若有其他分頁開著 Quest 3S 遙操作（`/teleop_control` 或 `/ik`），**務必先關掉**，否則會跟主程式搶手臂控制權。

2. **容器分頁 2 — 在背景啟動 MoveIt 手臂路徑規劃服務**（不開第二個 RViz 視窗，節省 GPU 資源）：
   ```bash
   docker exec -it isaac-ros bash
   source /home/admin/ws/install/setup.bash
   ros2 launch mobile_manipulator_moveit_config moveit.launch.py visualize:=false
   ```

#### 步驟二：在 MIRA 主機啟動整合主程式 (`run_final_project.py`)

1. 打開 MIRA 主機終端機，進入專案目錄與 Pixi 環境，設定 OpenAI 金鑰後即可執行：

```bash
cd ~/robotics-final-project
pixi shell
export OPENAI_API_KEY="sk-proj-貼上你的合法API金鑰"

# 方式 A：【推薦測試用】單步確認模式（每完成一個階段會暫停，按 Enter 才執行下一階段）
python run_final_project.py --step-by-step

# 方式 B：【正式 Demo 用】全自動連續執行（從語音詢問一路跑到任務完成）
python run_final_project.py
```
#### 命令列參數說明（CLI Flags）

| 指令參數 | 說明 | 適用時機 |
| :--- | :--- | :--- |
| `python run_final_project.py` | **全自動模式**：所有階段依序自動執行不暫停。 | 正式 Demo 展示 |
| `--step-by-step` | **單步確認模式**：每個階段開始前會在終端機暫停並提示下一步動作，確認環境安全後按 `Enter` 才繼續。 | 整合測試、分段驗收 |
| `--skip-voice` | **跳過語音收音**：不開啟麥克風，直接沿用上一次寫入 `voice/command.json` 的物品與份量設定（可搭配 `--step-by-step` 一起使用）。 | 環境嘈雜或純測導航與手臂動作時 |
2. 打開 proart，啟動四個模型（一個程序內依序切換，模型一次全部載入）：

   ```bash
   ros2 launch deploy deploy_switch.launch.py \
   model:=advanced-control/act_piper_pour_rice_pour       repo:=advanced-control/piper_pour_rice_pour \
   model2:=advanced-control/act_piper_pour_rice_return    repo2:=advanced-control/piper_pour_rice_return \
   model3:=advanced-control/act_piper_pick_sinkcup_1208   repo3:=advanced-control/piper_pick_sinkcup_1208 \
   model4:=advanced-control/act_piper_give_cup_different_env      repo4:=advanced-control/piper_give_cup_merged_living_room \
   standby_pose:="-0.26,2.02,-0.43,-0.02,-0.94,-0.07" standby_tol:=0.05 \
   handover_pose:="0,0,0,0,0,0" handover_tol:=0.05 handover_wait:=3.0
   ```

看到下面這行代表載入完成，此時**手臂暫停中**，收到/pause_policy=false才會開始動作：

   ```
   deploy_switch ready with 4 model(s) [...], PAUSED. Press left grip to start.
   ```

#### 參數說明

| 參數 | 說明 |
|---|---|
| `model` / `repo` ... `model4` / `repo4` | 依序為 倒米、回正、夾水槽杯、遞杯。`model` 是訓練好的模型，`repo` 是**該模型訓練時用的資料集**（用來讀正規化統計值，不是模型名稱，填錯會出現 404 或動作偏掉） |
| `standby_pose` | 回正模型結束的待機姿勢（前 6 軸，rad）。手臂到達後才會切到夾杯模型 |
| `standby_tol` | 判定到達待機姿勢的最大關節誤差（rad），預設 0.05 |
| `handover_pose` | 夾杯模型結束、遞杯模型開始的姿勢（前 6 軸，rad） |
| `handover_tol` | 判定到達遞杯起始姿勢的最大關節誤差（rad），預設 0.05 |
| `handover_wait` | 到達遞杯起始姿勢後，等待幾秒再發布 `/return_navigation`，預設 3.0 |
| `blend_steps`（選用） | 切換模型後，從目前關節平滑過渡到模型輸出所用的步數，越大越平順，預設 25 |
| `n_action_steps`（選用） | 每次預測的動作塊執行幾步後重新看影像，越小越會邊看邊修正，預設用模型自己的值 |

#### 模型切換流程

| 切換 | 觸發條件 |
|---|---|
| 倒米 → 回正 | 收到 `/pour_done = True`（由視覺液位估測發布） |
| 回正 → 夾水槽杯 | `/pour_done` 已觸發，且手臂到達 `standby_pose` |
| 夾水槽杯 → 暫停 | 手臂到達 `handover_pose`：自動暫停，等 `handover_wait` 秒後發布 `/return_navigation = True`，導航回使用者位置 |
| 暫停 → 遞杯 | 導航抵達並看到人，收到 `/handover_start = True` 後自動繼續 |

#### 常見問題

- **一直顯示 `Waiting for data... missing: ...`**：後面列出的就是還沒收到資料的項目（`joint_state` 或某個相機），先確認該 topic 有在發布。
- **`FileNotFoundError ... meta/info.json` 或 HF 404**：`repo` 填成模型名稱或資料集不存在，請填訓練用的資料集名稱，且本機要有（`~/.cache/huggingface/lerobot/<repo>/`）。
- **一直停在 `waiting for standby pose`**：手臂停在待機姿勢附近但沒進公差內，可適度調大 `standby_tol`。
- **切換時動作卡頓**：調大 `blend_steps`（例如 45）。

---

### 2.3 主程式內部可調整參數一覽 (`CONFIG` 區塊)

組員不需要看懂整支程式的邏輯，只要打開 `run_final_project.py` 最上方的 **`CONFIG = { ... }`** 字典，就能調整所有模型權重、模式切換與判定門檻：

#### 1. 階段二模式切換與 4 個 ACT 模型設定

| 參數名稱 | 可填數值 / 格式 | 功能說明 |
| :--- | :--- | :--- |
| `STAGE2_MODE` | `"moveit"` 或 `"act"` | 決定**倒完料後的放杯動作**要用哪種方法：<br>• `"moveit"`：呼叫 `manipulation/recover_and_place.py` 用固定軌跡回正放杯（預設、最穩定）。<br>• `"act"`：呼叫下方 `STAGE2_ACT` 模型執行回正放杯。 |
| `STAGE1_ACT` | `model` / `repo` / `default_task` | **階段一 ACT**：負責在工作桌前抓取容器並執行倒料。 |
| `STAGE2_ACT` | `model` / `repo` / `default_task` | **階段二 ACT**：負責將倒完料的容器轉正並放回桌上（僅在 `STAGE2_MODE="act"` 時啟用）。 |
| `STAGE3_ACT` | `model` / `repo` / `default_task` | **階段三 ACT**：負責從桌上夾起裝好飲料的杯子，準備帶給使用者。 |
| `STAGE4_ACT` | `model` / `repo` / `default_task` | **階段四 ACT**：負責在抵達使用者面前後，將杯子伸出遞給使用者。 |

> **如何修改 ACT 模型？** 只要把各階段裡面的 `"model"` 改成 HuggingFace Repo ID 或本機 Checkpoint 資料夾路徑，`"repo"` 改成對應的資料集名稱即可（格式與 `vla-framework/README.md` 相同）。

#### 2. 導航站點與靠近距離設定（對應 `navigation/waypoints.yaml`）

| 參數名稱 | 預設值 | 功能說明 |
| :--- | :--- | :--- |
| `PICKUP_WAYPOINT` | `"pickup_station"` | 工作桌在 `waypoints.yaml` 中的站點名稱。 |
| `PICKUP_APPROACH_DIST` | `0.40` (公尺) | 抵達桌子準備點後，低速直線往前靠近桌面的距離。 |
| `HANDOVER_WAYPOINT` | `"handover_zone"` | 使用者遞送點在 `waypoints.yaml` 中的站點名稱。 |
| `HANDOVER_APPROACH_DIST` | `0.00` (公尺) | 抵達使用者點後的額外前衝距離（預設 `0.0` 避免撞到使用者）。 |

#### 3. 階段二、三、四 ACT 的自動結束判定門檻

主程式會即時監聽 `/piper_joint_states`，當滿足以下條件時自動停止當前 ACT 並進入下一階段：

| 參數名稱 | 預設值 | 功能說明 |
| :--- | :--- | :--- |
| `GRIPPER_OPEN_THRESH` | `0.025` (公尺) | 夾爪寬度 (`piper_joint7`) **大於**此值時，判定為「已放開杯子」（用於階段二放杯與階段四使用者接走杯子）。 |
| `GRIPPER_HOLD_THRESH` | `0.028` (公尺) | 夾爪寬度 (`piper_joint7`) **小於**此值時，判定為「已握住杯子」（用於階段三夾取杯子）。 |
| `STILL_DELTA_THRESH` | `0.015` (弧度) | 連續取樣之間 6 軸最大角度變化量**小於**此值持續 `0.8`～`1.5` 秒時，判定手臂已抵達終點並停穩。 |

### 2.4 主程式常見錯誤與快速排除

* **錯誤 1：`[錯誤] 偵測不到機械手臂底層驅動 (/arm)！`**
  * **原因**：容器內的 `final_project.launch.py` 尚未啟動、手臂電源未開，或 `final_project.launch.py` 中 `arm_controller_type="trajectory"` 參數把 `/piper_joint_cmd` 關掉了。
  * **解決**：確認手臂電源與急停開關已旋開，並在容器內執行 `ros2 topic info /piper_joint_cmd` 確認 `Subscription count: 1`（若為 `0`，請移除 `final_project.launch.py` 中的 `arm_controller_type="trajectory"`）。
* **錯誤 2：`[警告] 目前有其他節點正在發布 /piper_joint_cmd`**
  * **原因**：Quest 3S 遙操作（`/teleop_control`、`/ik`）或上一次測試殘留的 `deploy` 節點沒有關閉。
  * **解決**：在容器內執行 `pkill -INT -f "teleop" && pkill -INT -f "ik"`，或在主機執行 `pkill -INT -f "deploy"`，直到 `ros2 topic info /piper_joint_cmd` 的 `Publisher count` 變為 `0`。
* **錯誤 3：`[錯誤] STAGE2_MODE 設為 'moveit'，但偵測不到 MoveIt 規劃服務！`**
  * **原因**：容器分頁 2 的 `moveit.launch.py` 尚未啟動。
  * **解決**：在 `isaac-ros` 容器內執行 `ros2 launch mobile_manipulator_moveit_config moveit.launch.py visualize:=false`。
* **緊急中斷方式**：任何時候只要按下 **`Ctrl + C`**（或拍下 MIRA 機身上的紅色實體急停按鈕），主程式會立刻發布 `/pause_policy = True` 並安全關閉所有正在執行的 ACT 與視覺子程序。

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
- 在 Python 程式中匯入 `openai-whisper` 時，模組名稱為 `whisper`。
- 若 MIRA 上顯示 `CUDA 可用: False`，代表抓到了純 CPU 版 PyTorch，請參考學長工作目錄（`~/Shaun/pixi.toml`）中的 Jetson Thor CUDA 設定區段進行修正。

---

## 4. 環境準備與 OpenAI API 金鑰設定

執行語音辨識或 LLM 解析相關程式前，必須先在當前終端機設定 `OPENAI_API_KEY` 環境變數。**嚴禁將金鑰直接寫死在 `.py` 程式碼或 `.md` 文件中上傳至 GitHub，否則金鑰會被自動停用。**

> 單純打 export（Linux）或 $env:（Windows）只對「當下這一個終端機視窗」有效；只要關掉視窗、或另外開一個新的分頁，金鑰就會消失，必須重新輸入。

### 4.1 在實驗室 Linux 主機（MIRA）設定

```bash
# 設定金鑰（注意等號前後不可有空格）
export OPENAI_API_KEY="sk-proj-貼上你的合法API金鑰"

# 驗證金鑰是否已成功寫入當前終端機（確認結尾字元正確）
echo $OPENAI_API_KEY
```

### 4.2 在個人 Windows 筆電設定（PowerShell）

```powershell
# 設定金鑰（PowerShell 專用語法）
$env:OPENAI_API_KEY="sk-proj-合法API金鑰"

# 驗證金鑰是否已成功寫入當前視窗
echo $env:OPENAI_API_KEY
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
- **原因**：`git pull` 只會把雲端紀錄抓進隱藏資料庫，並更新「你目前所在分支（例如 `main`）」的檔案，不會自動幫你切換分支。
- **解決方式**：先執行 `git fetch origin` 取得新分支資訊，再執行 `git switch <組員的分支名稱>` 切換過去，檔案就會出現。

### 問題 2：不小心把測試用的 `.mp3` 或 `.wav` 執行了 `git add`，刪掉檔案後 `git status` 同時顯示綠色 `new file` 與紅色 `deleted`
- **原因**：在刪除檔案前就已經將它加入暫存區（Staging Area），直接 `commit` 仍會把舊檔推上 GitHub。
- **解決方式**：使用 `--staged` 參數將該檔案退回未加入狀態：
  ```bash
  git restore --staged voice/mira_reply.mp3 voice/mira_reply.wav
  git status
  ```

### 問題 3：不同分支都改到了最外層 `README.md`，導致合併衝突
- **原因**：`main` 與功能分支同時修改了同一份根目錄說明書。
- **解決方式**：先在 `main` 分支整合並推送最終版 `README.md`，接著切換到功能分支，直接用 `main` 的版本覆蓋過去：
  ```bash
  git switch feature/voice
  git pull
  git checkout main -- README.md
  git add README.md
  git commit -m "同步 main 分支的統一版 README"
  git push
  ```

### 問題 4：在 MIRA 上執行 `pixi install` 時出現不支援 `linux-aarch64` 平台錯誤
- **原因**：組員在 Windows 電腦修改 `pixi.toml` 時，覆蓋或遺漏了 `platforms` 欄位中的 `"linux-aarch64"`。
- **解決方式**：打開 `pixi.toml`，確認 `[workspace]` 或 `[project]` 區塊中包含所有團隊平台：
  ```toml
  platforms = ["linux-aarch64", "linux-64", "win-64"]
  ```

### 問題 5：執行語音程式時出現 `Error code: 401 - Incorrect API key provided`
- **原因**：當前終端機未設定金鑰，或 MIRA 系統環境變數中殘留了已失效的舊金鑰（例如結尾為 `QUMA` 的廢棄金鑰）。
- **解決方式**：
  1. 在當前終端機重新執行 `export OPENAI_API_KEY="你的新金鑰"`（Windows 為 `$env:OPENAI_API_KEY="你的新金鑰"`）。
  2. 若每次在 MIRA 開新終端機都會變回舊金鑰，請檢查啟動設定檔是否被寫死舊值：
     ```bash
     grep "OPENAI" ~/.bashrc ~/.zshrc
     ```
     若查出有舊的 `export OPENAI_API_KEY=...` 行，請用編輯器將其刪除。

### 問題 6：執行時出現 `command not found`（如 `edge-tts` 或 `ffmpeg` 找不到）
- **原因**：忘記先執行 `pixi shell` 進入獨立環境，或當前分支尚未安裝該套件。
- **解決方式**：確認終端機提示字元前方有 `(robotics-final-project)`，若無請先執行 `pixi shell`（Windows 請執行 `pixi shell -e win`），並執行 `pixi install`（Windows 加上 `-e win`）補齊套件。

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