# Robotics Final Project - Voice-Guided Granular Portioning and Delivery

本專案整合語音辨識與意圖解析 (Voice-to-JSON)、自主導航 (Navigation) 與機械手臂操作 (ACT Manipulation)，部署於尖端控制實驗室 (Advanced Control Laboratory, ACL) MIRA 移動操作機器人平台。

---

## 1. 專案目錄結構與文件分工規範

### 1.1 目錄結構

```text
robotics-final-project/
├── README.md                 # [本檔案] 全組共用總手冊，僅在 main 分支統一維護
├── pixi.toml                 # 全組共用的套件設定檔
├── pixi.lock                 # 套件版本鎖定檔
├── voice/                    # 語音輸入與雙語互動模組 (feature/voice)
│   ├── README.md             # 語音模組專屬說明書（含麥克風與喇叭測試）
│   ├── voice_to_vla_json.py  # 錄音、轉錄與 JSON 意圖解析腳本
│   └── voice_interaction.py  # 雙語語音回饋與追問確認主迴圈
├── navigation/               # 導航模組 (預留)
└── manipulation/             # 手臂控制與 ACT 模型模組 (預留)
```

### 1.2 協作與文件規範

1. **Branch 與資料夾的觀念區分**：在電腦硬碟中永遠只有同一個 `robotics-final-project` 資料夾。Branch（分支，如 `main`、`feature/voice`）是平行開發的版本狀態，切換分支時整個資料夾的檔案內容會隨之切換；子資料夾（如 `voice/`、`navigation/`）則是為了讓不同組員分開修改不同檔案、避免合併衝突而規劃的模組空間。
2. **總手冊統一維護**：最外層的 `README.md` 僅在 `main` 分支維護，記錄全組共用的環境建置、金鑰設定與 Git 協作規範。
3. **子模組獨立說明**：各子系統（如 `voice/`）的硬體裝置參數、語音測試與啟動方式，請寫在各自資料夾底下的 `README.md`（例如 `voice/README.md`）。
4. **禁止上傳暫存檔**：測試產生的音訊檔（`.mp3`、`.wav`）、錄影檔或大型模型權重嚴禁上傳至 GitHub。

---

## 2. Pixi 套件環境建置與驗證

本專案使用 Pixi 管理所有 Python 與系統相依套件，不需手動建立 Conda 或 venv，也不需使用 `sudo` 更改機器人系統環境。

### 2.1 在實驗室 Linux 主機（MIRA）安裝與啟動

打開 Bash 終端機，進入專案根目錄後執行：

```bash
cd ~/robotics-final-project
pixi install
pixi shell
```

進入環境後，終端機提示字元最前方會出現 `(robotics-final-project)`。若不進入 `pixi shell`，也可以直接用 `pixi run python <檔名.py>` 執行單一程式。

### 2.2 在個人 Windows 筆電安裝與啟動

打開 PowerShell，進入專案根目錄後執行（Windows 筆電無機器人底層驅動，需指定 `-e win` 環境）：

```powershell
cd <你的專案路徑>\robotics-final-project
pixi install -e win
pixi shell -e win
```

### 2.3 補裝新套件與驗證環境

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

## 3. 環境準備與 OpenAI API 金鑰設定

執行語音辨識或 LLM 解析相關程式前，必須先在當前終端機設定 `OPENAI_API_KEY` 環境變數。**嚴禁將金鑰直接寫死在 `.py` 程式碼或 `.md` 文件中上傳至 GitHub，否則金鑰會被自動停用。**

> 單純打 export（Linux）或 $env:（Windows）只對「當下這一個終端機視窗」有效；只要關掉視窗、或另外開一個新的分頁，金鑰就會消失，必須重新輸入。

### 3.1 在實驗室 Linux 主機（MIRA）設定

```bash
# 設定金鑰（注意等號前後不可有空格）
export OPENAI_API_KEY="sk-proj-貼上你的合法API金鑰"

# 驗證金鑰是否已成功寫入當前終端機（確認結尾字元正確）
echo $OPENAI_API_KEY
```

### 3.2 在個人 Windows 筆電設定（PowerShell）

```powershell
# 設定金鑰（PowerShell 專用語法）
$env:OPENAI_API_KEY="sk-proj-合法API金鑰"

# 驗證金鑰是否已成功寫入當前視窗
echo $env:OPENAI_API_KEY
```

---

## 4. Git 團隊協作標準流程

在實驗室共用 MIRA 主機時，多位組員會輪流登入同一個 `robot` 帳號操作。每次開工前務必先確認當前分支與檔案狀態。

### 4.1 每日開工前標準流程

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

### 4.2 每日收工上傳標準流程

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

## 5. 常見 Git 與 Pixi 問題排解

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

## 6. GitHub Pull Request 合併（Merge）與後續開發規範

當功能分支（如 `feature/voice`）測試完成並準備併入 `main` 時，請在 GitHub 網頁發起 Pull Request，並依照以下規範操作。

### 6.1 Pull Request 三種合併方式選擇

點擊綠色 `Merge pull request` 按鈕時，統一使用預設的 **Create a merge commit**：

1. **Create a merge commit（預設推薦）**：完整保留功能分支的所有修改紀錄，並在 `main` 產生一個合併節點。支援合併後繼續沿用原分支進行下一階段開發。
2. **Squash and merge**：將所有修改紀錄壓縮成單一紀錄併入 `main`。因會改寫歷史紀錄，採用此方式後必須刪除原分支，不可繼續沿用。
3. **Rebase and merge**：將修改紀錄重新接在 `main` 尾端成單一直線。同樣會改寫紀錄編號，不建議在共用分支上使用。

### 6.2 合併後繼續沿用同一個分支開發（推薦流程）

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
