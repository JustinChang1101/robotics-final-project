# Voice 語音互動模組操作手冊

本模組負責接收使用者的語音或文字指令，透過 OpenAI API 進行語音轉文字（Whisper）與意圖解析（LLM），萃取目標「顆粒狀物品」與「填充份量」並輸出結構化 JSON 檔案（`command.json`）。若指令缺漏或不合法，MIRA 會自動以相同的語言透過機身喇叭追問澄清，直到確認完整指令後才結束迴圈，交由下游的 ROS 2 狀態機或 VLA 控制器執行實體動作（本模組本身不直接輸出馬達控制指令）。

---

## 1. 檔案架構與功能說明

```text
voice/
├── README.md             # [本檔案] 語音模組專屬說明書
├── voice_to_vla_json.py  # 核心解析腳本：負責錄音、轉錄、LLM 驗證並輸出 command.json
├── voice_interaction.py  # 雙語互動主迴圈：負責語音打招呼、讀取 JSON、喇叭追問與最終確認
└── command.json          # 輸出給下游 VLA / ROS 2 控制器的標準指令介面
```

運作流程說明：
1. 啟動 `voice_interaction.py` 後，MIRA 會先透過喇叭打招呼詢問需求。
2. 程式自動呼叫 `voice_to_vla_json.py` 進行 5 秒錄音並解析成 `command.json`。
3. 程式讀取 `command.json` 的 `status` 欄位與 `transcript` 語言：
   - 若為 `needs_clarification`（物品不符規定或缺少份量），MIRA 會自動切換成與使用者相同的語言，唸出 `clarification` 裡的追問句，停頓 0.5 秒避免收到自己喇叭的尾音後，重新開啟麥克風錄音。
   - 若為 `extracted`（物品與份量皆合法），MIRA 會以相同語言複誦確認內容並結束互動迴圈。

---

## 2. 語意解析規則與 JSON 格式規範

### 2.1 嚴格雙語同步規則
系統會自動偵測使用者語音逐字稿（`transcript`）的主要語言：
- **講英文**：`item`、`amount` 與 `clarification` 皆輸出純英文，MIRA 喇叭會自動切換美式英文女聲（`en-US-AriaNeural`）回覆。
- **講中文**：`item`、`amount` 與 `clarification` 皆輸出繁體中文，MIRA 喇叭會自動切換台灣中文女聲（`zh-TW-HsiaoChenNeural`）回覆。

### 2.2 合法物品與份量映射表

1. **合法物品（`item`）**：僅接受可傾倒的固態小顆粒物品（例如紅豆、綠豆、黃豆、米粒、玉米粒、巧克力豆、巧克力球、小顆粒糖果、小顆粒棉花糖；英文如 `red beans`、`chocolate beans`、`rice grains` 等）。液體（如水）、粉末、整顆水果或大塊食物會被判定不合法並觸發追問。
2. **合法份量（`amount` 與 `amount_ratio`）**：數值範圍為 `0.1` 至 `1.0`（間隔 `0.1`），支援以下兩種表達方式：
   - **幾分滿 / 百分比**：例如「一分滿 / 10% full」(`0.1`)、「半滿 / 五分滿 / half full」(`0.5`)、「七分滿」(`0.7`)、「八分滿 / 80% full」(`0.8`)、「全滿 / 十分滿 / completely full」(`1.0`)。
   - **標準三等級份量**：
     - 小份：`small portion` / `a little` / `小份` / `少許` -> `0.3`
     - 中份：`medium portion` / `some` / `中份` / `一半` -> `0.5`
     - 大份：`large portion` / `a lot` / `大份` / `多一點` -> `0.8`

### 2.3 JSON 輸出範例

**情況 A：指令完整（`status` 為 `"extracted"`）**

中文指令範例（例如說：「MIRA，幫我拿七分滿的紅豆」）：
```json
{
  "schema_version": "1.0",
  "source": "voice",
  "transcript": "幫我拿七分滿的紅豆",
  "status": "extracted",
  "item": "紅豆",
  "amount": "七分滿",
  "amount_ratio": 0.7,
  "clarification": ""
}
```

英文指令範例（例如說："Bring me a small portion of chocolate beans."）：
```json
{
  "schema_version": "1.0",
  "source": "voice",
  "transcript": "Bring me a small portion of chocolate beans.",
  "status": "extracted",
  "item": "chocolate beans",
  "amount": "a small portion",
  "amount_ratio": 0.3,
  "clarification": ""
}
```

**情況 B：資訊缺漏或不合法（`status` 為 `"needs_clarification"`）**
```json
{
  "schema_version": "1.0",
  "source": "voice",
  "transcript": "幫我拿全滿的水過來",
  "status": "needs_clarification",
  "item": null,
  "amount": "全滿",
  "amount_ratio": 1.0,
  "clarification": "請提供顆粒狀的物品，例如紅豆、綠豆、巧克力球或棉花糖。"
}
```

---

## 3. 環境建置與 OpenAI API 金鑰設定

執行任何語音腳本前，必須先啟動對應平台的 Pixi 環境並設定 `OPENAI_API_KEY`。**嚴禁將金鑰直接寫死在 `.py` 程式碼或 `.md` 文件中上傳至 GitHub，否則金鑰會被系統自動停用。**

### 3.1 在實驗室 MIRA / Linux 主機設定（Bash）

MIRA 使用預設環境（`-e default`，可直接省略參數）：

```bash
# 1. 進入專案根目錄並啟動 Pixi 環境
cd ~/robotics-final-project
pixi install
pixi shell

# 2. 設定 OpenAI API Key (僅在當前終端機視窗有效，關閉視窗需重打，等號前後不可有空格）
export OPENAI_API_KEY="sk-proj-貼上你的合法API金鑰"

# 3. 驗證金鑰是否設定成功（確認結尾字元正確）
echo $OPENAI_API_KEY
```

### 3.2 在個人 Windows 筆電設定（PowerShell）

Windows 筆電無機器人底層驅動，必須指定 `-e voice-test` 環境：

```powershell
# 1. 進入專案根目錄並啟動 Windows 專用 Pixi 環境
cd <你的專案路徑>\robotics-final-project
pixi install -e voice-test
pixi shell -e voice-test

# 2. 設定 OpenAI API Key (僅在當前 PowerShell 視窗有效)
$env:OPENAI_API_KEY="sk-proj-貼上你的合法API金鑰"

# 3. 驗證金鑰是否設定成功
echo $env:OPENAI_API_KEY
```

---

## 4. 硬體音訊裝置檢查與測試

### 4.1 查詢麥克風裝置編號（Linux 與 Windows 通用）

先進入 `voice` 資料夾，列出系統抓到的所有音訊輸入裝置 ID：

```bash
cd voice
python voice_to_vla_json.py --list-device
```

- **MIRA (Jetson Thor)**：無線麥克風接收器的裝置編號通常為 `36`（使用時需加上 `--device 36`）。
- **Windows 筆電**：從列表中找到內建或外接麥克風對應的數字編號，代入 `--device <your_id>`。

### 4.2 測試喇叭發聲

#### A. 在 MIRA / Linux 環境測試（PipeWire + `paplay`）

Jetson Thor 由 PipeWire 管理音效輸出，MIRA 機身黑色喇叭接在主機板 3.5mm 類比音源孔（`analog-stereo`）：

```bash
# 1. 確認系統已抓到喇叭裝置（應顯示 alsa_output.platform-sound.analog-stereo）
pactl list short sinks

# 2. 播放 Ubuntu 內建測試語音，確認喇叭電源與實體音量旋鈕正常
paplay /usr/share/sounds/alsa/Front_Center.wav

# 3. 測試中文語音合成與播放（先轉檔成 WAV 再交給 paplay 播放）
edge-tts --voice zh-TW-HsiaoChenNeural --text "你好，我是MIRA，喇叭測試成功。" --write-media test_zh.mp3
ffmpeg -y -loglevel quiet -i test_zh.mp3 test_zh.wav
paplay test_zh.wav

# 4. 測試英文語音合成與播放
edge-tts --voice en-US-AriaNeural --text "Hello, I am MIRA. Speaker test succeeded." --write-media test_en.mp3
ffmpeg -y -loglevel quiet -i test_en.mp3 test_en.wav
paplay test_en.wav
```

#### B. 在 Windows 環境測試（PowerShell + `ffplay`）

Windows 環境可直接使用 `ffmpeg` 內附的 `ffplay` 播放 MP3，不需轉檔為 WAV：

```powershell
# 1. 測試中文語音
edge-tts --voice zh-TW-HsiaoChenNeural --text "你好，我是MIRA，喇叭測試成功。" --write-media test_zh.mp3
ffplay -nodisp -autoexit test_zh.mp3

# 2. 測試英文語音
edge-tts --voice en-US-AriaNeural --text "Hello, I am MIRA. Speaker test succeeded." --write-media test_en.mp3
ffplay -nodisp -autoexit test_en.mp3
```

---

## 5. 執行指令教學

本模組為獨立的 Python 腳本，**不需要使用 `ros2 run` 編譯或啟動**，直接在 `voice/` 資料夾內執行即可。

### 5.1 模式一：純文字快速測試（不需麥克風）

適合用來快速測試 LLM 的 JSON 萃取邏輯與雙語追問句子是否正確：

```bash
# Linux (Bash):
python voice_to_vla_json.py --text "幫我拿半杯紅豆" --output command.json && cat command.json

# Windows (PowerShell，注意多行換行符號為反引號 `):
python voice_to_vla_json.py `
    --text "Bring me a small portion of chocolate beans." `
    --output command.json
Get-Content command.json
```

### 5.2 模式二：單次語音錄音轉 JSON

```bash
# Linux / MIRA (Bash，指定無線麥克風 device 36，錄音 5 秒):
python voice_to_vla_json.py --seconds 5 --device 36 --output command.json && cat command.json

# Windows (PowerShell，將 <your_id> 替換為步驟 4.1 查到的麥克風編號):
python voice_to_vla_json.py `
    --seconds 5 `
    --device <your_id> `
    --output command.json
Get-Content command.json
```

### 5.3 模式三：完整雙語語音互動主迴圈（Demo 正式模式）

啟動後 MIRA 會自動開口打招呼、錄音、判斷語言並進行語音確認或追問：

```bash
python voice_interaction.py
```

跨平台執行提醒：
- `voice_interaction.py` 預設針對 MIRA 硬體撰寫（內部呼叫 `--device 36` 並使用 `paplay` 播放）。
- 若組員要在個人 Windows 筆電上測試此迴圈腳本，請暫時將 `voice_interaction.py` 內的 `"36"` 改為自己筆電的麥克風 ID，並將播放指令改為 `ffplay -nodisp -autoexit`（測試完畢要推上 GitHub 前請記得改回 MIRA 的設定）。

---

## 6. 常見問題排解與上傳前清理

### 問題 1：執行時出現 `Error code: 401 - Incorrect API key provided`
- **原因**：當前終端機未設定金鑰，或 MIRA 系統環境變數中殘留了已失效的舊金鑰（例如結尾為 `QUMA` 的廢棄金鑰）。
- **解決方式**：在當前終端機重新執行 `export OPENAI_API_KEY="你的新金鑰"`（Windows 為 `$env:OPENAI_API_KEY="你的新金鑰"`）。

### 問題 2：在 MIRA 上測試喇叭時出現 `Device or resource busy` 或 `Unknown PCM pulse`
- **原因**：Ubuntu 桌面的 PipeWire 音效系統已佔用底層 ALSA 硬體，且 Pixi 環境內的 `speaker-test` 無法直接存取外部的 `pulse` 虛擬通道。
- **解決方式**：不要使用 `speaker-test`，一律改用系統原生的 `paplay` 指令播放 `.wav` 檔案。

### 問題 3：執行時出現 `command not found`（如 `edge-tts` 或 `ffmpeg` 找不到）
- **原因**：忘記先執行 `pixi shell` 進入獨立環境，或當前分支尚未同步最新套件。
- **解決方式**：確認提示字元前方有 `(robotics-final-project)`，再執行 `pixi install`（Windows 加上 `-e voice-test`）。

### 問題 4：收工準備 `git push` 前，如何清理測試音訊檔
- **注意事項**：測試過程中產生的 `.mp3` 與 `.wav` 暫存檔不可上傳至 GitHub。上傳前請先執行清理指令：
  ```bash
  # Linux (Bash):
  rm -f ~/robotics-final-project/voice/*.mp3 ~/robotics-final-project/voice/*.wav

  # Windows (PowerShell):
  Remove-Item <你的專案路徑>\robotics-final-project\voice\*.mp3, <你的專案路徑>\robotics-final-project\voice\*.wav -ErrorAction SilentlyContinue
  ```
- 若不小心在刪除前就執行了 `git add`，導致 `git status` 出現紅色的 `deleted`，請執行 `git restore --staged voice/*.mp3 voice/*.wav` 將其移出暫存區後再 `commit`。