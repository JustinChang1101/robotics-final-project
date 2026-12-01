# Pose 人體骨架辨識與遞交高度模組操作手冊

本模組負責在 MIRA 導航抵達使用者面前準備遞交物品時，透過攝影機畫面進行即時人體骨架偵測（Pose Estimation），判斷接收者目前為「站立（`standing`）」或「坐姿（`sitting`）」，並輸出對應的目標遞交高度（`Handover Z`），供下游機械手臂控制器（AgileX Piper）規劃安全的遞交點位。

---

## 1. 檔案架構與功能說明

```text
pose/
├── README.md             # [本檔案] 骨架辨識與遞交高度模組說明書
└── posture_detector.py   # 即時攝影機骨架偵測、站／坐姿態分類與遞交高度計算腳本
```

> **模型權重檔說明**：首次執行 `posture_detector.py` 時，程式會自動下載輕量權重檔 `yolo26n-pose.pt`。該檔案已由專案根目錄的 `.gitignore`（`*.pt`）排除，**嚴禁手動強制上傳至 GitHub**。

運作流程說明：
1. 開啟攝影機串流後，使用 **Ultralytics YOLO26-Pose（`yolo26n-pose.pt`）** 即時萃取畫面中人體的 17 個 COCO 骨架關鍵點。
2. 擷取信心度最高的第一位使用者，依據上半身與大腿的垂直比例判斷當前姿態為 `standing` 或 `sitting`。
3. 透過 10 幀滑動視窗多數決（Majority Vote）過濾單幀雜訊，避免人員微動造成高度指令閃爍。
4. 依據穩定後的姿態狀態映射對應的遞交高度（第一階段預設高度：`standing` 為 `1.10 m`、`sitting` 為 `0.75 m`），並即時疊加骨架與狀態資訊於監控視窗。

---

## 2. 姿態判斷邏輯與高度映射規格

### 2.1 COCO 關鍵點使用索引
本模組採用 YOLO26-Pose 輸出的 17 個標準人體關鍵點中的三組核心關節：
- **雙肩（Shoulders）**：左肩 `5`、右肩 `6`
- **雙髖（Hips）**：左髖 `11`、右髖 `12`
- **雙膝（Knees）**：左膝 `13`、右膝 `14`

### 2.2 站姿與坐姿分類規則（雙層判斷機制）

1. **主要判斷（全身／半身可見，膝蓋信心度 $\ge 0.5$）**：
   - 計算軀幹垂直投影長度：$H_{\text{torso}} = \vert{}y_{\text{hip}} - y_{\text{shoulder}}\vert{}$
   - 計算大腿垂直投影長度：$H_{\text{thigh}} = \vert{}y_{\text{knee}} - y_{\text{hip}}\vert{}$
   - 依據比值 $R = H_{\text{thigh}} / H_{\text{torso}}$ 分類：
     - $R > 0.55$：大腿呈垂直向下狀態 $\rightarrow$ 判定為 **`standing`**
     - $R \le 0.55$：大腿呈水平前伸狀態 $\rightarrow$ 判定為 **`sitting`**
2. **近距離遮擋備援（MIRA 靠近使用者導致膝蓋超出畫面下緣，膝蓋信心度 $< 0.5$）**：
   - 改以雙肩中心點在畫面垂直方向（`frame_h`）的歸一化位置判斷：
     - $y_{\text{shoulder}} / H_{\text{frame}} > 0.42$ $\rightarrow$ 判定為 **`sitting`**
     - $y_{\text{shoulder}} / H_{\text{frame}} \le 0.42$ $\rightarrow$ 判定為 **`standing`**

### 2.3 遞交高度預設對照表（第一階段 Preset 規格）

| 偵測姿態 (`posture`) | 目標遞交高度 (`Handover Z`) | 適用情境說明 |
| :--- | :--- | :--- |
| **`standing`** | `1.10 m` | 使用者站立於機器人前方，手臂抬升至胸腹前側安全高度 |
| **`sitting`** | `0.75 m` | 使用者坐於椅子或輪椅上，手臂降低至方便伸手接取的高度 |

*(註：實際部署至 MIRA 實機時，可依 Piper 手臂基座安裝高度微調上述 Z 軸數值，或結合深度相機點雲計算真實 3D 座標。)*

---

## 3. 環境建置與套件需求

本模組所需的 `ultralytics`（`>=8.3.0`）、`opencv` 與 `numpy` 皆已納入專案根目錄的 `pixi.toml` 共用相依套件中，**不需額外執行 `pixi add`**。

- **需求版本提醒**：使用 `yolo26n-pose.pt` 需搭配 `ultralytics >= 8.4`（目前團隊 `pixi.lock` 已鎖定為 `8.4.220`）。

### 3.1 在實驗室 MIRA / Linux 主機啟動（Bash）

```bash
cd ~/robotics-final-project
pixi install
pixi shell
```

### 3.2 在個人 Windows 筆電啟動（PowerShell）

```powershell
cd <你的專案路徑>\robotics-final-project
pixi install -e win
pixi shell -e win
```

---

## 4. 執行指令教學

### 4.1 筆電 Webcam 本機測試（Windows PowerShell / Linux Bash 通用）

確認終端機已進入 Pixi 環境後，執行以下指令開啟即時骨架辨識視窗（按鍵盤 **`q`** 鍵結束程式）：

```bash
# 從專案根目錄執行：
python pose/posture_detector.py

# 或進入 pose 資料夾後執行：
cd pose
python posture_detector.py
```

### 4.2 切換攝影機編號
- 程式預設使用 `cv2.VideoCapture(0)` 開啟筆電內建鏡頭。
- 若外接 USB 攝影機或在 MIRA 主機上有多個鏡頭裝置，請修改 `posture_detector.py` 內的 `VideoCapture(0)` 索引值（例如改為 `1` 或 `2`）。

---

## 5. 常見問題排解與上傳前檢查

### 問題 1：執行時出現 `無法開啟攝影機`
- **原因**：攝影機被其他視訊軟體佔用，或系統分配的裝置編號不是 `0`。
- **解決方式**：關閉佔用鏡頭的應用程式，或將 `cv2.VideoCapture(0)` 依序測試改為 `1`、`2`。

### 問題 2：執行 `git status` 時看到 `yolo26n-pose.pt` 出現在未追蹤檔案中
- **原因**：專案根目錄的 `.gitignore` 尚未加入 `*.pt` 忽略規則。
- **解決方式**：在專案根目錄的 `.gitignore` 新增一行 `*.pt` 後存檔，即可避免將模型權重檔推上 GitHub。

### 問題 3：在舊環境執行時出現 `FileNotFoundError: yolo26n-pose.pt` 或不支援模型錯誤
- **原因**：該電腦尚未執行 `pixi install` 同步最新 `pixi.lock`，仍停留在舊版 `ultralytics 8.3.x`。
- **解決方式**：執行 `pixi install`（Windows 加上 `-e win`）更新套件版本，或暫時將模型名稱改為 `yolo11n-pose.pt` 進行相容測試。