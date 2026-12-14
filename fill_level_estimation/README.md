# 用於機器人倒水的液位估測

本專案用於估測透明且近似圓柱形容器的液面高度比例。系統支援錄製的 RGB
影像，以及 Thor 機器人的固定胸部 RGB-D 相機。

## 在 Thor 上使用胸部 RGB-D 相機執行

胸部模式僅對 RGB 影像執行 YOLO。程式會使用深度相機與彩色相機的內參，
以及標準的深度至彩色靜態 TF 轉換，將原始深度影像轉換至彩色相機座標系。
接著，程式會將偵測到的杯口、液面與杯底轉換為三維座標點。液面比例是沿著
杯子的三維上下軸線量測，因此向下看的胸部相機不需要保持水平。

在 Thor 的儲存庫根目錄執行：

```bash
pixi install
cd fill_level_estimation
pixi run python main.py --source chest --target 0.5
```

原始的 `depth/image_raw` 影像串流解析度可能與彩色影像不同，這是正常的。
預設的 `depth_is_aligned_to_color: false` 表示程式會自行執行深度至彩色影像的投影。
請確認必要的校正主題皆已發佈：

```bash
ros2 topic info -v /camera_chest/depth_to_color
ros2 topic echo --once /camera_chest/color/camera_info
ros2 topic echo --once /camera_chest/depth/camera_info
ros2 run tf2_ros tf2_echo camera_chest_color_optical_frame camera_chest_depth_optical_frame
```

部分相機啟動檔會發佈 `depth_to_color` 外參主題，但不會提供對應的 TF 座標系。
若 `tf2_echo` 回報任一座標系不存在，請改將主題中的數值複製到
`config/config.yaml` 的備用參數中：

```bash
ros2 topic echo --once /camera_chest/depth_to_color
```

```yaml
rgbd:
  manual_depth_to_color_rotation: [r00, r01, r02, r10, r11, r12, r20, r21, r22]
  manual_depth_to_color_translation_mm: [tx, ty, tz]
```

該主題描述的是從深度光學座標系到彩色光學座標系的轉換。請保持原有元素順序，
不要調換。程式會自動將 Orbbec 使用的平移單位從毫米轉換為公尺。

只有在明確重新設定驅動程式，使其發佈已依彩色影像解析度配準的深度影像時，
才將此參數設為 `true`：

```yaml
rgbd:
  depth_is_aligned_to_color: false
```

螢幕上的 `Measurement` 欄位可作為安全檢查：

- `RGB-D 3D`：深度影像已成功投影至彩色影像（或已由驅動程式配準），
  且顯示的液面比例使用三維幾何量測。
- `2D fallback`：分割仍會執行，但深度影像可能遺失、過期、未配準，
  或有效像素過少。請檢查 `outputs/measurements.jsonl`；
  其中的 `rgbd_status` 與 `rgbd_reason` 欄位會說明原因。

第一次硬體檢查時，將空杯固定並執行節點數秒。接著將杯子左右輕微移動，
不要旋轉杯子：`Measurement` 應仍顯示 `RGB-D 3D`，而空杯的液面比例應維持接近零。
在將 `stop_pouring` 接到機器人動作之前，請先於已知液位下重複測試。

## 如何訓練模型
```bash
cd robotics-final-project/fill_level_estimation

# 在 Pixi Windows 環境中開啟 shell
pixi shell -e win

python video_to_image.py # 在此 Python 檔案中修改 xxx.mp4
```

=> 在 Roboflow 上進行標註

=> 下載資料集至 /datasets/v1、v2、v3 等目錄

```bash
# 訓練模型
python train.py # 修改 /datasets/v.../data.yaml

# 預測測試集
yolo segment predict `
model="C:/Users/Andrew/Documents/NTU/MS1_fall/Robotics/Final Project/robotics-final-project/fill_level_estimation/model/runs/yolo11n_seg-4/weights/best.pt" `
source="datasets/v2/test/images" `
imgsz=640 `
conf=0.25 `
device=0 `
save=True `
project="C:/Users/Andrew/Documents/NTU/MS1_fall/Robotics/Final Project/robotics-final-project/fill_level_estimation/datasets/v2" `
name="predict"
```

## 使用錄製影片進行測試
```bash
python main.py --source "C:\Users\Andrew\Documents\NTU\MS1_fall\Robotics\Final Project\robotics-final-project\fill_level_estimation\datasets\video\test_file-001.mp4"
```
