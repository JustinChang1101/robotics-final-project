# Fill Level Estimation for Robotic Pouring

This project estimates the fill-height ratio of a transparent, approximately
cylindrical container.  It supports recorded RGB video and the fixed RGB-D
chest camera on Thor.

## Run on Thor with the chest RGB-D camera

The chest mode uses YOLO only on the RGB image. It transforms the raw depth
image into the color-camera coordinate system using the published depth-camera
intrinsics, color-camera intrinsics, and `/camera_chest/depth_to_color`
extrinsics. It then converts the detected cup top, liquid surface, and cup
bottom to 3-D points. The fill ratio is measured along the cup's 3-D
top-to-bottom axis, so a downward-looking chest camera does not need to be
physically level.

From the repository root on Thor:

```bash
pixi install
cd fill_level_estimation
pixi run python main.py --source chest --target 0.5
```

The raw `depth/image_raw` stream may have different dimensions from color; that
is expected. With the default `depth_is_aligned_to_color: false`, the program
performs depth-to-color projection itself. Confirm the required calibration
topics are present:

```bash
ros2 topic info -v /camera_chest/depth_to_color
ros2 topic echo --once /camera_chest/color/camera_info
ros2 topic echo --once /camera_chest/depth/camera_info
```

Only set this to `true` if you explicitly reconfigure the driver to publish a
depth image already registered at color resolution:

```yaml
rgbd:
  depth_is_aligned_to_color: false
```

The on-screen `Measurement` field is the safety check:

- `RGB-D 3D`: depth was successfully projected to color (or was already
  driver-registered) and the displayed fill ratio uses 3-D geometry.
- `2D fallback`: segmentation still runs, but depth was missing, stale, not
  aligned, or had too few valid pixels.  Inspect `outputs/measurements.jsonl`;
  its `rgbd_status` and `rgbd_reason` explain why.

For the first hardware check, keep the empty cup stationary and run the node
for several seconds.  Then move the cup slightly left/right without rotating
it: `Measurement` should remain `RGB-D 3D`, and the empty-cup fill should stay
near zero.  Repeat at known fill levels before connecting `stop_pouring` to
robot motion.

## How to train the model
```bash
cd robotics-final-project/fill_level_estimation

pixi shell -e win

python video_to_image.py # modify xxx.mp4 in the python file
```

=> annotate on roboflow

=> download the dataset in /datasets/v1,2,3...

```bash
# train the model
python train.py # modify /datasets/v.../data.yaml

# predict the test set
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

## Test on recorded video 
```bash
python main.py --source "C:\Users\Andrew\Documents\NTU\MS1_fall\Robotics\Final Project\robotics-final-project\fill_level_estimation\datasets\video\test_file-001.mp4"
```
