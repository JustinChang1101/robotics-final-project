# Fill Level Estimation for Robotic Pouring

This project is a Python prototype for estimating the fill-height ratio of a transparent, approximately cylindrical container from a robot-mounted RGB camera.

## Important scope and assumptions

- The camera is an RGB camera mounted on the robot.
- The camera may move with the robot. During pouring, keep the camera pose as stable as practical.
- The container can appear at different image locations.
- The container is approximately straight-sided, with a constant cross-section.
- The trained segmentation model must output two masks: `cup` and `filled_region`.
- The current implementation estimates **height ratio**, not volume ratio.
- The program outputs a `stop_pouring` recommendation. It does not directly command a robot or guarantee safe stopping.

Transparent cup walls can be difficult to segment. The dataset must include reflections, cluttered backgrounds, different positions, lighting, fill levels, and different contents. A segmentation model cannot be expected to generalize to unseen contents without representative training data.

## 1. Install

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Ubuntu:
source .venv/bin/activate

python -m pip install -r requirements.txt
```

## 2. Prepare the segmentation dataset

Use an image segmentation annotation tool such as CVAT or Roboflow.

Required classes:

- `cup`: mask of the visible cup body. Include the usable rim-to-bottom region.
- `filled_region`: mask of the contents inside the cup.

Class IDs must match `datasets/data.yaml`:

```text
0 cup
1 filled_region
```

For transparent cups, annotate the visible container boundary carefully. Do not label the table/background as part of the cup. For the filled region, annotate the visible contents, not the cup wall or reflections.

Recommended dataset diversity:

- Several cup positions and scales in the image.
- Different cluttered backgrounds.
- White rice, beans, cereal, marshmallows, and other intended contents.
- Multiple fill levels, including empty and nearly full.
- Different lighting and reflections.
- Frames captured during pouring, including partial occlusion by the pouring object.

Split by physical recording/session, not by adjacent video frames. Otherwise near-identical frames may leak into both train and validation sets.

## 3. Train

Download/use the Ultralytics `yolo11n-seg.pt` pretrained checkpoint, then run:

```bash
python train.py
```

After training, copy the best checkpoint to:

```text
models/fill_level_seg.pt
```

Update `config/config.yaml` if your checkpoint is stored elsewhere.

## 4. Run

Webcam index 0:

```bash
python main.py
```

Specify a target of 80%:

```bash
python main.py --target 0.8
```

Use a video file:

```bash
python main.py --source test_video.mp4 --target 0.8
```

Press `q` to quit. Press `r` to reset the temporal filter and pouring decision state.

Outputs:

- `outputs/annotated_output.mp4`: annotated video.
- `outputs/measurements.jsonl`: one JSON measurement per frame.

## 5. How the height is calculated

The estimator finds the cup mask's vertical extent and measures the top of the filled-region mask inside the cup's inner area.

```text
height_ratio = (cup_bottom_y - surface_y) / (cup_bottom_y - cup_top_y)
```

Image coordinates increase downward, so the subtraction order matters.

The current prototype uses the top of the largest continuous filled scanline interval. This is a baseline algorithm. It should be validated and may need refinement for domed or uneven piles, cup handles, severe reflections, or segmentation masks with holes.

## 6. Robot integration

The program deliberately does not send robot commands. Integrate the `stop_pouring` field with your existing robot controller through a validated interface.

Before enabling automatic stopping:

1. Test using recorded videos.
2. Compare estimates with manually measured ground truth.
3. Measure command-to-stop latency.
4. Tune `lead_ratio` using real pouring trials.
5. Add a robot-side timeout, emergency stop, and invalid-measurement behavior.
6. Stop or pause pouring if the cup is lost, segmentation is invalid, or the camera is occluded.

The `stop_latency` command-line argument is an estimate of the time between issuing a stop command and the physical flow stopping. It defaults to zero and must be measured on your robot.

## 7. Known limitations

- A transparent cup may be difficult for a segmentation model to identify against a cluttered background.
- The contents may occlude the lower cup boundary.
- If the camera moves significantly during pouring, the estimated cup mask and surface may jitter.
- A single RGB view cannot reliably measure every transparent liquid surface.
- A height ratio equals a volume ratio only for a straight-sided container with constant cross-section.
- The code currently selects the highest-confidence cup and filled-region detections. Multi-cup association should be added if multiple cups can appear simultaneously.
- The current controller is a demonstration of decision logic, not a safety-rated control system.
