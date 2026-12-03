# VLA guide

## Data Collection

### Bringup Mira
Enter the docker first
```
docker exec -it isaac-ros bash
```
Bringup Mira
```bash
ros2 launch mobile_manipulator_bringup bringup.launch.py
```

### Teleop Piper Arm
Make sure that your Meta Quest and your computer are under the same network. 
See `ros_ws/teleop/config` for more information (Setting IP, teleop mode(local or global))
```bash
pixi run ros2 launch teleop teleop_bringup.launch.py
```

### Collect data using Rerun
```bash
pixi run ros2 run collect logger --ros-args -p repo_id:="your_namespace/your_repo_name" -p start_idx:=0 -p recording_root_folder:="your_root_folder"
```
The recordings will be saved to `{your_root_folder}/{repo_id}/episode_{start_idx}.rrd`
> [!WARNING]
> Will overwrite existing recordings!

##  Dataset Preprocessing

### Copy dataset between computers
```bash
 rsync -avh --progress thor:~/Documents/vla-framework/dataset/rerun_recordings/advanced-control/piper_pickup_mug_any_to_any ./dataset/rerun_recordings/advanced-control

```

### Rerun recordings to Lerobot dataset
```bash
pixi run python rerun_to_lerobot.py --repo_id advanced-control/piper_pickup_mug_to_tray
```

### Resize Lerobot Dataset
```bash
pixi run python resize.py --repo_id advanced-control/piper_pickup_mug_to_tray --replace
```

### Push Lerobot dataset to huggingface
Make sure to login to huggingface in command line first.

reference: https://huggingface.co/docs/huggingface_hub/quick-start
```bash
pixi run python push_to_hub.py --repo_id advanced-control/piper_pickup_mug_to_tray
```

## VLA Training

See `python/training/README.md`

## VLA Deploy
Run from the repository root:

```bash
pixi run ros2 launch deploy deploy.launch.py \
  policy_type:=act \
  model:=advanced-control/act_piper_pickup_mug_any_to_any \
  repo:=advanced-control/piper_pickup_mug_any_to_any \
  task:="Pick up the mug and place it on the tray"
```

The launch file starts policy inference and FFmpeg camera decoding. The collector
resizes decoded images to 640 × 360 pixels before inference.

| ROS parameter / launch argument | Description |
| --- | --- |
| `policy_type` | `act` (default) or `dit`. |
| `model` | Trained policy Hub repository ID or local pretrained checkpoint directory. |
| `repo` | Dataset Hub repository ID or local dataset directory for metadata and normalization statistics. |
| `task` | Task description passed to inference. |

These parameters are read at startup; restart the node to change them. Inspect
the defaults without launching the nodes:

```bash
pixi run ros2 launch deploy deploy.launch.py --show-args
```

To run only the policy node with existing decoded camera topics:

```bash
pixi run ros2 run deploy deploy --ros-args \
  -p policy_type:=act \
  -p model:=advanced-control/act_piper_pickup_mug_any_to_any \
  -p repo:=advanced-control/piper_pickup_mug_any_to_any \
  -p task:="Pick up the mug and place it on the tray"
```
