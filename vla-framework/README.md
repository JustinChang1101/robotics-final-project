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

### Set Config
Go to origin with open gripper
```bash
pixi run zero
```
Go to origin with close gripper
```bash
pixi run zero_c
```
Go to standby_pose with close gripper
```bash
pixi run begin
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

---

## Final Project Additions

### Use the same ROS_DOMAIN_ID (important)

Every computer (Mira host, proart, thor) and **every terminal** must use the same domain.
Otherwise topics such as `/pour_done`, `/pause_policy` and `/handover_start` are not received.

```bash
export ROS_DOMAIN_ID=1
echo $ROS_DOMAIN_ID
```

### Multi-policy deploy (`deploy_switch`)

Runs up to four chained policies on one arm:

| Index | Argument | Policy |
| --- | --- | --- |
| 0 | `model` / `repo` | Pour |
| 1 | `model2` / `repo2` | Return upright |
| 2 | `model3` / `repo3` | Pick the sink cup |
| 3 | `model4` / `repo4` | Hand the cup to the person |

Run from the repository root and keep the `pixi run` prefix. Without it ROS cannot find the
workspace (`Package 'deploy' not found`). After editing `deploy_switch.py` or the launch file,
rebuild (`colcon build` copies the source), otherwise the old version runs.

```bash
pixi run ros2 launch deploy deploy_switch.launch.py \
  model:=advanced-control/act_piper_pour_rice_pour_merged     repo:=advanced-control/piper_pour_rice_pour_merged \
  model2:=advanced-control/act_piper_pour_rice_return_merged  repo2:=advanced-control/piper_pour_rice_return_merged \
  model3:=advanced-control/act_piper_pick_sinkcup_160         repo3:=advanced-control/piper_pick_sinkcup_160 \
  model4:=advanced-control/act_piper_give_cup_different_env   repo4:=advanced-control/piper_give_cup_merged_living_room
```

The pose parameters have defaults in `deploy_switch.launch.py` and `PARAMETERS` in `deploy_switch.py`.
Pass them only to override:

```bash
standby_pose:="-0.26,2.02,-0.43,-0.02,-0.94,-0.07" standby_tol:=0.05 \
handover_pose:="0,0,0,0,0,0" handover_tol:=0.05 handover_wait:=3.0
```

The policy starts **paused**. Order of events:

```bash
# 1. Start (model 0: pour)
ros2 topic pub -1 -w 1 /pause_policy std_msgs/msg/Bool "{data: false}"

# 2. Pouring finished -> switch to model 1 (return upright)
ros2 topic pub -1 -w 1 /pour_done std_msgs/msg/Bool "{data: true}"

# 3. Arm reaches the standby pose -> switches to model 2 by itself (nothing to send)

# 4. Arm reaches the handover pose (all zeros) -> pauses by itself, publishes
#    /return_navigation after handover_wait seconds (nothing to send).
#    Check in another terminal:
ros2 topic echo /return_navigation

# 5. Back at the user and the person is ready: switch to model 3 (hand over the cup)
ros2 topic pub -1 -w 1 /handover_start std_msgs/msg/Bool "{data: true}"

# 6. Model 3 runs at least finish_min_sec (5 s) and returns to the handover pose
#    -> pauses by itself ("hand over finished -> PAUSED").
```

| Switch | Trigger |
| --- | --- |
| 0 → 1 | `/pour_done` becomes True (joint 6 pre-roll first, then model 1) |
| 1 → 2 | Arm within `standby_tol` of `standby_pose` for `standby_hold` steps |
| end of 2 | Arm reaches `handover_pose`: pauses, waits `handover_wait` s, publishes `/return_navigation` |
| 2 → 3 | `/handover_start` becomes True |
| end of 3 | At least `finish_min_sec` and back at `handover_pose`: pauses |

Manual helpers:

```bash
ros2 topic pub -1 -w 1 /select_model std_msgs/msg/Int32 "{data: 2}"
ros2 topic pub -1 -w 1 /pause_policy std_msgs/msg/Bool "{data: true}"
ros2 topic pub -1 -w 1 /pause_policy std_msgs/msg/Bool "{data: false}"
```

Run a single model and take over by teleoperation:

```bash
pixi run ros2 launch deploy deploy_switch.launch.py \
  policy_type:=act \
  model:=advanced-control/act_piper_give_cup_1209 \
  repo:=advanced-control/piper_give_cup_1209 \
  task:="Pick up the mug and place it on the tray"
```

### Datasets and models

The model name is `act_` + the dataset name unless noted otherwise.

**Policy 1, 2 (pour, return upright)**

| Dataset | Notes |
| --- | --- |
| `piper_pour_rice_pour_1215b` | 50 episodes, more scattered positions |
| `piper_pour_rice_return_1215b` | 50 episodes, more scattered positions |
| `piper_pour_rice_pour_merged` | 146 episodes |
| `piper_pour_rice_return_merged` | 146 episodes |
| `piper_pour_rice_1207` | Transparent measuring cups, one large and one small (black tape). Sometimes pours too much, sometimes too little |
| `piper_pour_rice_1028` | Same cups, pours everything |
| `piper_pour_rice_merged` | 99 episodes |
| `piper_pour_rice_merged_clean` | 96 episodes (cleaner data) |
| `piper_pour_rice_pour2` | Pour part of the 96-episode split (cut fixed: later after `pour_done` triggers) |
| `piper_pour_rice_return2` | Return part of the 96-episode split (same fix) |
| `piper_pour_rice_1215` | 50 episodes, messier positions (8-D) |
| `piper_pour_rice_return_205` | 205 episodes |
| `piper_pour_rice_pour_205` | 205 episodes |
| `piper_pour_rice_return_1218` | 59 episodes |
| `piper_pour_rice_pour_1218` | 59 episodes |

**Policy 3 (pick the sink cup)**

| Dataset | Notes |
| --- | --- |
| `piper_pick_sinkcup_160` | 160 episodes, merged training set |
| `piper_pick_sinkcup_1208` | Picks the small transparent cup |
| `piper_give_sinkcup_1215` (model `act_pick_sinkcup_1215`) | Picks the sink cup (wrongly named), 60 episodes |
| `piper_pick_sinkcup_1219` | 45 episodes |
| `piper_pick_sinkcup_205` | 205 episodes |

**Policy 4 (hand over)**

| Dataset | Notes |
| --- | --- |
| `piper_give_cup_1209` | Handing to a person, 50 episodes |
| `piper_give_cup_1211` | Handing to a person on the bed, 10 episodes |
| `piper_give_cup_1211_living_room` | Handing to a person on the sofa, 50 episodes |
| `piper_give_cup_1211_teleop` | On the bed, improved with teleoperation, 11 episodes |
| `piper_give_cup_merged_living_room` (model `act_piper_give_cup_different_env`) | 110 episodes, merged sofa and bed data, no teleoperation |
| `piper_give_cup_merged_teleop` | 71 episodes, merged bed data and teleoperation |
| `piper_give_cup_3different_env` | 221 episodes |

### Move recordings to proart

Run from the repository root so the relative destination is correct:

```bash
rsync -avh --progress thor:/home/robot/robotics-final-project/vla-framework/dataset/rerun_recordings/advanced-control/piper_pour_rice_1208 dataset/rerun_recordings/advanced-control/
```

### Convert to LeRobot (8-D)

Recordings that will be split into pour and return parts must be **8-D**: the state is the
7 joint values plus the `pour_done` flag at index 7. A 7-D dataset cannot be split
(`ValueError: observation.state has 7 dims, but --flag_index=7`).

Base conversion command (run from the repository root):

```bash
pixi run python python/preprocessing/rerun_to_lerobot.py --dataset_dir "$PWD/dataset" --repo_id advanced-control/<repo_name> --fps 15
```

> TODO: add the option or step that writes the `pour_done` flag as the 8th state value.

### Check and split pour / return

Check where the flag triggers in every episode before splitting:

```bash
ROOT=~/Documents/vla-framework/dataset/lerobot_dataset/advanced-control/piper_pour_rice_1215
```

```bash
pixi run python -c "
import glob,json,numpy as np,pandas as pd
R='$ROOT'; fps=json.load(open(R+'/meta/info.json')).get('fps',15)
df=pd.concat([pd.read_parquet(f,columns=['episode_index','observation.state']) for f in sorted(glob.glob(R+'/data/**/*.parquet',recursive=True))])
rows=[]
for ep,g in df.groupby('episode_index'):
    f=np.stack(g['observation.state'].to_numpy())[:,7]>0.5; on=np.flatnonzero(f)
    rows.append((int(ep),len(f),int(on[0]) if len(on) else -1,int(np.abs(np.diff(f.astype(int))).sum()),bool(f[0])))
med=np.median([c/n for _,n,c,_,_ in rows if c>=0])
print('episodes',len(rows),'median cut %.0f%%'%(med*100))
for ep,n,c,ch,s0 in rows:
    nt=[x for x,b in (('NO FLAG',c<0),('ON AT START',s0),('TOGGLED %dx'%ch,ch>1),('FAR FROM MEDIAN',c>=0 and abs(c/n-med)>0.15),('IN FIRST 2s',0<=c<30)) if b]
    print('%3d len=%5d cut=%5d (%5.1fs, %3.0f%%) %s'%(ep,n,c,c/fps,100*c/n if c>=0 else 0,'<< '+', '.join(nt) if nt else ''))
"
```

Each line: episode index, length, trigger frame, trigger time and its share of the episode.
Lines marked `<<` are probably wrong key presses:

- **`NO FLAG`**: the flag never triggered, the episode cannot be split.
- **`ON AT START`**: already 1 at the start (pressed too early, or state left over from the previous episode).
- **`TOGGLED`**: the flag changed more than once (pressed twice).
- **`FAR FROM MEDIAN`**: the trigger is more than 15 % away from most episodes.
- **`IN FIRST 2s`**: triggered within the first 2 s, almost certainly a wrong press.

Most episodes should trigger at a similar percentage (the median is printed on the first line).

Dry run first (writes nothing):

```bash
pixi run python python/preprocessing/split_pour_return.py --dataset_dir "$PWD/dataset" --src_repo_id advanced-control/piper_pour_rice_1215 --pour_repo_id advanced-control/piper_pour_rice_pour_1215b --return_repo_id advanced-control/piper_pour_rice_return_1215b --return_skip 20 --dry_run
```

If it runs without errors it prints the cut of every episode and how many are kept. Look for skipped
episodes or odd lengths. Then split for real by removing `--dry_run` (a long job, run it in tmux):

```bash
time pixi run python python/preprocessing/split_pour_return.py --dataset_dir "$PWD/dataset" --src_repo_id advanced-control/piper_pour_rice_1215 --pour_repo_id advanced-control/piper_pour_rice_pour_1215b --return_repo_id advanced-control/piper_pour_rice_return_1215b --return_skip 20
```

- Do **not** add `--max_episodes`.
- The run should end with `done. pour episodes=..., return episodes=...`.
- The two output names must not already exist in your dataset list.
- Output is written to `dataset/lerobot_dataset/advanced-control/`.