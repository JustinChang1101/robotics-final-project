import glob
import numpy as np
import pandas as pd

DATASET_DIR = "/home/robot/robotics-final-project/vla-framework/dataset/rerun_recordings/advanced-control/piper_pour_rice_1207"
files = sorted(glob.glob(f"{DATASET_DIR}/data/chunk-*/file-*.parquet"))
df = pd.concat([pd.read_parquet(f) for f in files])

for ep, g in df.groupby("episode_index"):
    g = g.sort_values("frame_indexe")
    flag = np.stack(g["observation.state"].to_numpy())[:, 7]
    cut = int(np.argmax(flag > 0.5)) if (flag > 0.5).any() else -1
    print(f"episode {ep}: 共 {len(g)} 幀, 旗標變 1 在第 {cut} 幀")