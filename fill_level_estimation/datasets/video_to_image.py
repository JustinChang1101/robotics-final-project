import cv2
from pathlib import Path

video_path = "/home/robot/robotics-final-project/fill_level_estimation/datasets/video/test_chocolate_ball_1.mp4"
output_root = Path(__file__).parent / "images"
output_root.mkdir(parents=True, exist_ok=True)
existing_numbers = [
    int(path.name)
    for path in output_root.iterdir()
    if path.is_dir() and path.name.isdecimal()
]
output_dir = output_root / str(max(existing_numbers, default=0) + 1)
output_dir.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)
interval = 2.0  # Extract one frame per second

frame_interval = max(1, int(fps * interval))
frame_id = 0
saved_id = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    if frame_id % frame_interval == 0:
        output_path = output_dir / f"frame_{saved_id:05d}.jpg"
        cv2.imwrite(str(output_path), frame)
        saved_id += 1

    frame_id += 1

cap.release()

print(f"Saved {saved_id} images.")