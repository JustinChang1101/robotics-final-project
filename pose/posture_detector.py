from collections import deque
import cv2
import numpy as np
from ultralytics import YOLO

# 載入輕量骨架模型（首次執行會自動下載 yolo11n-pose.pt）
model = YOLO("yolo11n-pose.pt")

# COCO 關鍵點索引
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14

history = deque(maxlen=10)  # 10 幀多數決平滑器


def classify_posture(kpts: np.ndarray, confs: np.ndarray, frame_h: int) -> str:
    """根據關鍵點比例判斷 standing 或 sitting"""
    # 確認雙肩與雙髖有偵測到
    if min(confs[L_SHOULDER], confs[R_SHOULDER], confs[L_HIP], confs[R_HIP]) < 0.5:
        return "unknown"

    y_shoulder = (kpts[L_SHOULDER][1] + kpts[R_SHOULDER][1]) / 2.0
    y_hip = (kpts[L_HIP][1] + kpts[R_HIP][1]) / 2.0
    torso_h = abs(y_hip - y_shoulder)

    if torso_h < 1e-3:
        return "unknown"

    # 若膝蓋在畫面內且信心度足夠，用「大腿垂直高度 / 軀幹高度」判斷
    if max(confs[L_KNEE], confs[R_KNEE]) >= 0.5:
        y_knee = (
            kpts[L_KNEE][1]
            if confs[L_KNEE] > confs[R_KNEE]
            else kpts[R_KNEE][1]
        )
        thigh_v = abs(y_knee - y_hip)
        ratio = thigh_v / torso_h
        return "standing" if ratio > 0.55 else "sitting"

    # 備案：近距離膝蓋被切掉時，依肩膀在畫面垂直高度比例判斷
    return "sitting" if (y_shoulder / frame_h) > 0.42 else "standing"


def main():
    cap = cv2.VideoCapture(0)  # 筆電內建鏡頭通常為 0
    if not cap.isOpened():
        raise RuntimeError("無法開啟攝影機")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, _ = frame.shape[:2]
        results = model(frame, verbose=False)
        annotated = results[0].plot()  # 畫出骨架連線

        if results[0].keypoints is not None and len(results[0].keypoints.xy) > 0:
            # 取畫面中信心度最高的第一個人
            # kpts = [[x0, y0], [x1, y1], ...]，confs = [c0, c1, ...]
            # 0.0 < c < 1.0，若關鍵點未偵測到則 c=0.0
            kpts = results[0].keypoints.xy[0].cpu().numpy()
            confs = results[0].keypoints.conf[0].cpu().numpy()

            raw_state = classify_posture(kpts, confs, h)
            if raw_state != "unknown":
                history.append(raw_state)

            if history:
                stable_state = max(set(history), key=history.count)
                target_z = 1.10 if stable_state == "standing" else 0.75
                label = f"Posture: {stable_state.upper()} | Handover Z: {target_z:.2f}m"
                color = (0, 220, 0) if stable_state == "standing" else (0, 165, 255)
                cv2.putText(annotated, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        cv2.imshow("MIRA Pose Handover Test (Press Q to quit)", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
