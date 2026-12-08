"""Train a YOLO segmentation model for cup and filled_region masks."""

from ultralytics import YOLO


def main():
    # Start from a pretrained segmentation checkpoint.
    model = YOLO("yolo11n-seg.pt")

    # Dataset labels must use the class IDs in datasets/data.yaml:
    # 0 = cup, 1 = filled_region
    model.train(
        data="C:/Users/Andrew/Documents/NTU/MS1_fall/Robotics/Final Project/robotics-final-project/fill_level_estimation/datasets/v3/data.yaml",
        epochs=50,
        imgsz=640,
        batch=2,
        device=0,
        project="C:/Users/Andrew/Documents/NTU/MS1_fall/Robotics/Final Project/robotics-final-project/fill_level_estimation/model/runs",
        name="yolo11n_seg",
        patience=25,
        plots=True,
    )


if __name__ == "__main__":
    main()
