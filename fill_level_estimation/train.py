"""Train a YOLO segmentation model for cup and filled_region masks."""

from ultralytics import YOLO


def main():
    # Start from a pretrained segmentation checkpoint.
    model = YOLO("yolo11n-seg.pt")

    # Dataset labels must use the class IDs in datasets/data.yaml:
    # 0 = cup, 1 = filled_region
    model.train(
        data="datasets/data.yaml",
        epochs=100,
        imgsz=640,
        batch=8,
        device=0,
        project="runs/fill_level",
        name="yolo11n_seg",
        patience=20,
        plots=True,
    )


if __name__ == "__main__":
    main()
