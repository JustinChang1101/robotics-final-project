from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from ultralytics import YOLO


@dataclass
class Instance:
    class_name: str
    class_id: int
    confidence: float
    track_id: Optional[int]
    bbox_xyxy: tuple[int, int, int, int]
    mask: Optional[np.ndarray]


class FillDetector:
    """Run YOLO instance segmentation and optional ByteTrack tracking."""

    def __init__(
        self,
        weights: str,
        class_names: dict,
        confidence: float = 0.35,
        iou: float = 0.5,
        image_size: int = 640,
        device: str = "",
        tracker: str = "bytetrack.yaml",
    ):
        self.model = YOLO(weights)
        self.class_names = class_names
        self.confidence = confidence
        self.iou = iou
        self.image_size = image_size
        self.device = device or None
        self.tracker = tracker

        model_names = self.model.names
        self.name_to_id = {str(name): int(idx) for idx, name in model_names.items()}
        missing = [name for name in class_names.values() if name not in self.name_to_id]
        if missing:
            raise ValueError(
                f"Model is missing required classes {missing}. "
                f"Available classes: {list(self.name_to_id)}"
            )

    def detect(self, frame: np.ndarray) -> list[Instance]:
        """Detect and track objects in one frame."""
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker,
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )

        if not results:
            return []

        result = results[0]
        if result.boxes is None:
            return []

        masks = result.masks.data.cpu().numpy() if result.masks is not None else None
        instances: list[Instance] = []

        for index, box in enumerate(result.boxes):
            class_id = int(box.cls.item())
            class_name = str(self.model.names[class_id])
            confidence = float(box.conf.item())
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            track_id = None
            if box.id is not None:
                track_id = int(box.id.item())

            mask = None
            if masks is not None and index < len(masks):
                raw_mask = masks[index]
                # Resize the model mask to the original camera frame dimensions.
                import cv2
                mask = cv2.resize(
                    raw_mask.astype(np.uint8),
                    (frame.shape[1], frame.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)

            instances.append(
                Instance(
                    class_name=class_name,
                    class_id=class_id,
                    confidence=confidence,
                    track_id=track_id,
                    bbox_xyxy=tuple(int(v) for v in xyxy),
                    mask=mask,
                )
            )

        return instances
