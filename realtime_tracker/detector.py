import cv2
import numpy as np
from ultralytics import YOLO

class YOLODetector:
    def __init__(self, model_path="yolov8n.pt", conf_threshold=0.5, iou_threshold=0.45, classes=None):
        """Initialize the YOLOv8 detector."""
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.classes = classes

    def detect(self, frame):
        """
        Run inference on a single frame and return detections.
        Expected output format: list of ([left, top, w, h], confidence, class_id)
        """
        # Run inference
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=self.classes,
            verbose=False
        )

        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get coordinates in [x1, y1, x2, y2]
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = box.conf[0].item()
                cls = int(box.cls[0].item())

                # Convert to [left, top, w, h] for DeepSORT
                w = x2 - x1
                h = y2 - y1
                detections.append(([x1, y1, w, h], conf, cls))

        return detections

    def get_class_name(self, class_id):
        """Return class name from class ID."""
        return self.model.names[class_id]
