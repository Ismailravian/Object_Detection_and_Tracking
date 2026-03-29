import cv2
import numpy as np
from collections import deque

class Visualizer:
    def __init__(self, class_names, display_res=(1280, 720), show_fps=True, trail_length=20):
        """Initialize the visualizer with class names and settings."""
        self.class_names = class_names
        self.display_res = display_res
        self.show_fps = show_fps
        self.trail_length = trail_length
        self.tracks_history = {}  # ID -> deque of past centroids
        self.colors = self._get_colors(80)  # Random colors for classes/tracks

    def _get_colors(self, num_classes):
        """Generate a random color palette for classes."""
        np.random.seed(42)
        return np.random.randint(0, 255, size=(num_classes, 3), dtype=np.uint8).tolist()

    def draw(self, frame, tracks, fps=None):
        """
        Draw bounding boxes and information onto the frame.
        """
        original_h, original_w = frame.shape[:2]
        display_w, display_h = self.display_res
        scale_x = display_w / original_w if original_w > 0 else 1.0
        scale_y = display_h / original_h if original_h > 0 else 1.0

        # Resize frame for visualization
        frame = cv2.resize(frame, self.display_res)

        for track in tracks:
            if not track.is_confirmed():
                continue
            
            track_id = track.track_id
            ltrb = track.to_ltrb()  # [left, top, right, bottom]
            class_id = track.get_det_class()
            class_name = self.class_names.get(class_id, "unknown") if self.class_names else "obj"
            
            # Map coordinates based on resolution change
            x1 = int(ltrb[0] * scale_x)
            y1 = int(ltrb[1] * scale_y)
            x2 = int(ltrb[2] * scale_x)
            y2 = int(ltrb[3] * scale_y)

            # Get color
            color = self.colors[class_id % len(self.colors)]
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label background
            label = f"{class_name} #{track_id}"
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - 20), (x1 + text_width, y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # Trajectory Trail
            center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
            if track_id not in self.tracks_history:
                self.tracks_history[track_id] = deque(maxlen=self.trail_length)
            self.tracks_history[track_id].append(center)
            
            # Draw trail
            for i in range(1, len(self.tracks_history[track_id])):
                pt1 = self.tracks_history[track_id][i-1]
                pt2 = self.tracks_history[track_id][i]
                cv2.line(frame, pt1, pt2, color, 1)

        # Draw FPS
        if self.show_fps and fps is not None:
            cv2.putText(frame, f"FPS: {fps:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        return frame

    def cleanup(self):
        """Remove old tracks from history."""
        # Simple cleanup logic if needed
        pass
