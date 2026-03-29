from deep_sort_realtime.deepsort_tracker import DeepSort

class ObjectTracker:
    def __init__(self, max_age=30, n_init=3, nms_max_overlap=1.0):
        """Initialize the DeepSORT tracker."""
        self.tracker = DeepSort(
            max_age=max_age,
            n_init=n_init,
            nms_max_overlap=nms_max_overlap,
            # By default uses MobileNetV2 embedder
        )

    def update(self, detections, frame):
        """
        Update the tracker with new detections.
        Each detection is in format: ([x1, y1, w, h], confidence, class_id)
        Returns a list of confirmed tracks.
        """
        tracks = self.tracker.update_tracks(detections, frame=frame)
        return tracks
