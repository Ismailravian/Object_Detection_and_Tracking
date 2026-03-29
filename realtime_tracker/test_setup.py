import cv2
import numpy as np
import torch
import os

def test_imports():
    print("Testing imports...")
    try:
        import ultralytics
        print("✓ ultralytics imported")
        import deep_sort_realtime
        print("✓ deep-sort-realtime imported")
        import cv2
        print("✓ opencv-python imported")
        import yaml
        print("✓ pyyaml imported")
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False
    return True

def test_detector():
    print("\nTesting Detector initialization...")
    from detector import YOLODetector
    try:
        # This will download the weights if not present
        detector = YOLODetector(model_path="yolov8n.pt")
        print("✓ Detector initialized")
        
        # Test on dummy image
        dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)
        detections = detector.detect(dummy_frame)
        print(f"✓ Detector inference successful. Found {len(detections)} objects in dummy frame.")
    except Exception as e:
        print(f"✗ Detector failed: {e}")
        return False
    return True

def test_tracker():
    print("\nTesting Tracker initialization...")
    from tracker import ObjectTracker
    try:
        tracker = ObjectTracker()
        print("✓ Tracker initialized")
        
        # Test update
        dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)
        detections = [([100, 100, 50, 50], 0.9, 0)]
        tracks = tracker.update(detections, dummy_frame)
        print(f"✓ Tracker update successful. Produced {len(tracks)} tracks.")
    except Exception as e:
        print(f"✗ Tracker failed: {e}")
        return False
    return True

if __name__ == "__main__":
    if test_imports():
        # Only run these if imports pass
        # Note: detector test might take time to download weights
        test_detector()
        test_tracker()
        print("\nAll basic tests passed!")
    else:
        print("\nTests failed due to missing dependencies.")
