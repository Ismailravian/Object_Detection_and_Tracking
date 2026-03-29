# Real-Time Object Detection & Tracking System

This system uses **YOLOv8** for real-time object detection and **DeepSORT** for multi-object tracking. It supports webcam feeds and video files, providing persistent IDs for detected objects.

## Features

- **Real-Time Detection**: Powered by Ultralytics YOLOv8.
- **Robust Tracking**: Uses DeepSORT (Kalman Filter + Deep Appearance Features) for ID consistency.
- **Dynamic Visualization**: Bounding boxes, track IDs, class labels, and moving trails.
- **Configurable**: Easily tune thresholds and settings via `config.yaml`.

## Installation

1. Install dependencies:
   ```bash
   pip install -r realtime_tracker/requirements.txt
   ```

2. Run the main application:
   ```bash
   python realtime_tracker/main.py
   ```

## Configuration

Edit `realtime_tracker/config.yaml` to change:
- `video_source`: `0` (webcam) or `"path/to/video.mp4"`.
- `model_weights`: Choice of `yolov8n.pt`, `yolov8s.pt`, etc.
- `conf_threshold`: Detection confidence score.
- `classes`: List of COCO class indices to track (default: person, car, etc.).

## Project Structure

- `main.py`: Entry point and orchestration loop.
- `detector.py`: YOLOv8 detection wrapper.
- `tracker.py`: DeepSORT tracking wrapper.
- `visualizer.py`: OpenCV-based drawing utilities.
- `config.yaml`: Tunable parameters.
- `models/`: Folder for pre-trained weights.
- `output/`: Folder for saved tracked videos.
