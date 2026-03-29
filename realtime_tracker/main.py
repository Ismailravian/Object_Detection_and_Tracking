import cv2
import yaml
import time
import argparse
import csv
import os
from detector import YOLODetector
from tracker import ObjectTracker
from visualizer import Visualizer

def main(config_path="realtime_tracker/config.yaml"):
    """Main orchestration for the Object Detection & Tracking System."""
    # Load configuration
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Initialize Video Capture
    video_source = config["video_source"]
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"Error: Could not open video source {video_source}")
        return

    # Initialize Detector, Tracker, and Visualizer
    detector = YOLODetector(
        model_path=config["model_weights"],
        conf_threshold=config["conf_threshold"],
        iou_threshold=config["iou_threshold"],
        classes=config["classes"]
    )
    
    tracker = ObjectTracker(
        max_age=config["max_age"],
        n_init=config["n_init"],
        nms_max_overlap=config["nms_max_overlap"]
    )

    visualizer = Visualizer(
        class_names=detector.model.names,
        display_res=tuple(config["display_resolution"]),
        show_fps=config["show_fps"],
        trail_length=config["trail_length"]
    )

    # Output Video Writer (optional)
    out = None
    if config.get("save_output"):
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(
            config["output_path"], 
            fourcc, 
            20.0, 
            tuple(config["display_resolution"])
        )

    # Data Logging (optional)
    csv_file = None
    csv_writer = None
    if config.get("log_data"):
        os.makedirs(os.path.dirname(config["log_path"]), exist_ok=True)
        csv_file = open(config["log_path"], mode='w', newline='')
        csv_writer = csv.writer(csv_file)
        # Write header
        csv_writer.writerow(['Timestamp', 'FrameID', 'TrackID', 'Class', 'X1', 'Y1', 'X2', 'Y2'])

    # Main Loop
    prev_time = time.time()
    frame_count = 0
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("End of video stream or failed to read.")
                break

            # 1. Detection
            detections = detector.detect(frame)

            # 2. Tracking
            tracks = tracker.update(detections, frame)

            # 2.5 Data Logging
            frame_count += 1
            if csv_writer:
                current_time_str = time.strftime("%Y-%m-%d %H:%M:%S")
                for track in tracks:
                    if track.is_confirmed():
                        track_id = track.track_id
                        ltrb = track.to_ltrb()
                        class_id = track.get_det_class()
                        class_name = detector.model.names.get(class_id, "unknown") if hasattr(detector, 'model') else "obj"
                        csv_writer.writerow([
                            current_time_str, frame_count, track_id, class_name,
                            int(ltrb[0]), int(ltrb[1]), int(ltrb[2]), int(ltrb[3])
                        ])

            # 3. FPS Calculation
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time)
            prev_time = curr_time

            # 4. Visualization & Output
            annotated_frame = visualizer.draw(frame, tracks, fps=fps)
            
            # Show frame
            cv2.imshow("Real-Time Object Detection & Tracking", annotated_frame)
            
            # Save frame
            if out:
                out.write(annotated_frame)

            # Exit on 'q' press
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("Interrupted by user.")
    
    finally:
        # Cleanup
        cap.release()
        if out:
            out.release()
        if csv_file:
            csv_file.close()
        cv2.destroyAllWindows()
        print("Successfully cleaned up and exited.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Object Detection & Tracking System")
    parser.add_argument("--config", type=str, default="realtime_tracker/config.yaml", help="Path to config file")
    args = parser.parse_args()
    main(args.config)
