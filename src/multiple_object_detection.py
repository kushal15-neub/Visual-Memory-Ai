import cv2
from ultralytics import YOLO
from collections import Counter
from pathlib import Path

# ==========================================
# 1. LOAD YOLOv8 PRETRAINED MODEL
# ==========================================

model = YOLO("yolov8n.pt")

# ==========================================
# 2. SELECT OBJECT CLASSES
# ==========================================

TARGET_CLASSES = {
    24: "backpack",
    26: "handbag",
    28: "suitcase",
    39: "bottle",
    63: "laptop",
    64: "mouse",
    66: "keyboard",
    67: "cell phone",
    73: "book",
}

TARGET_CLASS_IDS = list(TARGET_CLASSES.keys())

# ==========================================
# 3. DEFINE VIDEO FOLDERS
# ==========================================

# Automatically locate the main project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

VIDEO_DIR = PROJECT_DIR / "data" / "raw_videos"

OUTPUT_DIR = PROJECT_DIR / "outputs" / "multiple_object_detection"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Supported video formats
VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
}

# Find all videos in the folder
video_files = sorted(
    file
    for file in VIDEO_DIR.iterdir()
    if file.is_file() and file.suffix.lower() in VIDEO_EXTENSIONS
)

if not video_files:
    print("No video files found!")
    raise SystemExit(1)

print(f"Total videos found: {len(video_files)}")

# ==========================================
# 4. PROCESS EACH VIDEO
# ==========================================

for video_index, video_path in enumerate(video_files, start=1):

    print("\n" + "=" * 50)
    print(f"Processing video {video_index}/{len(video_files)}")
    print(f"Video: {video_path.name}")
    print("=" * 50)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Cannot open: {video_path.name}")
        continue

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25

    # Create separate output filename
    output_path = OUTPUT_DIR / f"{video_path.stem}_detected.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    if not out.isOpened():
        print(f"Cannot create output: {output_path}")
        cap.release()
        continue

    frame_count = 0

    # ======================================
    # 5. MULTIPLE OBJECT DETECTION
    # ======================================

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        results = model.predict(
            frame, imgsz=416, conf=0.35, classes=TARGET_CLASS_IDS, verbose=False
        )

        result = results[0]

        annotated_frame = result.plot()

        # ==================================
        # 6. COUNT OBJECTS
        # ==================================

        object_counts = Counter()

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls[0].item())

                class_name = TARGET_CLASSES[class_id]

                object_counts[class_name] += 1

        # ==================================
        # 7. DISPLAY OBJECT COUNTS
        # ==================================

        y_position = 30

        cv2.putText(
            annotated_frame,
            "OBJECT DETECTION",
            (10, y_position),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        y_position += 35

        for name, count in object_counts.items():

            text = f"{name}: {count}"

            cv2.putText(
                annotated_frame,
                text,
                (10, y_position),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

            y_position += 25

        # ==================================
        # 8. DISPLAY AND SAVE
        # ==================================

        cv2.imshow("YOLOv8 Multiple Object Detection", annotated_frame)

        out.write(annotated_frame)

        # Press Q to stop all video processing
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Release current video resources
    cap.release()
    out.release()

    print(f"Frames processed: {frame_count}")
    print(f"Output saved: {output_path}")

    # Check whether Q was pressed
    if (
        cv2.getWindowProperty("YOLOv8 Multiple Object Detection", cv2.WND_PROP_VISIBLE)
        < 1
    ):
        break

    # Note: Q exits the current video loop.
    # The next video starts automatically.

cv2.destroyAllWindows()

print("\n" + "=" * 50)
print("ALL VIDEO PROCESSING COMPLETED!")
print(f"Processed output folder: {OUTPUT_DIR}")
print("=" * 50)
