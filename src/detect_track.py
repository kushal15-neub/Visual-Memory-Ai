"""Run pretrained YOLO detection and ByteTrack tracking on one video."""

from pathlib import Path
import argparse
import csv
import cv2
from ultralytics import YOLO

# COCO class IDs:
# backpack=24, handbag=26, bottle=39, suitcase=28, laptop=63,
# mouse=64, keyboard=66, cell phone=67, book=73.
# "bag" is approximated using backpack, handbag, and suitcase.
TARGET_CLASS_IDS = [24, 26, 28, 39, 63, 64, 66, 67, 73]
CSV_COLUMNS = [
    "video_id", "frame_index", "timestamp_seconds", "timestamp",
    "class_name", "class_id", "track_id", "confidence",
    "x1", "y1", "x2", "y2", "center_x", "center_y",
    "frame_width", "frame_height", "zone",
]


def format_timestamp(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    return f"{hours:02d}:{minutes:02d}:{seconds % 60:06.3f}"


def get_zone(cx, cy, width, height):
    """Coarse image zone; this is not a semantic room location."""
    horizontal = "left" if cx < width / 3 else "right" if cx >= 2 * width / 3 else "center"
    vertical = "top" if cy < height / 3 else "bottom" if cy >= 2 * height / 3 else "middle"
    return f"{vertical}_{horizontal}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Path to video file")
    parser.add_argument("--model", default="yolov8n.pt", help="Pretrained Ultralytics model")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--show", action="store_true", help="Show video during processing")
    args = parser.parse_args()

    video_path = Path(args.source)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_video = out_dir / f"{video_path.stem}_tracked.mp4"
    out_csv = out_dir / f"{video_path.stem}_detections_tracks.csv"

    model = YOLO(args.model)  # Downloads model weights on first run if needed.
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0
        print("WARNING: Video FPS metadata missing; using 25 FPS for timestamps/output.")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Could not read video dimensions.")

    writer = cv2.VideoWriter(
        str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output video: {out_video}")

    frame_index = 0
    row_count = 0
    try:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            csv_writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            csv_writer.writeheader()

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                seconds = frame_index / fps
                results = model.track(
                    source=frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=TARGET_CLASS_IDS,
                    conf=args.conf,
                    verbose=False,
                )
                result = results[0]
                annotated = result.plot()
                boxes = result.boxes

                if boxes is not None and len(boxes) > 0:
                    coords = boxes.xyxy.cpu().tolist()
                    class_ids = boxes.cls.cpu().tolist()
                    confs = boxes.conf.cpu().tolist()
                    ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(coords)

                    for box, cls_float, confidence, track_id in zip(coords, class_ids, confs, ids):
                        cls_id = int(cls_float)
                        cls_name = model.names.get(cls_id, str(cls_id))
                        x1, y1, x2, y2 = map(float, box)
                        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                        csv_writer.writerow({
                            "video_id": video_path.stem,
                            "frame_index": frame_index,
                            "timestamp_seconds": round(seconds, 3),
                            "timestamp": format_timestamp(seconds),
                            "class_name": cls_name,
                            "class_id": cls_id,
                            "track_id": "" if track_id is None else int(track_id),
                            "confidence": round(float(confidence), 5),
                            "x1": round(x1, 2), "y1": round(y1, 2),
                            "x2": round(x2, 2), "y2": round(y2, 2),
                            "center_x": round(cx, 2), "center_y": round(cy, 2),
                            "frame_width": width, "frame_height": height,
                            "zone": get_zone(cx, cy, width, height),
                        })
                        row_count += 1

                cv2.putText(
                    annotated, f"Frame {frame_index} | {format_timestamp(seconds)}",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA
                )
                writer.write(annotated)

                if args.show:
                    cv2.imshow("Visual Memory AI - YOLO + ByteTrack", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("Stopped early by user.")
                        break

                frame_index += 1
                if frame_index % 100 == 0:
                    print(f"Processed {frame_index} frames...")

    finally:
        cap.release()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()

    print("\nTracking finished.")
    print(f"Frames processed: {frame_index}")
    print(f"Detection rows: {row_count}")
    print(f"Annotated video: {out_video.resolve()}")
    print(f"Detection CSV: {out_csv.resolve()}")
    print("\nNote: ByteTrack IDs are tracker IDs within this video, not permanent identities across videos.")


if __name__ == "__main__":
    main()
