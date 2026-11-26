from pathlib import Path
import pandas as pd

# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"

VIDEOS = ["room_01", "room_02"]

# ==========================================
# 2. EVALUATION FUNCTION
# ==========================================


def evaluate_video(video):

    tracks_path = OUTPUT_DIR / f"{video}_detections_tracks.csv"
    memory_path = OUTPUT_DIR / f"{video}_memory.csv"

    if not tracks_path.exists():
        print(f"Missing detection file: {tracks_path}")
        return None, None

    if not memory_path.exists():
        print(f"Missing memory file: {memory_path}")
        return None, None

    tracks = pd.read_csv(tracks_path)
    memories = pd.read_csv(memory_path)

    # --------------------------------------
    # Detection statistics
    # --------------------------------------

    total_detections = len(tracks)

    detected_objects = sorted(tracks["class_name"].dropna().unique().tolist())

    unique_tracks = tracks[["video_id", "track_id", "class_name"]].drop_duplicates()

    total_unique_tracks = len(unique_tracks)

    # --------------------------------------
    # Memory statistics
    # --------------------------------------

    total_memories = len(memories)

    memory_objects = sorted(memories["object"].dropna().unique().tolist())

    event_counts = memories["event"].value_counts().to_dict()

    # --------------------------------------
    # Compare detection and memory categories
    # --------------------------------------

    detection_set = set(detected_objects)
    memory_set = set(memory_objects)

    missing_from_memory = sorted(detection_set - memory_set)

    memory_without_detection = sorted(memory_set - detection_set)

    categories_match = detection_set == memory_set

    # --------------------------------------
    # Video duration
    # --------------------------------------

    if "timestamp_seconds" in tracks.columns:
        duration = tracks["timestamp_seconds"].max()
    else:
        duration = 0

    # --------------------------------------
    # Results
    # --------------------------------------

    result = {
        "video_id": video,
        "total_detections": total_detections,
        "unique_tracks": total_unique_tracks,
        "detected_categories": len(detected_objects),
        "total_memories": total_memories,
        "memory_categories": len(memory_objects),
        "video_duration_seconds": round(float(duration), 3),
        "categories_match": categories_match,
        "missing_from_memory": ", ".join(missing_from_memory),
        "memory_without_detection": ", ".join(memory_without_detection),
    }

    object_rows = []

    for obj in sorted(detection_set | memory_set):

        detection_count = int((tracks["class_name"] == obj).sum())

        memory_count = int((memories["object"] == obj).sum())

        object_rows.append(
            {
                "video_id": video,
                "object": obj,
                "detection_count": detection_count,
                "memory_count": memory_count,
            }
        )

    print(f"\n========== {video.upper()} ==========")
    print(f"Total detections: {total_detections}")
    print(f"Unique tracks: {total_unique_tracks}")
    print(f"Detected categories: {detected_objects}")
    print(f"Total memories: {total_memories}")
    print(f"Memory categories: {memory_objects}")
    print(f"Event distribution: {event_counts}")
    print(f"Categories match: {categories_match}")

    return result, object_rows


# ==========================================
# 3. EVALUATE BOTH VIDEOS
# ==========================================


def main():

    video_results = []
    object_results = []

    for video in VIDEOS:

        result, objects = evaluate_video(video)

        if result is not None:
            video_results.append(result)
            object_results.extend(objects)

    if not video_results:
        print("No videos were successfully evaluated.")
        return

    # ======================================
    # 4. GENERATE EVALUATION REPORTS
    # ======================================

    video_df = pd.DataFrame(video_results)
    object_df = pd.DataFrame(object_results)

    video_df.to_csv(OUTPUT_DIR / "evaluation_summary.csv", index=False)

    object_df.to_csv(OUTPUT_DIR / "object_evaluation.csv", index=False)

    print("\n================================")
    print("       EVALUATION COMPLETE")
    print("================================")

    print(f"Videos evaluated: {len(video_df)}")
    print(f"Total detections: {video_df['total_detections'].sum()}")
    print(f"Total unique tracks: {video_df['unique_tracks'].sum()}")
    print(f"Total memories: {video_df['total_memories'].sum()}")

    print("\nGenerated files:")
    print("outputs/evaluation_summary.csv")
    print("outputs/object_evaluation.csv")


if __name__ == "__main__":
    main()
