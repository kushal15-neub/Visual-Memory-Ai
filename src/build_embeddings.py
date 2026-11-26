"""Generate OpenCLIP embeddings for one video and store them in ChromaDB."""

from pathlib import Path
import argparse

import cv2
import chromadb
import open_clip
import pandas as pd
import torch

from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
DB_DIR = ROOT / "outputs" / "chroma_db"


def process_video(video_path, tracks_path, memory_path, video_id, output_dir):
    video_path = Path(video_path)
    tracks_path = Path(tracks_path)
    memory_path = Path(memory_path)
    output_dir = Path(output_dir)

    for path in [video_path, tracks_path, memory_path]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    memories = pd.read_csv(memory_path)
    tracks = pd.read_csv(tracks_path)

    required_memory = {
        "video_id",
        "track_id",
        "object",
        "timestamp_seconds",
        "event",
        "zone",
    }
    required_tracks = {
        "video_id",
        "frame_index",
        "timestamp_seconds",
        "track_id",
        "class_name",
        "x1",
        "y1",
        "x2",
        "y2",
    }

    if missing := required_memory - set(memories.columns):
        raise ValueError(f"Memory CSV missing columns: {sorted(missing)}")

    if missing := required_tracks - set(tracks.columns):
        raise ValueError(f"Tracking CSV missing columns: {sorted(missing)}")

    memories = memories.dropna(
        subset=["track_id", "timestamp_seconds", "object"]
    ).copy()
    tracks = tracks.dropna(
        subset=[
            "track_id",
            "timestamp_seconds",
            "frame_index",
            "class_name",
            "x1",
            "y1",
            "x2",
            "y2",
        ]
    ).copy()

    memories["track_id"] = memories["track_id"].astype(int)
    tracks["track_id"] = tracks["track_id"].astype(int)

    memories["timestamp_seconds"] = pd.to_numeric(
        memories["timestamp_seconds"], errors="coerce"
    )
    tracks["timestamp_seconds"] = pd.to_numeric(
        tracks["timestamp_seconds"], errors="coerce"
    )

    memories = memories.dropna(subset=["timestamp_seconds"])
    tracks = tracks.dropna(subset=["timestamp_seconds"])

    # Only process records belonging to this video.
    memories = memories[memories["video_id"].astype(str) == video_id]
    tracks = tracks[tracks["video_id"].astype(str) == video_id]

    if memories.empty:
        raise ValueError("No valid memory events found for this video.")

    if tracks.empty:
        raise ValueError("No valid tracking detections found for this video.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading OpenCLIP on {device}...")

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai"
    )
    model = model.to(device)
    model.eval()

    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_or_create_collection(
        name="visual_memories",
        metadata={"hnsw:space": "cosine"},
    )

    crop_dir = output_dir / "object_crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    ids = []
    embeddings = []
    documents = []
    metadatas = []
    skipped = 0

    try:
        for index, memory in tqdm(
            memories.iterrows(),
            total=len(memories),
            desc=f"Embedding {video_id}",
        ):
            track_id = int(memory["track_id"])
            timestamp = float(memory["timestamp_seconds"])
            object_name = str(memory["object"])

            candidates = tracks[
                (tracks["track_id"] == track_id)
                & (tracks["class_name"].astype(str) == object_name)
            ].copy()

            if candidates.empty:
                skipped += 1
                continue

            candidates["time_difference"] = (
                candidates["timestamp_seconds"] - timestamp
            ).abs()

            detection = candidates.sort_values("time_difference").iloc[0]

            frame_index = int(detection["frame_index"])
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = cap.read()

            if not success:
                skipped += 1
                continue

            height, width = frame.shape[:2]

            x1 = max(0, int(detection["x1"]))
            y1 = max(0, int(detection["y1"]))
            x2 = min(width, int(detection["x2"]))
            y2 = min(height, int(detection["y2"]))

            if x2 <= x1 or y2 <= y1:
                skipped += 1
                continue

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                skipped += 1
                continue

            crop_path = crop_dir / f"event_{index}.jpg"
            if not cv2.imwrite(str(crop_path), crop):
                skipped += 1
                continue

            rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb_crop)
            tensor = preprocess(image).unsqueeze(0).to(device)

            with torch.no_grad():
                features = model.encode_image(tensor)
                features = features / features.norm(dim=-1, keepdim=True)

            embedding = features.cpu().numpy()[0].astype(float)

            event = str(memory["event"])
            zone = str(memory["zone"])

            document = (
                f"A {object_name} in video {video_id}. "
                f"Event: {event}. "
                f"Image zone: {zone}. "
                f"Timestamp: {timestamp:.3f} seconds."
            )

            memory_id = f"{video_id}_event_{index}"

            ids.append(memory_id)
            embeddings.append(embedding.tolist())
            documents.append(document)
            metadatas.append(
                {
                    "video_id": video_id,
                    "track_id": str(track_id),
                    "object": object_name,
                    "event": event,
                    "zone": zone,
                    "timestamp_seconds": timestamp,
                    "frame_index": frame_index,
                    "image_path": str(crop_path.resolve()),
                }
            )

    finally:
        cap.release()

    if not ids:
        raise RuntimeError(
            "No embeddings were generated. Check the video, tracking CSV, "
            "memory CSV, and object crops."
        )

    # Unique IDs prevent overwriting other videos' memories.
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )

    print("\nEmbedding generation completed.")
    print("Video ID:", video_id)
    print("Stored embeddings:", len(ids))
    print("Skipped events:", skipped)
    print("Total ChromaDB records:", collection.count())
    print("Database:", DB_DIR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--tracks", required=True)
    parser.add_argument("--memory", required=True)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    process_video(
        video_path=args.video,
        tracks_path=args.tracks,
        memory_path=args.memory,
        video_id=args.video_id,
        output_dir=args.out,
    )


if __name__ == "__main__":
    main()
