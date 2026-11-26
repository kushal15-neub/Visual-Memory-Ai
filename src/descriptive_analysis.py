"""Descriptive statistical analysis for Visual Memory AI.

This module summarizes observed video metadata, frame-level detections,
track/class combinations, and episodic-memory events. It does not calculate
supervised model metrics such as precision, recall, F1, AP/mAP, IDF1, or HOTA.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def _read_csv(path):
    path = Path(path) if path else None
    if not path or not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _video_metadata(record, detections):
    row = {
        "video_id": record.get("video_id", "unknown"),
        "video_type": record.get("type", "Unknown"),
        "file_name": Path(record.get("video_path", "")).name,
        "duration_seconds": np.nan,
        "fps": np.nan,
        "frame_count": np.nan,
        "width": np.nan,
        "height": np.nan,
    }
    try:
        import cv2

        cap = cv2.VideoCapture(str(record.get("video_path", "")))
        if cap.isOpened():
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            row.update(
                {
                    "fps": fps if fps > 0 else np.nan,
                    "frame_count": frames if frames > 0 else np.nan,
                    "width": width if width > 0 else np.nan,
                    "height": height if height > 0 else np.nan,
                    "duration_seconds": (
                        frames / fps if fps > 0 and frames > 0 else np.nan
                    ),
                }
            )
        cap.release()
    except Exception:
        pass

    # Detection CSV metadata is a fallback when the source video is unavailable.
    if not detections.empty:
        for col, target in [("frame_width", "width"), ("frame_height", "height")]:
            if target not in row or pd.isna(row[target]):
                if col in detections:
                    values = pd.to_numeric(detections[col], errors="coerce").dropna()
                    if not values.empty:
                        row[target] = values.mode().iloc[0]
        if "frame_index" in detections:
            values = pd.to_numeric(detections["frame_index"], errors="coerce").dropna()
            if not values.empty and pd.isna(row["frame_count"]):
                row["frame_count"] = int(values.max()) + 1
        if "timestamp_seconds" in detections:
            values = pd.to_numeric(
                detections["timestamp_seconds"], errors="coerce"
            ).dropna()
            if not values.empty and pd.isna(row["duration_seconds"]):
                row["duration_seconds"] = float(values.max())
    return row


def _sample_video_quality(record, max_samples=12):
    """Sample frames uniformly and compute simple brightness/contrast/sharpness descriptors."""
    try:
        import cv2

        cap = cv2.VideoCapture(str(record.get("video_path", "")))
        if not cap.isOpened():
            return []
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            cap.release()
            return []
        indices = np.unique(
            np.linspace(
                0, max(frame_count - 1, 0), num=min(max_samples, frame_count), dtype=int
            )
        )
        rows = []
        for frame_index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rows.append(
                {
                    "video_id": str(record.get("video_id", "unknown")),
                    "frame_index": int(frame_index),
                    "brightness_mean": float(np.mean(gray)),
                    "contrast_std": float(np.std(gray)),
                    "sharpness_laplacian_variance": float(
                        cv2.Laplacian(gray, cv2.CV_64F).var()
                    ),
                }
            )
        cap.release()
        return rows
    except Exception:
        return []


def _numeric_summary(frame, columns):
    rows = []
    for column in columns:
        if column not in frame:
            continue
        values = (
            pd.to_numeric(frame[column], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        if values.empty:
            continue
        modes = values.mode()
        mode_value = modes.iloc[0] if not modes.empty else np.nan
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        mean_value = values.mean()
        rows.append(
            {
                "variable": column,
                "n": int(values.count()),
                "mean": mean_value,
                "median": values.median(),
                "mode": mode_value,
                "minimum": values.min(),
                "q1_25%": q1,
                "q3_75%": q3,
                "iqr": q3 - q1,
                "p5": values.quantile(0.05),
                "p95": values.quantile(0.95),
                "maximum": values.max(),
                "range": values.max() - values.min(),
                "variance_sample": values.var(ddof=1) if len(values) > 1 else np.nan,
                "std_sample": values.std(ddof=1) if len(values) > 1 else np.nan,
                "mean_absolute_deviation": (values - mean_value).abs().mean(),
            }
        )
    return pd.DataFrame(rows)


def build_analysis_bundle(records):
    """Return raw tables and descriptive summaries for the supplied video records."""
    detection_frames = []
    memory_frames = []
    video_rows = []
    quality_rows = []

    for record in records:
        video_id = str(record.get("video_id", "unknown"))
        detections = _read_csv(record.get("tracks_path"))
        memories = _read_csv(record.get("memory_path"))

        if not detections.empty:
            if "video_id" not in detections:
                detections["video_id"] = video_id
            detections["video_id"] = detections["video_id"].fillna(video_id).astype(str)
            detection_frames.append(detections)
        if not memories.empty:
            if "video_id" not in memories:
                memories["video_id"] = video_id
            memories["video_id"] = memories["video_id"].fillna(video_id).astype(str)
            memory_frames.append(memories)
        video_rows.append(_video_metadata(record, detections))
        quality_rows.extend(_sample_video_quality(record))

    detections = (
        pd.concat(detection_frames, ignore_index=True)
        if detection_frames
        else pd.DataFrame()
    )
    memories = (
        pd.concat(memory_frames, ignore_index=True) if memory_frames else pd.DataFrame()
    )
    videos = pd.DataFrame(video_rows)
    frame_quality = pd.DataFrame(quality_rows)

    if not detections.empty:
        for col in [
            "confidence",
            "x1",
            "x2",
            "y1",
            "y2",
            "frame_width",
            "frame_height",
            "timestamp_seconds",
            "frame_index",
            "track_id",
        ]:
            if col in detections:
                detections[col] = pd.to_numeric(detections[col], errors="coerce")
        if {"x1", "x2", "y1", "y2"}.issubset(detections.columns):
            detections["bbox_width_px"] = (detections["x2"] - detections["x1"]).clip(
                lower=0
            )
            detections["bbox_height_px"] = (detections["y2"] - detections["y1"]).clip(
                lower=0
            )
            detections["bbox_area_pixels"] = (
                detections["bbox_width_px"] * detections["bbox_height_px"]
            )
            if {"frame_width", "frame_height"}.issubset(detections.columns):
                frame_area = detections["frame_width"] * detections["frame_height"]
                detections["bbox_area_percent_frame"] = np.where(
                    frame_area > 0,
                    detections["bbox_area_pixels"] / frame_area * 100,
                    np.nan,
                )
        if {"video_id", "track_id", "class_name"}.issubset(detections.columns):
            track_keys = ["video_id", "track_id", "class_name"]
            valid_tracks = detections.dropna(subset=["track_id"]).copy()
            if "timestamp_seconds" in valid_tracks:
                track_stats = valid_tracks.groupby(track_keys, dropna=True)[
                    "timestamp_seconds"
                ].agg(["min", "max"])
                track_stats["visibility_duration_seconds"] = (
                    track_stats["max"] - track_stats["min"]
                ).clip(lower=0)
                detections = detections.merge(
                    track_stats[["visibility_duration_seconds"]].reset_index(),
                    on=track_keys,
                    how="left",
                )

    if not memories.empty:
        for col in ["timestamp_seconds", "track_id"]:
            if col in memories:
                memories[col] = pd.to_numeric(memories[col], errors="coerce")

    # Numeric measures are selected to match what the pipeline actually records.
    numeric_parts = []
    for frame, cols in [
        (
            detections,
            [
                "confidence",
                "bbox_width_px",
                "bbox_height_px",
                "bbox_area_pixels",
                "bbox_area_percent_frame",
                "visibility_duration_seconds",
            ],
        ),
        (videos, ["duration_seconds", "fps", "frame_count", "width", "height"]),
        (memories, ["timestamp_seconds"]),
        (
            frame_quality,
            ["brightness_mean", "contrast_std", "sharpness_laplacian_variance"],
        ),
    ]:
        if not frame.empty:
            numeric_parts.append(frame.reindex(columns=cols))
    numeric_data = pd.concat(numeric_parts, axis=1) if numeric_parts else pd.DataFrame()
    numeric_summary = _numeric_summary(
        numeric_data,
        [
            "confidence",
            "bbox_width_px",
            "bbox_height_px",
            "bbox_area_pixels",
            "bbox_area_percent_frame",
            "visibility_duration_seconds",
            "duration_seconds",
            "fps",
            "frame_count",
            "width",
            "height",
            "timestamp_seconds",
            "brightness_mean",
            "contrast_std",
            "sharpness_laplacian_variance",
        ],
    )

    if not detections.empty and "class_name" in detections:
        class_counts = (
            detections["class_name"]
            .fillna("Unknown")
            .value_counts()
            .rename_axis("object_category")
            .reset_index(name="detection_records")
        )
        total = class_counts["detection_records"].sum()
        class_counts["percentage_of_detection_records"] = (
            class_counts["detection_records"] / total * 100 if total else 0
        )
        if "video_id" in detections:
            per_video_class = (
                detections.groupby(["video_id", "class_name"], dropna=False)
                .size()
                .reset_index(name="detection_records")
            )
        else:
            per_video_class = pd.DataFrame()
    else:
        class_counts = pd.DataFrame(
            columns=[
                "object_category",
                "detection_records",
                "percentage_of_detection_records",
            ]
        )
        per_video_class = pd.DataFrame()

    grouped_numeric_rows = []
    if not detections.empty and "class_name" in detections:
        grouped_columns = [
            col
            for col in [
                "confidence",
                "bbox_area_pixels",
                "bbox_area_percent_frame",
                "visibility_duration_seconds",
            ]
            if col in detections.columns
        ]
        for class_name, group in detections.groupby("class_name", dropna=False):
            grouped_stats = _numeric_summary(group, grouped_columns)
            if not grouped_stats.empty:
                grouped_stats.insert(0, "object_category", str(class_name))
                grouped_numeric_rows.append(grouped_stats)
    class_numeric_summary = (
        pd.concat(grouped_numeric_rows, ignore_index=True)
        if grouped_numeric_rows
        else pd.DataFrame()
    )

    if not memories.empty and "event" in memories:
        event_counts = (
            memories["event"]
            .fillna("Unknown")
            .value_counts()
            .rename_axis("event_type")
            .reset_index(name="memory_events")
        )
        if "object" in memories:
            events_by_object = (
                memories.groupby(["object", "event"], dropna=False)
                .size()
                .reset_index(name="memory_events")
            )
        else:
            events_by_object = pd.DataFrame()
    else:
        event_counts = pd.DataFrame(columns=["event_type", "memory_events"])
        events_by_object = pd.DataFrame()

    if not detections.empty and {"video_id", "track_id", "class_name"}.issubset(
        detections.columns
    ):
        track_counts = detections.dropna(subset=["track_id"])[
            ["video_id", "track_id", "class_name"]
        ].drop_duplicates()
        tracks_per_video = (
            track_counts.groupby("video_id")
            .size()
            .rename("track_class_combinations")
            .reset_index()
        )
    else:
        track_counts = pd.DataFrame(columns=["video_id", "track_id", "class_name"])
        tracks_per_video = pd.DataFrame(
            columns=["video_id", "track_class_combinations"]
        )

    dataset_summary = pd.DataFrame(
        [
            {"measure": "Videos included", "value": len(videos)},
            {"measure": "Frame-level detection records", "value": len(detections)},
            {
                "measure": "Distinct object categories",
                "value": (
                    detections["class_name"].nunique()
                    if "class_name" in detections
                    else 0
                ),
            },
            {"measure": "Track/class combinations", "value": len(track_counts)},
            {"measure": "Episodic memory events", "value": len(memories)},
        ]
    )

    return {
        "videos": videos,
        "frame_quality": frame_quality,
        "detections": detections,
        "memories": memories,
        "dataset_summary": dataset_summary,
        "numeric_summary": numeric_summary,
        "class_numeric_summary": class_numeric_summary,
        "class_counts": class_counts,
        "per_video_class": per_video_class,
        "event_counts": event_counts,
        "events_by_object": events_by_object,
        "track_counts": track_counts,
        "tracks_per_video": tracks_per_video,
    }
