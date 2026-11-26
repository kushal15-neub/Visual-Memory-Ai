"""Validate and summarize the event CSV supplied with Visual Memory AI."""

from pathlib import Path
import argparse
import pandas as pd

REQUIRED_COLUMNS = ["video_id", "timestamp", "object", "object_id", "location", "event"]


def timestamp_to_seconds(value):
    """Convert HH:MM:SS or HH:MM:SS.sss to seconds."""
    parts = str(value).strip().split(":")
    if len(parts) != 3:
        raise ValueError(
            f"Unexpected timestamp {value!r}. Expected HH:MM:SS or HH:MM:SS.sss."
        )
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default="data/events/visual_memory_demo_events_575.csv",
        help="Path to event CSV",
    )
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV not found: {csv_path}\n"
            "Put your event CSV in data/events/ or pass --csv with its path."
        )

    df = pd.read_csv(csv_path)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV is missing required columns: {missing_cols}")

    print("\n=== DATASET VALIDATION ===")
    print(f"File: {csv_path}")
    print(f"Rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    print(f"Unique video IDs: {df['video_id'].nunique()}")
    print(f"Object categories: {df['object'].nunique()}")
    print("\nMissing values:")
    print(df[REQUIRED_COLUMNS].isna().sum().to_string())

    df["timestamp_seconds"] = df["timestamp"].apply(timestamp_to_seconds)
    for col in ["video_id", "object", "object_id", "location", "event"]:
        df[col] = df[col].astype(str).str.strip()
    df["object"] = df["object"].str.lower()
    df["location"] = df["location"].str.lower()
    df["event"] = df["event"].str.lower()

    # IDs can legitimately restart in a different video; preserve original ID and
    # add a composite key to avoid treating separate videos as the same track.
    df["video_object_key"] = df["video_id"].astype(str) + "::" + df["object_id"].astype(str)
    df = df.sort_values(["video_id", "timestamp_seconds"]).reset_index(drop=True)

    df.to_csv(out_dir / "cleaned_event_memory.csv", index=False)
    df.groupby("object").size().rename("event_count").reset_index().to_csv(
        out_dir / "object_summary.csv", index=False
    )
    df.groupby("event").size().rename("event_count").reset_index().to_csv(
        out_dir / "event_summary.csv", index=False
    )
    df.groupby("video_id").size().rename("event_count").reset_index().to_csv(
        out_dir / "video_summary.csv", index=False
    )

    print("\n=== Object event counts ===")
    print(df.groupby("object").size().sort_values(ascending=False).to_string())
    print("\n=== Event counts ===")
    print(df.groupby("event").size().sort_values(ascending=False).to_string())
    print(f"\nSaved cleaned data and summaries in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
