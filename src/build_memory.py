"""
Build an observation/event timeline from YOLO + ByteTrack output.

Creates evidence-backed events:
- first_seen
- position_change_observed
- last_seen

Groups observations by video, track ID, and class name to prevent
different detected classes from being merged into one memory group.

It does NOT infer actions such as picked_up or placed.
"""

from pathlib import Path
import argparse

import pandas as pd


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--tracks", required=True, help="Detection/tracking CSV from detect_track.py"
    )

    parser.add_argument(
        "--out",
        default="outputs",
        help="Directory where the memory timeline will be saved",
    )

    parser.add_argument(
        "--zone-change-pixels",
        type=float,
        default=80.0,
        help="Center displacement threshold in pixels",
    )

    args = parser.parse_args()

    # --------------------------------------------------
    # 1. Check input and output paths
    # --------------------------------------------------

    tracks_path = Path(args.tracks)

    if not tracks_path.exists():
        raise FileNotFoundError(f"Tracking CSV not found: {tracks_path}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 2. Load tracking data
    # --------------------------------------------------

    df = pd.read_csv(tracks_path)

    required = {
        "video_id",
        "timestamp",
        "timestamp_seconds",
        "class_name",
        "track_id",
        "center_x",
        "center_y",
        "zone",
    }

    missing = sorted(required - set(df.columns))

    if missing:
        raise ValueError(f"Tracking CSV missing columns: {missing}")

    # Remove observations without a tracking ID
    df = df.dropna(subset=["track_id"]).copy()

    if df.empty:
        print("No rows with a ByteTrack ID were found; " "memory timeline not created.")
        return

    df["track_id"] = df["track_id"].astype(int)

    # Ensure timestamps and coordinates are numeric
    numeric_columns = ["timestamp_seconds", "center_x", "center_y"]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=numeric_columns + ["class_name"])

    # Sort observations
    df = df.sort_values(["video_id", "track_id", "class_name", "timestamp_seconds"])

    # --------------------------------------------------
    # 3. Generate episodic memory events
    # --------------------------------------------------

    events = []

    # IMPORTANT:
    # Group by class_name as well as track_id.
    # This prevents cell phone and mouse observations
    # from being merged when they share a tracking ID.

    grouped = df.groupby(["video_id", "track_id", "class_name"], sort=False)

    for (video_id, track_id, class_name), group in grouped:

        group = group.sort_values("timestamp_seconds")

        first = group.iloc[0]
        last = group.iloc[-1]

        base = {"video_id": video_id, "track_id": track_id, "object": class_name}

        # --------------------------------------------------
        # 3A. First seen event
        # --------------------------------------------------

        events.append(
            {
                **base,
                "timestamp": first["timestamp"],
                "timestamp_seconds": first["timestamp_seconds"],
                "event": "first_seen",
                "zone": first["zone"],
                "details": (
                    "First observation of this class " "for this track in this video"
                ),
            }
        )

        # --------------------------------------------------
        # 3B. Position change events
        # --------------------------------------------------

        previous = None

        for _, row in group.iterrows():

            if previous is not None:

                dx = float(row["center_x"]) - float(previous["center_x"])

                dy = float(row["center_y"]) - float(previous["center_y"])

                displacement = (dx * dx + dy * dy) ** 0.5

                zone_changed = row["zone"] != previous["zone"]

                if zone_changed or displacement >= args.zone_change_pixels:

                    events.append(
                        {
                            **base,
                            "timestamp": row["timestamp"],
                            "timestamp_seconds": row["timestamp_seconds"],
                            "event": "position_change_observed",
                            "zone": row["zone"],
                            "details": (
                                f"Image-center displacement="
                                f"{displacement:.1f}px; "
                                f"previous_zone={previous['zone']}"
                            ),
                        }
                    )

            previous = row

        # --------------------------------------------------
        # 3C. Last seen event
        # --------------------------------------------------

        events.append(
            {
                **base,
                "timestamp": last["timestamp"],
                "timestamp_seconds": last["timestamp_seconds"],
                "event": "last_seen",
                "zone": last["zone"],
                "details": (
                    "Last observation of this class " "for this track in this video"
                ),
            }
        )

    # --------------------------------------------------
    # 4. Save memory timeline
    # --------------------------------------------------

    if not events:
        print("No memory events were generated.")
        return

    memory = pd.DataFrame(events)

    memory = memory.sort_values(["video_id", "timestamp_seconds"]).reset_index(
        drop=True
    )

    output = out_dir / "generated_memory_timeline.csv"

    memory.to_csv(output, index=False)

    print(f"\nSaved {len(memory)} memory observations to:" f"\n{output.resolve()}")

    # --------------------------------------------------
    # 5. Display event statistics
    # --------------------------------------------------

    print("\nEvent counts:")

    print(memory.groupby("event").size().sort_values(ascending=False).to_string())

    print("\nObject counts:")

    print(memory.groupby("object").size().sort_values(ascending=False).to_string())

    print("\nTrack and class grouping:")

    print(memory.groupby(["track_id", "object"]).size().to_string())

    print(
        "\nCaution: zones are coarse image regions, "
        "not real-world labels like desk/table/floor."
    )

    print(
        "A position change does not by itself prove "
        "that an object was picked up or placed."
    )


if __name__ == "__main__":
    main()
