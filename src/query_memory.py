from pathlib import Path
import pandas as pd

OUTPUT_DIR = Path("outputs")  # FIX: was `path("outputs")` - should be `Path`

MEMORY_FILES = [  # FIX: renamed from Memory_FILES for consistency (optional)
    OUTPUT_DIR / "room_01_memory.csv",
    OUTPUT_DIR / "room_02_memory.csv",
]


def load_memories():
    frames = []
    for file_path in MEMORY_FILES:
        if not file_path.exists():
            print(f"Warning: Memory file not found: {file_path}")
            continue
        df = pd.read_csv(file_path)  # FIX: was outside the loop, only read last file
        frames.append(df)

    if not frames:
        raise FileNotFoundError(  # FIX: was FileExistsError (wrong exception)
            "No memory CSV files found in the outputs folder."
        )

    memories = pd.concat(frames, ignore_index=False)
    memories["event"] = memories["event"].fillna("").astype(str)
    memories["object"] = memories["object"].fillna("").astype(str)
    memories["video_id"] = memories["video_id"].fillna("").astype(str)

    return memories


def answer_question(question, memories):
    q = question.lower().strip()  # FIX: was `question.lower.strip()` (missing parens)
    result = memories.copy()  # FIX: renamed from `results` to `result` consistently

    if "room_01" in q or "room 01" in q:
        result = result[result["video_id"] == "room_01"]
    elif "room_02" in q or "room 02" in q:
        result = result[result["video_id"] == "room_02"]

    # Filter by object name.
    object_names = sorted(
        result["object"].dropna().unique(),  # FIX: was `results` (undefined)
        key=len,
        reverse=True,
    )

    mentioned_objects = [name for name in object_names if name.lower() in q]

    if mentioned_objects:
        result = result[  # FIX: was `results`
            result["object"]
            .str.lower()
            .isin([name.lower() for name in mentioned_objects])  # FIX: was `results`
        ]

    # Filter by event type.
    event_keywords = {
        "first_seen": ["first seen", "first appeared", "appeared"],
        "last_seen": ["last seen", "last appeared", "disappeared"],
        "position_change_observed": [
            "movement",
            "moved",
            "position change",
            "changed position",
        ],
    }

    requested_events = [
        event
        for event, keywords in event_keywords.items()
        if any(keyword in q for keyword in keywords)
    ]

    if requested_events:
        result = result[result["event"].isin(requested_events)]  # FIX: was `results`

    if result.empty:  # FIX: was `results`
        return (
            "No matching memory records were found. "
            "Try an object name such as laptop, phone, book, "
            "mouse, or a room name."
        )

    result = result.sort_values("timestamp_seconds")  # FIX: was `results`

    lines = [
        f"Found {len(result)} matching memory record(s):",  # FIX: was `results`
        "",
    ]

    for _, row in result.iterrows():  # FIX: was `results`
        lines.append(
            f"- Video: {row['video_id']} | "
            f"Object: {row['object']} | "
            f"Event: {row['event']} | "
            f"Time: {row['timestamp']} | "
            f"Zone: {row['zone']} | "
            f"Details: {row['details']}"
        )

    lines.append(
        "\nNote: These are generated observations, not proof "
        "that an object was picked up, placed, or removed."
    )

    return "\n".join(lines)


def main():
    memories = load_memories()

    print(f"Loaded {len(memories)} memory observations.")
    print("Available objects:", ", ".join(sorted(memories["object"].unique())))
    print("\nAsk about your video memories.")
    print("Examples: Which objects were seen in room_02?")
    print("          Show laptop movement")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("Question: ").strip()

        if question.lower() in {"exit", "quit"}:
            break

        if not question:
            continue

        print()
        print(answer_question(question, memories))
        print()


if __name__ == "__main__":
    main()
