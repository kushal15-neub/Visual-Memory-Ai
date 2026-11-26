"""
Visual Memory AI - Retrieval-Augmented Generation Pipeline

Pipeline:
1. Retrieve relevant episodic memories.
2. Answer exact metadata questions deterministically.
3. Send retrieved context to Llama 3.2 through Ollama.
4. Generate grounded natural-language answers.
"""

import json
import re
import socket
import urllib.request
import urllib.error

from src.retrieve_memory import retrieve_memories

# =========================================================
# 1. OLLAMA CONFIGURATION
# =========================================================

OLLAMA_URL = "http://localhost:11434/api/generate"

MODEL_NAME = "llama3.2:3b"

OLLAMA_TIMEOUT = 180


# =========================================================
# 2. NORMALIZE OBJECT NAMES
# =========================================================


def normalize_object_name(name):

    if not name:
        return ""

    name = str(name).lower().strip()

    aliases = {
        "cellphone": "cell phone",
        "mobile phone": "cell phone",
        "phone": "cell phone",
    }

    return aliases.get(name, name)


# =========================================================
# 3. GET ROOM IDS
# =========================================================


def get_room_ids(memories):

    return sorted(
        {
            memory["metadata"].get("video_id")
            for memory in memories
            if memory["metadata"].get("video_id")
        }
    )


# =========================================================
# 4. ORGANIZE OBJECTS BY ROOM
# =========================================================


def get_objects_by_room(memories):

    objects_by_room = {}

    for memory in memories:

        metadata = memory["metadata"]

        room = metadata.get("video_id")

        obj = metadata.get("object")

        if room and obj:

            obj = normalize_object_name(obj)

            objects_by_room.setdefault(
                room,
                set(),
            ).add(obj)

    return objects_by_room


# =========================================================
# 5. GENERATE ROOM SUMMARY
# =========================================================


def get_room_summary(memories):

    room_ids = get_room_ids(memories)

    objects_by_room = get_objects_by_room(memories)

    summaries = []

    for room in room_ids:

        room_memories = [
            memory for memory in memories if memory["metadata"].get("video_id") == room
        ]

        objects = sorted(objects_by_room.get(room, set()))

        event_counts = {}

        for memory in room_memories:

            event = memory["metadata"].get(
                "event",
                "unknown",
            )

            event_counts[event] = event_counts.get(event, 0) + 1

        event_description = ", ".join(
            f"{event}: {count}" for event, count in sorted(event_counts.items())
        )

        object_description = ", ".join(objects) if objects else "none"

        summaries.append(
            f"{room} contains "
            f"{len(room_memories)} stored memory records. "
            f"Recorded object categories: "
            f"{object_description}. "
            f"Recorded event counts: "
            f"{event_description if event_description else 'none'}."
        )

    if not summaries:

        return "No room information was found " "in the retrieved memories."

    return "\n".join(summaries)


# =========================================================
# 6. IDENTIFY TARGET OBJECT
# =========================================================


def get_target_object(question, memories):

    question_lower = question.lower()

    available_objects = {
        normalize_object_name(memory["metadata"].get("object"))
        for memory in memories
        if memory["metadata"].get("object")
    }

    # Match objects already present in memory.

    for obj in sorted(
        available_objects,
        key=len,
        reverse=True,
    ):

        pattern = r"\b" + re.escape(obj) + r"\b"

        if re.search(pattern, question_lower):

            return obj

    # Match known object names even when no record exists.

    known_objects = [
        "cell phone",
        "laptop",
        "suitcase",
        "mouse",
        "book",
    ]

    for obj in known_objects:

        pattern = r"\b" + re.escape(obj) + r"\b"

        if re.search(pattern, question_lower):

            return obj

    # Fallback for questions such as:
    # Was a chair detected?

    match = re.search(
        r"\b(?:was|were|is|are)\s+"
        r"(?:(?:a|an|the)\s+)?"
        r"([a-z][a-z -]*?)\s+"
        r"(?:detected|seen)\b",
        question_lower,
    )

    if match:

        return normalize_object_name(match.group(1).strip())

    return None


# =========================================================
# 7. BUILD OBJECT INVENTORY ANSWER
# =========================================================


def get_object_inventory_answer(memories):

    objects_by_room = get_objects_by_room(memories)

    if not objects_by_room:

        return "No object categories were found in the stored memories."

    all_objects = sorted(
        {obj for objects in objects_by_room.values() for obj in objects}
    )

    parts = []

    parts.append(
        "The unique object categories recorded across "
        "the retrieved videos are: " + ", ".join(all_objects) + "."
    )

    for room in sorted(objects_by_room):

        objects = sorted(objects_by_room[room])

        parts.append(f"In {room}: {', '.join(objects)}.")

    parts.append(
        "These are unique object categories, " "not counts of unique physical objects."
    )

    return "\n".join(parts)


# =========================================================
# 8. BUILD CHRONOLOGICAL OBJECT TIMELINE
# =========================================================


def get_object_timeline(
    target_object,
    memories,
):
    """
    Generate a chronological history for an object category.

    The answer includes:
        - Video ID
        - Timestamp
        - Event type
        - Image zone
        - Track ID

    Track IDs are tracker IDs, not permanent object identities.
    """

    matching_events = []

    for memory in memories:

        metadata = memory["metadata"]

        obj = normalize_object_name(metadata.get("object", ""))

        if obj != target_object:
            continue

        timestamp = metadata.get("timestamp_seconds")

        if timestamp is None:
            continue

        matching_events.append(metadata)

    matching_events.sort(
        key=lambda item: (
            str(item.get("video_id", "")),
            float(item.get("timestamp_seconds", 0)),
            str(item.get("track_id", "")),
        )
    )

    if not matching_events:

        return f"No stored event records were found " f"for {target_object}."

    lines = []

    lines.append(f"Chronological memory timeline for {target_object}:")

    current_video = None

    for metadata in matching_events:

        video_id = metadata.get(
            "video_id",
            "unknown video",
        )

        timestamp = float(metadata.get("timestamp_seconds", 0))

        event = metadata.get(
            "event",
            "unknown event",
        )

        zone = metadata.get(
            "zone",
            "unknown zone",
        )

        track_id = metadata.get(
            "track_id",
            "unknown",
        )

        if video_id != current_video:

            lines.append("")
            lines.append(f"{video_id}:")

            current_video = video_id

        lines.append(
            f"- {timestamp:.3f} seconds: "
            f"{event}; "
            f"image zone: {zone}; "
            f"track ID: {track_id}."
        )

    lines.append("")

    lines.append(
        "Interpretation: position_change_observed means "
        "the detected image position changed. It does not "
        "prove that a person physically picked up or moved "
        "the object. Image zones are approximate frame regions."
    )

    return "\n".join(lines)


# =========================================================
# 9. GENERATE DETERMINISTIC ANSWERS
# =========================================================


def get_deterministic_answer(
    question,
    memories,
):

    question_lower = question.lower()

    objects_by_room = get_objects_by_room(memories)

    room_ids = get_room_ids(memories)

    target_object = get_target_object(
        question,
        memories,
    )

    # -----------------------------------------------------
    # 9.1 COMPARE OBJECTS BETWEEN ROOMS
    # -----------------------------------------------------

    comparison_words = [
        "both",
        "between",
        "common",
        "shared",
        "same objects",
        "compare",
        "comparison",
    ]

    if len(room_ids) >= 2 and any(word in question_lower for word in comparison_words):

        room_object_sets = [objects_by_room.get(room, set()) for room in room_ids]

        common_objects = set.intersection(*room_object_sets)

        if common_objects:

            names = ", ".join(sorted(common_objects))

            return (
                f"The object categories detected in all "
                f"retrieved rooms are: {names}."
            )

        return "No common object categories were found " "in the stored memories."

    # -----------------------------------------------------
    # 9.2 OBJECT INVENTORY
    # -----------------------------------------------------

    inventory_phrases = [
        "which objects",
        "what objects",
        "list objects",
        "list all objects",
        "objects were seen",
        "objects were detected",
        "object inventory",
        "all detected objects",
    ]

    if any(phrase in question_lower for phrase in inventory_phrases):

        return get_object_inventory_answer(memories)

    # -----------------------------------------------------
    # 9.3 FIRST-SEEN AND LAST-SEEN QUESTIONS
    # -----------------------------------------------------

    if target_object and ("first" in question_lower or "last" in question_lower):

        if "first" in question_lower:

            requested_event = "first_seen"
            event_label = "first seen"

        else:

            requested_event = "last_seen"
            event_label = "last seen"

        matching_events = []

        for memory in memories:

            metadata = memory["metadata"]

            obj = normalize_object_name(metadata.get("object", ""))

            event = metadata.get("event")

            if obj == target_object and event == requested_event:

                matching_events.append(metadata)

        matching_events.sort(
            key=lambda item: (
                str(item.get("video_id", "")),
                float(item.get("timestamp_seconds", 0)),
            )
        )

        if not matching_events:

            return f"No {requested_event} record for " f"{target_object} was found."

        details = []

        for metadata in matching_events:

            room = metadata.get(
                "video_id",
                "unknown video",
            )

            timestamp = float(metadata.get("timestamp_seconds", 0))

            zone = metadata.get(
                "zone",
                "unknown zone",
            )

            details.append(f"{room}: {timestamp:.3f} seconds, " f"image zone {zone}")

        return f"The {target_object} was {event_label} at: " + "; ".join(details) + "."

    # -----------------------------------------------------
    # 9.4 OBJECT HISTORY / TIMELINE
    # -----------------------------------------------------

    timeline_phrases = [
        "over time",
        "timeline",
        "history",
        "sequence",
        "what happened to",
        "events of",
        "changes over time",
        "how did",
    ]

    if target_object and any(phrase in question_lower for phrase in timeline_phrases):

        return get_object_timeline(
            target_object,
            memories,
        )

    # -----------------------------------------------------
    # 9.5 OBJECT LOCATION QUESTIONS
    # -----------------------------------------------------

    if "where" in question_lower and target_object:

        events = []

        for memory in memories:

            metadata = memory["metadata"]

            obj = normalize_object_name(metadata.get("object", ""))

            if obj != target_object:
                continue

            zone = metadata.get("zone")

            timestamp = metadata.get("timestamp_seconds")

            room = metadata.get("video_id")

            if zone is not None and timestamp is not None:

                events.append(
                    (
                        room,
                        float(timestamp),
                        zone,
                    )
                )

        events.sort(
            key=lambda item: (
                str(item[0] or ""),
                item[1],
            )
        )

        if events:

            details = []

            for room, timestamp, zone in events:

                details.append(f"{room}: {zone} at " f"{timestamp:.3f} seconds")

            return (
                f"The {target_object} was recorded "
                f"at these image zones and times: " + "; ".join(details) + "."
            )

        return f"No location information was found " f"for {target_object}."

    # -----------------------------------------------------
    # 9.6 CHECK OBJECT DETECTION
    # -----------------------------------------------------

    if target_object and any(word in question_lower for word in ["detected", "seen"]):

        detected_rooms = []

        for room, objects in objects_by_room.items():

            if target_object in objects:

                detected_rooms.append(room)

        if detected_rooms:

            return (
                f"A {target_object} detection record "
                f"was found in: " + ", ".join(sorted(detected_rooms)) + "."
            )

        return (
            f"No {target_object} detection record "
            f"was found in the retrieved memories."
        )

    # -----------------------------------------------------
    # No deterministic answer found.
    # Send the question to Llama.
    # -----------------------------------------------------

    return None


# =========================================================
# 10. PREPARE CHRONOLOGICAL MEMORY CONTEXT
# =========================================================


def prepare_memory_context(memories):

    sorted_memories = sorted(
        memories,
        key=lambda memory: (
            str(
                memory["metadata"].get(
                    "video_id",
                    "",
                )
            ),
            float(
                memory["metadata"].get(
                    "timestamp_seconds",
                    0,
                )
                or 0
            ),
            int(
                memory["metadata"].get(
                    "frame_index",
                    0,
                )
                or 0
            ),
        ),
    )

    context_lines = []

    for index, memory in enumerate(
        sorted_memories,
        start=1,
    ):

        metadata = memory["metadata"]

        context_lines.append(f"""
Memory {index}
ID: {memory['id']}
Description: {memory['document']}
Video: {metadata.get('video_id', 'unknown')}
Object: {metadata.get('object', 'unknown')}
Event: {metadata.get('event', 'unknown')}
Timestamp: {metadata.get('timestamp_seconds', 'unknown')}
Image zone: {metadata.get('zone', 'unknown')}
Track ID: {metadata.get('track_id', 'unknown')}
Frame index: {metadata.get('frame_index', 'unknown')}
""")

    return "\n".join(context_lines)


# =========================================================
# 11. BUILD LLAMA PROMPT
# =========================================================


def build_prompt(question, context):

    return f"""
You are Visual Memory AI, a careful video memory analysis assistant.

Your task is to answer the user's question using ONLY the
retrieved episodic video memories.

IMPORTANT RULES:

1. Never invent objects, events, actions, locations or timestamps.

2. Use only information explicitly available in the memory context.

3. For summary questions, consider records from every video
   included in the context.

4. For object-history questions, examine all retrieved records
   for the requested object.

5. Present event sequences in chronological order within each video.

6. Include timestamps, event types, video IDs and image zones
   when they are available.

7. A first_seen event means the object was first recorded
   by the tracking system.

8. A last_seen event means the object was last recorded
   by the tracking system.

9. A position_change_observed event means that a change in
   detected image position was recorded.

10. A position_change_observed event does NOT prove that
    a person picked up, carried or physically moved the object.

11. Image zones such as top_center, middle_right and
    middle_center are approximate regions of a video frame.
    They are not real-world locations such as a desk or floor.

12. ByteTrack track IDs are tracking identifiers.
    Do not claim they are permanent real-world object identities.

13. Distinguish object categories from counts of physical objects.

14. If the memories do not provide enough information,
    clearly state the limitation.

15. Do not claim that an object was absent from the real room
    merely because it was not detected.

ANSWER STYLE:

- Answer the question directly.
- Use clear paragraphs or bullet points.
- For event histories, list events chronologically.
- For summaries, mention the videos, object categories
  and recorded event types.
- Do not confuse the number of memory records with
  the number of physical objects.
- End with a short, evidence-based conclusion.

RETRIEVED VIDEO MEMORIES:

{context}

USER QUESTION:

{question}

ANSWER:
"""


# =========================================================
# 12. GENERATE ANSWER USING LLAMA AND OLLAMA
# =========================================================


def generate_answer(question, memories):

    if not memories:

        return "I could not find any relevant video memories."

    # -----------------------------------------------------
    # STEP 1: TRY DETERMINISTIC ANSWER
    # -----------------------------------------------------

    deterministic_answer = get_deterministic_answer(
        question,
        memories,
    )

    if deterministic_answer:

        return deterministic_answer

    # -----------------------------------------------------
    # STEP 2: PREPARE MEMORY CONTEXT
    # -----------------------------------------------------

    context = prepare_memory_context(memories)

    prompt = build_prompt(
        question,
        context,
    )

    # -----------------------------------------------------
    # STEP 3: PREPARE OLLAMA REQUEST
    # -----------------------------------------------------

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,
        },
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
        },
        method="POST",
    )

    # -----------------------------------------------------
    # STEP 4: GENERATE ANSWER
    # -----------------------------------------------------

    try:

        with urllib.request.urlopen(
            request,
            timeout=OLLAMA_TIMEOUT,
        ) as response:

            result = json.loads(response.read().decode("utf-8"))

        answer = result.get(
            "response",
            "",
        ).strip()

        if not answer:

            return (
                "The language model returned an empty answer. "
                "The retrieved memories are still available."
            )

        return answer

    except (
        TimeoutError,
        socket.timeout,
        urllib.error.URLError,
    ) as error:

        return (
            "Ollama did not respond or could not be reached. "
            "The retrieved memories are still available. "
            "Check whether Ollama is running. "
            f"Details: {error}"
        )

    except (
        KeyError,
        json.JSONDecodeError,
    ) as error:

        return f"Could not process Ollama response: {error}"


# =========================================================
# 13. MAIN RAG APPLICATION
# =========================================================


def main():

    print("\n========== VISUAL MEMORY AI: RAG SYSTEM ==========")

    print("Model:", MODEL_NAME)

    print("\nAvailable retrieval scope: ALL VIDEOS")

    while True:

        question = input("\nAsk about your video memories (or type exit): ")

        if question.lower().strip() == "exit":

            print("Exiting RAG system.")
            break

        if not question.strip():

            print("Please enter a question.")
            continue

        # -------------------------------------------------
        # STEP 1: RETRIEVE MEMORIES
        # -------------------------------------------------

        memories = retrieve_memories(
            question,
            top_k=5,
        )

        if not memories:

            print("\nNo relevant memories were retrieved.")

            continue

        # -------------------------------------------------
        # STEP 2: GENERATE ANSWER
        # -------------------------------------------------

        print("\nGenerating answer...")

        answer = generate_answer(
            question,
            memories,
        )

        # -------------------------------------------------
        # STEP 3: DISPLAY ANSWER
        # -------------------------------------------------

        print("\n========== RAG ANSWER ==========")

        print(answer)

        print("================================")


# =========================================================
# 14. RUN APPLICATION
# =========================================================

if __name__ == "__main__":

    main()
