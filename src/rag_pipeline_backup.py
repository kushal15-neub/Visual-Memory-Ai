import json
import re
import socket
import urllib.request
import urllib.error

from src.retrieve_memory import (
    retrieve_memories,
    extract_object_names,
)

# =========================================================
# 1. OLLAMA CONFIGURATION
# =========================================================

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:3b"


# =========================================================
# 2. NORMALIZE OBJECT NAMES
# =========================================================


def normalize_object_name(name):

    name = str(name).lower().strip()

    aliases = {
        "cellphone": "cell phone",
        "mobile phone": "cell phone",
        "smartphone": "cell phone",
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

        metadata = memory.get("metadata", {})

        room = metadata.get("video_id")
        obj = metadata.get("object")

        if room and obj:

            obj = normalize_object_name(obj)

            objects_by_room.setdefault(room, set()).add(obj)

    return objects_by_room


# =========================================================
# 5. GENERATE ROOM SUMMARIES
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
            f"{room} contains {len(room_memories)} stored "
            f"memory records. "
            f"Recorded object categories: {object_description}. "
            f"Recorded event counts: "
            f"{event_description if event_description else 'none'}."
        )

    if not summaries:

        return "No room information was found in the retrieved memories."

    return " ".join(summaries)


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

    # First check objects present in the retrieved memories.
    for obj in sorted(
        available_objects,
        key=len,
        reverse=True,
    ):

        if re.search(
            r"\b" + re.escape(obj) + r"\b",
            question_lower,
        ):

            return obj

    # Then check the supported object aliases.
    extracted_objects = extract_object_names(question)

    if extracted_objects:

        return normalize_object_name(extracted_objects[0])

    # Identify an object in questions such as:
    # "Was a keyboard detected?"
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
# 7. OBJECT INVENTORY
# =========================================================


def get_object_inventory_answer(memories):

    objects_by_room = get_objects_by_room(memories)

    all_objects = set()

    for objects in objects_by_room.values():
        all_objects.update(objects)

    if not all_objects:

        return "No object categories were found in the stored memories."

    object_names = sorted(all_objects)

    room_descriptions = []

    for room, objects in sorted(objects_by_room.items()):

        room_descriptions.append(f"{room}: {', '.join(sorted(objects))}")

    answer = (
        "The unique object categories found across the retrieved "
        "video memories are: "
        f"{', '.join(object_names)}."
    )

    if room_descriptions:

        answer += " Breakdown by video: " + "; ".join(room_descriptions) + "."

    return answer


# =========================================================
# 8. OBJECT EVENT TIMELINE
# =========================================================


def get_object_timeline_answer(target_object, memories):

    events = []

    for memory in memories:

        metadata = memory.get("metadata", {})

        obj = normalize_object_name(metadata.get("object", ""))

        if obj != target_object:
            continue

        try:
            timestamp = float(metadata.get("timestamp_seconds", 0) or 0)
        except (TypeError, ValueError):
            timestamp = 0.0

        events.append(
            {
                "room": metadata.get("video_id", "unknown video"),
                "timestamp": timestamp,
                "event": metadata.get("event", "unknown event"),
                "zone": metadata.get("zone", "unknown zone"),
            }
        )

    events.sort(
        key=lambda item: (
            str(item["room"]),
            item["timestamp"],
        )
    )

    if not events:

        return f"No recorded event history was found for " f"{target_object}."

    lines = []

    current_room = None

    for event in events:

        if event["room"] != current_room:

            current_room = event["room"]

            lines.append(f"{current_room}:")

        lines.append(
            f"- At {event['timestamp']:.3f} seconds: "
            f"{event['event']} "
            f"(image zone: {event['zone']})."
        )

    answer = f"Chronological event history for the {target_object}:\n" + "\n".join(
        lines
    )

    answer += (
        f"\n\nTotal recorded events: {len(events)}. "
        "These entries describe stored observations. "
        "A position_change_observed event indicates a change "
        "in detected image position; it does not prove that "
        "the object was physically picked up or moved."
    )

    return answer


# =========================================================
# 9. GENERATE DETERMINISTIC ANSWERS
# =========================================================


def get_deterministic_answer(question, memories):

    question_lower = question.lower()

    objects_by_room = get_objects_by_room(memories)

    room_ids = get_room_ids(memories)

    target_object = get_target_object(
        question,
        memories,
    )

    # -----------------------------------------------------
    # 9.1 Object-specific chronological history FIRST
    # -----------------------------------------------------

    timeline_phrases = [
        "over time",
        "timeline",
        "history",
        "chronological",
        "sequence",
        "event sequence",
        "what happened to",
        "changes over time",
        "recorded history",
        "history of",
    ]

    asks_for_timeline = any(phrase in question_lower for phrase in timeline_phrases)

    if target_object and asks_for_timeline:

        return get_object_timeline_answer(
            target_object,
            memories,
        )

    # Also treat direct "what happened to the object" as a timeline.
    if target_object and "what happened to" in question_lower:

        return get_object_timeline_answer(
            target_object,
            memories,
        )

    # -----------------------------------------------------
    # 9.2 First-seen and last-seen events
    # -----------------------------------------------------

    if target_object and ("first" in question_lower or "last" in question_lower):

        requested_event = None

        if "first" in question_lower:

            requested_event = "first_seen"

        elif "last" in question_lower:

            requested_event = "last_seen"

        matching_events = []

        for memory in memories:

            metadata = memory.get("metadata", {})

            obj = normalize_object_name(metadata.get("object", ""))

            event = metadata.get("event")

            if obj == target_object and event == requested_event:

                matching_events.append(metadata)

        if matching_events:

            matching_events.sort(
                key=lambda item: (
                    str(item.get("video_id", "")),
                    float(item.get("timestamp_seconds", 0) or 0),
                )
            )

            details = []

            for metadata in matching_events:

                room = metadata.get(
                    "video_id",
                    "unknown video",
                )

                timestamp = float(metadata.get("timestamp_seconds", 0) or 0)

                zone = metadata.get(
                    "zone",
                    "unknown zone",
                )

                details.append(
                    f"{room}: {timestamp:.3f} seconds, " f"image zone {zone}"
                )

            event_label = (
                "first seen" if requested_event == "first_seen" else "last seen"
            )

            return (
                f"The {target_object} was {event_label} at: " + "; ".join(details) + "."
            )

        return (
            f"No {requested_event} record for "
            f"{target_object} was found in the retrieved memories."
        )

    # -----------------------------------------------------
    # 9.3 Find object locations
    # -----------------------------------------------------

    if "where" in question_lower and target_object:

        events = []

        for memory in memories:

            metadata = memory.get("metadata", {})

            obj = normalize_object_name(metadata.get("object", ""))

            if obj == target_object:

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

                details.append(f"{room}: {zone} at {timestamp:.3f} seconds")

            return (
                f"The {target_object} was recorded at these "
                "image zones and times: " + "; ".join(details) + "."
            )

    # -----------------------------------------------------
    # 9.4 Compare objects between videos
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
                f"selected videos ({' and '.join(room_ids)}) "
                f"are: {names}."
            )

        return "No common object categories were found " "in the stored memories."

    # -----------------------------------------------------
    # 9.5 Object inventory across all videos or one room
    # -----------------------------------------------------

    inventory_phrases = [
        "which objects",
        "what objects",
        "list objects",
        "list all objects",
        "object inventory",
        "objects were seen",
        "objects were detected",
        "what is present",
        "what are present",
    ]

    asks_inventory = any(phrase in question_lower for phrase in inventory_phrases)

    if asks_inventory:

        if len(room_ids) == 1:

            room = room_ids[0]

            objects = sorted(objects_by_room.get(room, set()))

            if objects:

                return (
                    f"The unique object categories recorded "
                    f"in {room} are: {', '.join(objects)}."
                )

            return f"No object records were found in {room}."

        return get_object_inventory_answer(memories)

    # -----------------------------------------------------
    # 9.6 General summaries AFTER specific questions
    # -----------------------------------------------------

    summary_words = [
        "describe",
        "summarize",
        "summary",
        "overview",
        "overall activity",
        "recorded activity",
        "recorded activities",
        "what happened",
        "events recorded",
        "recorded events",
        "all events",
        "all activities",
    ]

    if any(word in question_lower for word in summary_words):

        return get_room_summary(memories)

    # -----------------------------------------------------
    # 9.7 Check object detection
    # -----------------------------------------------------

    if (
        target_object
        and any(word in question_lower for word in ["detected", "seen"])
        and len(room_ids) == 1
    ):

        room = room_ids[0]

        detected_objects = objects_by_room.get(
            room,
            set(),
        )

        if target_object not in detected_objects:

            return (
                f"No {target_object} detection record was found "
                f"in the stored memories for {room}."
            )

        return (
            f"A {target_object} detection record was found "
            f"in the stored memories for {room}."
        )

    return None


# =========================================================
# 10. PREPARE MEMORIES CHRONOLOGICALLY
# =========================================================


def prepare_memory_context(memories):

    sorted_memories = sorted(
        memories,
        key=lambda memory: (
            str(memory["metadata"].get("video_id", "")),
            float(
                memory["metadata"].get(
                    "timestamp_seconds",
                    0,
                )
                or 0
            ),
            str(memory.get("id", "")),
        ),
    )

    context = ""

    for index, memory in enumerate(
        sorted_memories,
        start=1,
    ):

        context += (
            f"\nMemory {index}:\n"
            f"ID: {memory['id']}\n"
            f"Description: {memory['document']}\n"
            f"Metadata: "
            f"{json.dumps(memory['metadata'], ensure_ascii=False)}\n"
        )

    return context


# =========================================================
# 11. GENERATE ANSWER USING LLAMA AND OLLAMA
# =========================================================


def generate_answer(question, memories):

    if not memories:

        return "I could not find any relevant video memories."

    # First try exact answers using metadata.
    deterministic_answer = get_deterministic_answer(
        question,
        memories,
    )

    if deterministic_answer:

        return deterministic_answer

    # Prepare retrieved memories for Llama.
    context = prepare_memory_context(memories)

    prompt = f"""
You are a careful video memory analysis assistant.

Answer the user's question using ONLY the retrieved video memories.

IMPORTANT RULES:

1. Use only information explicitly available in the retrieved memories.
2. Do not invent objects, events, actions, locations, or timestamps.
3. When describing an object's history, examine ALL relevant retrieved records.
4. Present events in chronological order using their timestamps.
5. Do not skip intermediate events or repeated location changes.
6. Include the event type, timestamp, video ID, and image zone when available.
7. A "position_change_observed" event means that a change in the
   detected image position was recorded. It does NOT prove that a
   person picked up, carried, or physically moved the object.
8. Image zones such as top_center and middle_right are approximate
   regions of the video frame, not real-world locations.
9. Only describe movement between zones when the recorded sequence
   supports that description. Use cautious wording such as
   "the recorded zone changed from...".
10. Do not calculate approximate time intervals unless the timestamps
    support the calculation.
11. If information is incomplete, clearly mention the limitation.
12. Keep the answer clear, factual, and organized.
13. Do not confuse memory records with unique physical objects.
14. When listing objects, report unique object categories rather
    than counting every event as a separate object.

ANSWER FORMAT:

- Briefly answer the user's question.
- If the question concerns an object's event sequence, list all
  relevant retrieved events in chronological order.
- Mention the final recorded event and location, if available.
- End with a short conclusion that distinguishes recorded observations
  from assumptions.

RETRIEVED VIDEO MEMORIES:

{context}

USER QUESTION:

{question}

ANSWER:
"""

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

    try:

        with urllib.request.urlopen(
            request,
            timeout=180,
        ) as response:

            result = json.loads(response.read().decode("utf-8"))

        return result["response"].strip()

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
# 12. MAIN RAG APPLICATION
# =========================================================


def main():

    print("\n========== VISUAL MEMORY AI: RAG SYSTEM ==========")

    print("Model:", MODEL_NAME)

    while True:

        question = input("\nAsk about your video memories (or type exit): ")

        if question.lower().strip() == "exit":

            print("Exiting RAG system.")
            break

        if not question.strip():

            print("Please enter a question.")
            continue

        # STEP 1: Retrieve memories.
        memories = retrieve_memories(
            question,
            top_k=5,
        )

        # STEP 2: Generate answer.
        print("\nGenerating answer...")

        answer = generate_answer(
            question,
            memories,
        )

        # STEP 3: Display answer.
        print("\n========== RAG ANSWER ==========")

        print(answer)

        print("================================")


if __name__ == "__main__":
    main()
