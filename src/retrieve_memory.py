"""
Visual Memory AI - Memory Retrieval Module

Features:
1. Complete episodic memory retrieval
2. Metadata-based room and object retrieval
3. OpenCLIP semantic retrieval
4. Video-specific filtering
5. Chronological sorting
"""

import re
from pathlib import Path

import chromadb
import open_clip
import torch

# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DB_DIR = ROOT_DIR / "outputs" / "chroma_db"

COLLECTION_NAME = "visual_memories"

MODEL_NAME = "ViT-B-32"
PRETRAINED = "openai"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================================================
# 2. LOAD OPENCLIP MODEL
# =========================================================

print(f"Loading CLIP model on: {DEVICE}")

model, _, _ = open_clip.create_model_and_transforms(
    MODEL_NAME,
    pretrained=PRETRAINED,
)

tokenizer = open_clip.get_tokenizer(MODEL_NAME)

model = model.to(DEVICE)
model.eval()

print("OpenCLIP model loaded successfully.")


# =========================================================
# 3. CONNECT TO CHROMADB
# =========================================================

if not DB_DIR.exists():
    raise FileNotFoundError(f"ChromaDB directory not found: {DB_DIR}")

client = chromadb.PersistentClient(path=str(DB_DIR))

collection = client.get_collection(name=COLLECTION_NAME)

print("Connected to ChromaDB successfully.")
print("Total stored memories:", collection.count())


# =========================================================
# 4. OBJECT NAME NORMALIZATION
# =========================================================

OBJECT_ALIASES = {
    "cellphone": "cell phone",
    "mobile phone": "cell phone",
    "phone": "cell phone",
}

KNOWN_OBJECTS = [
    "cell phone",
    "laptop",
    "suitcase",
    "mouse",
    "book",
]


def normalize_object_name(name):
    """Normalize object names to match ChromaDB metadata."""

    if not name:
        return ""

    name = str(name).lower().strip()

    return OBJECT_ALIASES.get(name, name)


# =========================================================
# 5. EXTRACT ROOM IDS FROM QUESTIONS
# =========================================================


def extract_room_ids(question):
    """
    Detect room IDs mentioned in a question.

    Supports:
        room_01
        room_02
        room 01
        room 02
    """

    if not question:
        return []

    question_lower = question.lower()

    matches = re.findall(
        r"\broom[\s_-]*(\d+)\b",
        question_lower,
    )

    room_ids = []

    for number in matches:

        room_id = f"room_{int(number):02d}"

        if room_id not in room_ids:
            room_ids.append(room_id)

    return room_ids


# =========================================================
# 6. EXTRACT OBJECT NAMES FROM QUESTIONS
# =========================================================


def extract_object_names(question):
    """
    Identify known object categories in a question.
    """

    if not question:
        return []

    question_lower = question.lower()

    detected_objects = []

    for obj in KNOWN_OBJECTS:

        pattern = r"\b" + re.escape(obj) + r"\b"

        if re.search(pattern, question_lower):

            detected_objects.append(obj)

    # Handle object aliases.

    for alias, canonical in OBJECT_ALIASES.items():

        pattern = r"\b" + re.escape(alias) + r"\b"

        if re.search(pattern, question_lower):

            if canonical not in detected_objects:
                detected_objects.append(canonical)

    return detected_objects


# =========================================================
# 7. SORT MEMORIES CHRONOLOGICALLY
# =========================================================


def sort_memories(memories):
    """
    Sort records by video ID and timestamp.
    """

    return sorted(
        memories,
        key=lambda memory: (
            str(memory.get("metadata", {}).get("video_id", "")),
            float(memory.get("metadata", {}).get("timestamp_seconds", 0) or 0),
            int(memory.get("metadata", {}).get("frame_index", 0) or 0),
            str(memory.get("id", "")),
        ),
    )


# =========================================================
# 8. CONVERT CHROMADB RESULTS
# =========================================================


def convert_results_to_memories(results):
    """
    Convert ChromaDB results into a consistent list.
    """

    ids = results.get("ids") or []
    documents = results.get("documents") or []
    metadatas = results.get("metadatas") or []
    distances = results.get("distances")

    memories = []

    for index, memory_id in enumerate(ids):

        document = None
        metadata = {}
        distance = None

        if documents and index < len(documents):
            document = documents[index]

        if metadatas and index < len(metadatas):
            metadata = metadatas[index] or {}

        if distances is not None and index < len(distances):
            distance = distances[index]

        memories.append(
            {
                "id": memory_id,
                "document": document or "",
                "metadata": metadata,
                "distance": distance,
            }
        )

    return memories


# =========================================================
# 9. RETRIEVE ALL MEMORIES
# =========================================================


def get_all_memories(video_id=None):
    """
    Retrieve every stored memory.

    If video_id is provided, return only that video's
    memory records.
    """

    if video_id:

        results = collection.get(
            where={
                "video_id": video_id,
            },
            include=[
                "documents",
                "metadatas",
            ],
        )

    else:

        results = collection.get(
            include=[
                "documents",
                "metadatas",
            ],
        )

    memories = convert_results_to_memories(results)

    return sort_memories(memories)


# =========================================================
# 10. DETECT QUESTIONS REQUIRING COMPLETE RETRIEVAL
# =========================================================


def requires_complete_retrieval(question):
    """
    Identify questions that require the complete timeline.

    Examples:
        Describe the recorded events.
        Describe all activities.
        Which objects were seen?
        Summarize the video.
        What happened in this room?
    """

    if not question:
        return False

    question_lower = question.lower().strip()

    comprehensive_keywords = [
        # Complete summaries
        "describe the recorded events",
        "describe recorded events",
        "describe the events",
        "describe all events",
        "describe all activities",
        "describe the activities",
        "recorded events",
        "recorded activity",
        "recorded activities",
        "summarize",
        "summary",
        "overview",
        "overall activity",
        "overall events",
        "all events",
        "all activities",
        "entire video",
        "whole video",
        "complete timeline",
        "what happened",
        "events recorded",
        # Object inventory
        "which objects",
        "what objects",
        "objects were seen",
        "objects were detected",
        "objects appear",
        "list objects",
        "list all objects",
        "all detected objects",
        "object inventory",
        "what is present",
        "what are present",
        "objects in this room",
        "objects in this video",
        "objects in the room",
        "objects in the video",
        # Multiple videos
        "both rooms",
        "between rooms",
        "in both rooms",
        "common objects",
        "shared objects",
        "compare",
        "comparison",
    ]

    return any(keyword in question_lower for keyword in comprehensive_keywords)


# =========================================================
# 11. OPENCLIP SEMANTIC RETRIEVAL
# =========================================================


def semantic_retrieval(
    question,
    top_k=5,
    video_id=None,
):
    """
    Retrieve semantically similar memories using OpenCLIP.
    """

    if not question or not question.strip():
        return []

    if top_k < 1:
        return []

    # Generate text embedding.

    with torch.no_grad():

        text_tokens = tokenizer([question]).to(DEVICE)

        text_features = model.encode_text(text_tokens)

        text_features /= text_features.norm(
            dim=-1,
            keepdim=True,
        )

        query_embedding = text_features.cpu().numpy().tolist()

    # Determine available records.

    if video_id:

        video_records = collection.get(
            where={
                "video_id": video_id,
            },
            include=[
                "metadatas",
            ],
        )

        result_count = len(video_records.get("ids", []))

    else:

        result_count = collection.count()

    if result_count == 0:
        return []

    query_args = {
        "query_embeddings": query_embedding,
        "n_results": min(top_k, result_count),
        "include": [
            "documents",
            "metadatas",
            "distances",
        ],
    }

    if video_id:

        query_args["where"] = {
            "video_id": video_id,
        }

    results = collection.query(**query_args)

    flattened_results = {
        "ids": results["ids"][0],
        "documents": results["documents"][0],
        "metadatas": results["metadatas"][0],
        "distances": results["distances"][0],
    }

    return convert_results_to_memories(flattened_results)


# =========================================================
# 12. MAIN MEMORY RETRIEVAL FUNCTION
# =========================================================


def retrieve_memories(
    question,
    top_k=5,
    video_id=None,
):
    """
    Main retrieval function.

    Retrieval priority:

    1. Complete retrieval for summaries and inventories.
    2. Metadata retrieval for rooms and objects.
    3. CLIP semantic retrieval for other questions.
    """

    print("\n================================")
    print("VISUAL MEMORY RETRIEVAL")
    print("================================")

    print("Question:", question)
    print("Selected video:", video_id or "ALL VIDEOS")

    if not question or not question.strip():

        print("Empty question.")
        return []

    room_ids = extract_room_ids(question)

    object_names = extract_object_names(question)

    print("Detected rooms:", room_ids)
    print("Detected objects:", object_names)

    # -----------------------------------------------------
    # CASE A: COMPLETE RETRIEVAL
    # -----------------------------------------------------

    if requires_complete_retrieval(question):

        print("\nUsing COMPLETE MEMORY retrieval.")

        memories = get_all_memories(video_id=video_id)

    # -----------------------------------------------------
    # CASE B: METADATA RETRIEVAL
    # -----------------------------------------------------

    elif room_ids or object_names:

        print("\nUsing METADATA-based retrieval.")

        # Get all available records first.
        # Then filter by room and object.

        memories = get_all_memories(video_id=video_id)

    # -----------------------------------------------------
    # CASE C: SEMANTIC RETRIEVAL
    # -----------------------------------------------------

    else:

        print("\nUsing CLIP semantic retrieval.")

        memories = semantic_retrieval(
            question,
            top_k=top_k,
            video_id=video_id,
        )

    # -----------------------------------------------------
    # APPLY ROOM FILTER
    # -----------------------------------------------------

    if room_ids:

        memories = [
            memory
            for memory in memories
            if memory["metadata"].get("video_id") in room_ids
        ]

    # -----------------------------------------------------
    # APPLY OBJECT FILTER
    # -----------------------------------------------------

    if object_names:

        normalized_names = {normalize_object_name(obj) for obj in object_names}

        memories = [
            memory
            for memory in memories
            if normalize_object_name(memory["metadata"].get("object", ""))
            in normalized_names
        ]

    # -----------------------------------------------------
    # SORT RESULTS
    # -----------------------------------------------------

    memories = sort_memories(memories)

    # -----------------------------------------------------
    # DISPLAY RESULTS
    # -----------------------------------------------------

    print(
        "\nTotal retrieved memories:",
        len(memories),
    )

    if not memories:

        print("No matching memories found.")

        return []

    print("\nRETRIEVED MEMORIES:")

    for index, memory in enumerate(
        memories,
        start=1,
    ):

        print(f"\n--- Result {index} ---")

        print("ID:", memory["id"])

        print("Document:", memory["document"])

        print("Metadata:", memory["metadata"])

        if memory["distance"] is not None:

            print(
                "Distance:",
                memory["distance"],
            )

    return memories


# =========================================================
# 13. STANDALONE TESTING
# =========================================================

if __name__ == "__main__":

    print("\n================================")
    print("VISUAL MEMORY RETRIEVAL SYSTEM")
    print("================================")

    all_memories = get_all_memories()

    available_videos = sorted(
        {
            memory["metadata"].get("video_id")
            for memory in all_memories
            if memory["metadata"].get("video_id")
        }
    )

    print("\nAvailable video IDs:")

    for index, video in enumerate(
        available_videos,
        start=1,
    ):

        print(f"{index}. {video}")

    while True:

        selected_video = input("\nEnter video ID (or ALL): ").strip()

        if selected_video.upper() == "ALL":

            selected_video = None
            break

        if selected_video in available_videos:
            break

        print("Invalid video ID. Please try again.")

    while True:

        question = input("\nAsk about your video memories (or type exit): ")

        if question.lower().strip() == "exit":

            print("Exiting retrieval system.")
            break

        if not question.strip():
            continue

        retrieve_memories(
            question,
            top_k=5,
            video_id=selected_video,
        )
