"""
Video-specific visual memory retrieval using OpenCLIP and ChromaDB.

Supports:
- Complete-memory retrieval
- Object inventory retrieval
- Metadata-based object retrieval
- CLIP semantic retrieval
- Video-specific filtering
- Demo videos and uploaded videos
"""

from pathlib import Path
import re

import chromadb
import open_clip
import torch

# =========================================================
# 1. PROJECT PATHS
# =========================================================

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "outputs" / "chroma_db"


# =========================================================
# 2. LOAD OPENCLIP MODEL
# =========================================================

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading CLIP model on: {device}")

model, _, _ = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="openai",
)

tokenizer = open_clip.get_tokenizer("ViT-B-32")

model = model.to(device)
model.eval()

print("OpenCLIP model loaded successfully.")


# =========================================================
# 3. CONNECT TO CHROMADB
# =========================================================

client = chromadb.PersistentClient(path=str(DB_PATH))

collection = client.get_or_create_collection(
    name="visual_memories",
    metadata={"hnsw:space": "cosine"},
)

print("Connected to ChromaDB successfully.")
print("Total stored memories:", collection.count())


# =========================================================
# 4. OBJECT KEYWORDS AND ALIASES
# =========================================================

OBJECT_KEYWORDS = {
    "laptop": [
        "laptop",
        "computer",
        "notebook computer",
    ],
    "book": [
        "book",
        "books",
    ],
    "cell phone": [
        "cell phone",
        "cellphone",
        "mobile phone",
        "mobile",
        "phone",
        "smartphone",
    ],
    "mouse": [
        "mouse",
        "computer mouse",
    ],
    "suitcase": [
        "suitcase",
        "luggage",
    ],
    "keyboard": [
        "keyboard",
    ],
    "bottle": [
        "bottle",
    ],
    "backpack": [
        "backpack",
    ],
    "handbag": [
        "handbag",
    ],
}


# =========================================================
# 5. EXTRACT ROOM IDs
# =========================================================


def extract_room_ids(question):
    """
    Extract room_01 and room_02 references from a question.
    """

    question_lower = question.lower()

    room_ids = re.findall(
        r"room[\s_-]?0?[12]",
        question_lower,
    )

    normalized_rooms = []

    for room in room_ids:
        room_number = re.search(r"[12]", room)

        if room_number:
            normalized_room = f"room_0{room_number.group()}"

            if normalized_room not in normalized_rooms:
                normalized_rooms.append(normalized_room)

    return normalized_rooms


# =========================================================
# 6. EXTRACT OBJECT NAMES
# =========================================================


def extract_object_names(question):
    """
    Identify supported object names and their aliases.
    """

    question_lower = question.lower()
    detected_objects = []

    for object_name, aliases in OBJECT_KEYWORDS.items():
        for alias in aliases:
            pattern = r"(?<!\w)" + re.escape(alias) + r"(?!\w)"

            if re.search(pattern, question_lower):
                detected_objects.append(object_name)
                break

    return detected_objects


# =========================================================
# 7. SORT MEMORIES
# =========================================================


def sort_memories(memories):
    """
    Sort memories by video ID and timestamp.
    """

    def sort_key(memory):
        metadata = memory.get("metadata", {})

        try:
            timestamp = float(metadata.get("timestamp_seconds", 0) or 0)
        except (TypeError, ValueError):
            timestamp = 0.0

        return (
            str(metadata.get("video_id", "")),
            timestamp,
            str(memory.get("id", "")),
        )

    return sorted(memories, key=sort_key)


# =========================================================
# 8. CONVERT CHROMADB RESULTS
# =========================================================


def convert_results_to_memories(results):
    """
    Convert ChromaDB results into a consistent memory format.
    """

    memories = []

    ids = results.get("ids", [])
    documents = results.get("documents", [])
    metadatas = results.get("metadatas", [])
    distances = results.get("distances")

    for index, memory_id in enumerate(ids):
        document = (
            documents[index] if documents and documents[index] is not None else ""
        )

        metadata = (
            metadatas[index] if metadatas and metadatas[index] is not None else {}
        )

        distance = None

        if distances is not None and index < len(distances):
            distance = distances[index]

        memories.append(
            {
                "id": memory_id,
                "document": document,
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
    Retrieve all memories.

    If video_id is provided, retrieve only memories
    belonging to that video.
    """

    if video_id:
        results = collection.get(
            where={"video_id": video_id},
            include=["documents", "metadatas"],
        )
    else:
        results = collection.get(
            include=["documents", "metadatas"],
        )

    memories = convert_results_to_memories(results)

    return sort_memories(memories)


# =========================================================
# 10. COMPLETE RETRIEVAL DETECTION
# =========================================================


def requires_complete_retrieval(question):
    """
    Identify questions that need the complete memory timeline.

    These questions should not be limited to semantic top_k results.
    """

    question_lower = question.lower().strip()

    comprehensive_keywords = [
        # Multiple videos
        "both rooms",
        "between rooms",
        "in both",
        "common objects",
        "shared objects",
        "compare",
        "comparison",
        # Complete summaries
        "summarize",
        "summary",
        "overview",
        "all events",
        "recorded activity",
        "recorded activities",
        "describe the events",
        "describe the recorded events",
        "describe recorded events",
        "describe all events",
        "describe all activities",
        "what happened",
        "overall activity",
        "overall activities",
        "entire video",
        "whole video",
        "complete timeline",
        "all recorded events",
        "all recorded activities",
        "give an overview",
        "give me an overview",
        "full summary",
        "complete summary",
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
    ]

    return any(keyword in question_lower for keyword in comprehensive_keywords)


# =========================================================
# 11. CLIP SEMANTIC RETRIEVAL
# =========================================================


def semantic_retrieval(
    question,
    top_k=5,
    video_id=None,
):
    """
    Retrieve semantically similar visual memories.

    If video_id is supplied, restrict semantic search
    to that video.
    """

    if not question or not question.strip():
        return []

    if top_k < 1:
        return []

    # Generate text embedding using OpenCLIP.
    with torch.no_grad():
        text_tokens = tokenizer([question]).to(device)

        text_features = model.encode_text(text_tokens)

        text_features /= text_features.norm(
            dim=-1,
            keepdim=True,
        )

        query_embedding = text_features.cpu().numpy().tolist()

    # Check available records.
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

    # Apply video-specific filtering.
    if video_id:
        video_records = collection.get(
            where={"video_id": video_id},
            include=["metadatas"],
        )

        video_count = len(video_records.get("ids", []))

        if video_count == 0:
            return []

        query_args["n_results"] = min(top_k, video_count)
        query_args["where"] = {"video_id": video_id}

    # Execute semantic search.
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

    Complete retrieval is used for inventory and summary questions.
    Metadata retrieval is used for recognized object or room questions.
    CLIP semantic retrieval is used for other questions.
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

    # CASE A: Complete memory retrieval.
    if requires_complete_retrieval(question):
        print("\nUsing COMPLETE MEMORY retrieval.")

        memories = get_all_memories(video_id=video_id)

    # CASE B: Metadata-based retrieval.
    elif room_ids or object_names:
        print("\nUsing METADATA-based retrieval.")

        memories = get_all_memories(video_id=video_id)

    # CASE C: CLIP semantic retrieval.
    else:
        print("\nUsing CLIP semantic retrieval.")

        memories = semantic_retrieval(
            question,
            top_k=top_k,
            video_id=video_id,
        )

    # Apply room filter.
    if room_ids:
        memories = [
            memory
            for memory in memories
            if memory["metadata"].get("video_id") in room_ids
        ]

    # Apply object filter.
    if object_names:
        memories = [
            memory
            for memory in memories
            if memory["metadata"].get("object") in object_names
        ]

    # Sort chronologically.
    memories = sort_memories(memories)

    print("\nTotal retrieved memories:", len(memories))

    if not memories:
        print("No matching memories found.")
        return []

    print("\nRETRIEVED MEMORIES:")

    for index, memory in enumerate(memories, start=1):
        print(f"\n--- Result {index} ---")
        print("ID:", memory["id"])
        print("Document:", memory["document"])
        print("Metadata:", memory["metadata"])

        if memory["distance"] is not None:
            print("Distance:", memory["distance"])

    return memories


# =========================================================
# 13. STANDALONE TESTING
# =========================================================

if __name__ == "__main__":

    print("\n================================")
    print("VISUAL MEMORY RETRIEVAL SYSTEM")
    print("================================")

    print("\nAvailable video IDs:")

    all_memories = get_all_memories()

    available_videos = sorted(
        {
            memory["metadata"].get("video_id")
            for memory in all_memories
            if memory["metadata"].get("video_id")
        }
    )

    for index, video in enumerate(available_videos, start=1):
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
