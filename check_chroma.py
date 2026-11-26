from pathlib import Path
import chromadb

db_path = Path("outputs/chroma_db")

print("\n========== CHROMADB DIAGNOSTIC ==========")
print("Database exists:", db_path.exists())

if not db_path.exists():
    print("ERROR: ChromaDB database folder does not exist.")

else:
    client = chromadb.PersistentClient(path=str(db_path))

    print("\nAvailable collections:")
    print(client.list_collections())

    try:
        collection = client.get_collection("visual_memories")

        print("\nTotal stored vectors:", collection.count())

        data = collection.get(limit=100, include=["metadatas"])

        print("\nStored video IDs:")

        video_ids = set()

        for metadata in data.get("metadatas", []):
            if metadata:
                video_ids.add(metadata.get("video_id"))

        for video_id in sorted(video_ids, key=str):
            print(" -", video_id)

        print("\nSample metadata:")

        for metadata in data.get("metadatas", [])[:5]:
            print(metadata)

    except Exception as error:
        print("\nCOLLECTION ERROR:", error)

print("\n========== DIAGNOSTIC COMPLETE ==========")
