from pathlib import Path
import chromadb

# Same project-root calculation used by app.py
ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
DB_DIR = OUTPUT_DIR / "chroma_db"

print("\n========== APP EMBEDDING DIAGNOSTIC ==========")

print("Project root:", ROOT)
print("Output directory:", OUTPUT_DIR)
print("Database directory:", DB_DIR)
print("Database exists:", DB_DIR.exists())

try:
    client = chromadb.PersistentClient(path=str(DB_DIR))

    collection = client.get_collection(name="visual_memories")

    print("\nTotal vectors:", collection.count())

    for video_id in ["room_01", "room_02"]:

        result = collection.get(where={"video_id": video_id}, include=["metadatas"])

        count = len(result.get("ids", []))

        print(f"\n{video_id} embedding count:", count)

    print("\n========== DIAGNOSTIC COMPLETE ==========")

except Exception as error:
    print("\nERROR:", repr(error))
