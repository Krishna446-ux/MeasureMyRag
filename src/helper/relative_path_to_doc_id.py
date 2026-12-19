import json
from pathlib import Path

import chromadb

# Anchor the DB path to this file, not to the current working directory.
# src/helper/relative_path_to_doc_id.py -> parents[0]=helper, [1]=src, [2]=MeasureMyRag
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "chromadb"
OUTPUT_PATH = PROJECT_ROOT / "tests" / "relative_doc_id.json"


def get_path_to_doc_id(collection_name: str = "fastapi_markdown") -> dict[str, str]:
    client = chromadb.PersistentClient(path=str(DB_PATH))
    collection = client.get_collection(collection_name)
    results = collection.get(include=["metadatas"])

    path_to_doc_id: dict[str, str] = {}
    for meta in results["metadatas"]:
        if meta and "source" in meta and "doc_id" in meta:
            path_to_doc_id[meta["source"]] = meta["doc_id"]

    return path_to_doc_id


if __name__ == "__main__":
    path_to_doc_id = get_path_to_doc_id()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(path_to_doc_id, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(path_to_doc_id)} unique documents to {OUTPUT_PATH}")