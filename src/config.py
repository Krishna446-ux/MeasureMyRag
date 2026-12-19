from pathlib import Path

# Points to MeasureMyRag/ Paths
REPO_ROOT = Path(__file__).resolve().parent.parent
INGESTION_PATH=REPO_ROOT/"data"/"fastapi-master"
BM_25_PATH=Path(__file__).resolve().parent.parent/"data"/"bm25"
CHROMADB_PATH=Path(__file__).resolve().parent.parent/"data"/"chromadb"
RETRIEVER_EVAL_PATH=REPO_ROOT/"results"/"retriever_eval.json"
GOLDEN_DATASET=REPO_ROOT/"tests"/"fastapi_qa_dataset_paths.json"
# src/config.py
SIMPLE_CHUNK_SIZE = 500
SIMPLE_OVERLAP = 50

MD_MAX_CHARS = 1200
MD_OVERLAP = 150
MD_MIN_CHARS = 40

MIN_RECALL_5=0.85
MIN_MRR_5=0.75

#TARGET RETRIEVER
TARGET_RETRIEVER="hybrid_markdown"