from chunking import Chunk, chunk_markdown, chunk_simple
from pathlib import Path
from typing import Annotated,Literal
from pydantic import StringConstraints,validate_call
import bm25s

from ingest import load_docs

PATH=Path(__file__).resolve().parent.parent/"data"/"bm25"

def load_create_bm25(chunks:list[Chunk],dir:Path=PATH)->bm25s.BM25:
    
    exists=(dir).exists()
    
    if exists:
        # Reuse existing index without rebuilding
        return bm25s.BM25.load(str(dir), load_corpus=True, mmap=True)
    
    
    corpus = [c.model_dump() for c in chunks]          # 1. Plain dicts so bm25s can store/return them
    tokens = bm25s.tokenize([c["content"] for c in corpus], stopwords="en")  # 2. Chop into words
    retriever = bm25s.BM25(corpus=corpus)
    retriever.index(tokens)                               # 3. Build word-weight table
    dir.mkdir(parents=True,exist_ok=True)
    retriever.save(str(dir))
    return retriever


#This is to make sure that when i pass the string to get_retriever, we make sure that its between these two only
#Annotated and Literal are part of Python, Annotated and typehint and only for dev, it is not enforced
#Literal is for making sure that only some values are supported by a variable
#StringConstraints is part of Pydantic, Pydantic changes something, it is enforced
r_name=Annotated[
    Literal["simple","markdown"],
    StringConstraints(strip_whitespace=True,to_lower=True)
]
#validate call actually checks whether type hint is correct or not
#otherise typehints are just for dev, not enforced, even if they are not fulfilled, code runs
@validate_call
def get_retriever(name:r_name)->bm25s.BM25:
    path=PATH/Path(name)
    if not path.exists():
        #throw error
        raise FileNotFoundError(f"BM25 index not found at: {path}")
        
    return bm25s.BM25.load(str(path), load_corpus=True, mmap=True)


@validate_call    
def search_bm25(name: r_name, query_text: str, top_k: int = 5) -> list[dict]:
    if not query_text.strip():
        return []
    retriever=get_retriever(name)
    safe_k=min(top_k,len(retriever.corpus))
    tokens=bm25s.tokenize([query_text],stopwords="en")
    
    results,scores=retriever.retrieve(tokens, k=safe_k)
    return [{**doc, "score": float(score)} for doc, score in zip(results[0], scores[0])]

if __name__=="__main__":
    default_path = "/Users/krishnasinghparmar/Desktop/Project/MeasureMyRag/data/fastapi-master"
    files = load_docs(default_path)
    simple_chunks = chunk_simple(files)
    md_chunks = chunk_markdown(files)
    print("Simple chunks:", len(simple_chunks))
    print("Markdown chunks:", len(md_chunks))
    # if md_chunks:
    #     print("Sample MD chunk metadata:", md_chunks[0].model_dump(exclude={"content"}))
    #     print("Sample MD chunk content:\n", md_chunks[0].content[:300])
    simple_retriever=load_create_bm25(simple_chunks,PATH/Path("simple"))
    md_retriever=load_create_bm25(md_chunks,PATH/Path("markdown"))
    print("Created the index")
    
    
    