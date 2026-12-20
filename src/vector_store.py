'''
vector is for embedding and store in database, in ChromaDB we can attach the embedding model directly 
, So we can simple give it text, it runs the model and stores on its own
'''
import sqlite3

from chromadb.errors import ChromaError
from pydantic import BaseModel
from config import CHROMADB_PATH, INGESTION_PATH
from ingest import File, load_docs  # FIX: Imported load_docs for the test block at the bottom
import chromadb
from chunking import chunk_simple,chunk_markdown,Chunk
from chromadb.utils import embedding_functions
from pathlib import Path

class IndexNotFoundError(Exception):
  """Raised when a BM25 index or Vector collection does not exist."""

  pass


#Learn how python imports works, when we import a function that depends on other stuff inside that file, how does python handle

#Persistent client, we have client as well, it create a server and stores stuff in memory
#persisten makes sure that data gets stored somewhere, it retireves from there as well.
#Used Path, to make sure that 

# path is ...../MeasureMyRag/src/vector_store.py, -> parent -> ....MeasureMyRag/src -> parent-> .../MeasureMyRag
client=chromadb.PersistentClient(path=f"{CHROMADB_PATH}")

# cOol thing about chromadb, it can embed stuff on its own using embedding function makes a embedding a hell lot easier
embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

#Creating collection would be wrong each time
#simple_col = client.create_collection(name="fastapi_simple",embedding_function=embed_fn,)
simple_col = client.get_or_create_collection(name="fastapi_simple",embedding_function=embed_fn,)

# markdown_col = client.create_collection(name="fastapi_markdown",embedding_function=embed_fn,)

markdown_col = client.get_or_create_collection(name="fastapi_markdown",embedding_function=embed_fn,)


#helper function to prevent, chromadb might get overloaded if all 3000+ chunks are inserted into db
#and drop it so we do it in batches
def save_batches(chunks:list[Chunk],collection:chromadb.Collection):
    for i in range(0,len(chunks),100):
        # add: If a record's ID already exists in the collection, Chroma ignores it without an error. The existing record stays unchanged.
        # upsert: This updates records whose IDs already exist and adds records whose IDs don't.
        collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks[i:i+100]],
            documents=[chunk.content for chunk in chunks[i:i+100]],
            metadatas=[{
            "doc_id": chunk.doc_id,
            "source": chunk.source,
            "section": chunk.section,
            "title": chunk.title,
            "has_code": chunk.has_code,
            "chunk_index": chunk.chunk_index,
            "strategy": chunk.strategy,
        } for chunk in chunks[i:i+100]],
    )

def delete_collections(name:str):
    #Remove the raise from here, if present then delete otherwise all good
    try:
        client.delete_collection(name=name)
    except Exception as e:
        print(f"Error While deleting collections {e}")
        

def save_collections(chunks:list[Chunk],name:str="fastapi_hieharchial"):
    collection = client.get_or_create_collection(name=name,embedding_function=embed_fn,)
    try:
        save_batches(chunks,collection)
    except (ValueError, TypeError) as e:
        # 1. Bad input data:
        # - Duplicate chunk_ids within the same 100-item batch (Chroma raises ValueError: Expected IDs to be unique)
        # - None values in metadata (Chroma metadata values must be str, int, float, or bool—never None or list/dict)
        # - Empty strings/lists or embedding dimension mismatch if collection already existed with another model
        print(f"Invalid chunk data or metadata for collection '{name}': {e}")
        raise

    except ChromaError as e:
        # 2. Chroma-specific database/server errors (base class for all Chroma exceptions):
        # Covers InvalidDimensionException, InvalidCollectionException, NotFoundError,
        # InternalError, RateLimitError, and Chroma connection errors across v0.5.x and v1.x+
        print(f"ChromaDB failed while saving to '{name}': {e}")
        raise

    except sqlite3.OperationalError as e:
        # 3. Local PersistentClient lock/disk issues:
        # Happens if another process is writing to the same chroma.sqlite3 file ("database is locked") or disk is full
        print(f"SQLite storage error for '{name}': {e}")
        raise

    except Exception as e:
        # 5. Catch-all for unexpected SDK errors (e.g., openai.RateLimitError, openai.AuthenticationError)
        print(f"Unexpected error saving collection '{name}': {e}")
        raise
    
    


#Helper function        
def collections_exists(name:str)->bool:
    try:
        client.get_collection(name,embedding_function=embed_fn)
        return True
    except Exception as e:
        return False
    

def get_collection(name:str)->chromadb.Collection:
    return client.get_collection(name,embedding_function=embed_fn)
    
#Below two are the names of the collections
#fastapi_simple
#fastapi_markdown
def search_vector(collection_name:str,query:str,top_k:int)->list[dict]:
    collection=get_collection(collection_name)
    results=collection.query(query_texts=[query],n_results=top_k)
    hits = []
    #we have 0 because each represent the query text index, We can have multiple queries, for each query we will have top_k right !
    
    # to calculate the score, we used what chroma db uses to calcuate distance 
    # the formula is distance=2*(1-cosine similarity)
    #cosine_similarity=1-distance/2
    for i in range(len(results["ids"][0])):
        hits.append({
            "chunk_id": results["ids"][0][i],
            "content": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "title": results["metadatas"][0][i]["title"],
            "score": 1.0-(1.0*results["distances"][0][i])/2,
        })
    return hits
        
if __name__ == "__main__":
    default_path = INGESTION_PATH
    files = load_docs(default_path)
    simple_chunks = chunk_simple(files)
    md_chunks = chunk_markdown(files)
    
    #saving inside simple collection 
    save_batches(simple_chunks,simple_col)
    
    #saving inside markdown collection 
    save_batches(md_chunks,markdown_col)
    
    
    # print("Simple chunks:", len(simple_chunks))
    # print("Markdown chunks:", len(md_chunks))
    # if md_chunks:
    #     print("Sample MD chunk metadata:", md_chunks[0].model_dump(exclude={"content"}))
    #     print("Sample MD chunk content:\n", md_chunks[0].content[:300])
    
    results = markdown_col.query(
        query_texts=["What are the three components that determine whether two URLs have the same origin for CORS?"],
        n_results=2,
    )
    print("\nTop retrieved sources:", [m["source"] for m in results["metadatas"][0]])
    print("Top chunk preview:\n", results["documents"][0][0][:300])

# This is how chroma db query results are given
# class QueryResult(TypedDict):
#     ids: List[IDs]
#     embeddings: Optional[List[Embeddings]]
#     documents: Optional[List[List[Document]]]
#     uris: Optional[List[List[URI]]]
#     metadatas: Optional[List[List[Metadata]]]
#     distances: Optional[List[List[float]]]
#     included: Include

# class GetResult(TypedDict):
#     ids: List[ID]
#     embeddings: Optional[Embeddings]
#     documents: Optional[List[Document]]
#     uris: Optional[URIs]
#     metadatas: Optional[List[Metadata]]
#     included: Include


# class Chunk(BaseModel):
#     doc_id: str
#     chunk_id: str
#     content: str
#     source: str
#     section: str
#     title: str
#     has_code: bool
#     chunk_index: int
#     strategy: str