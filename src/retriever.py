from pydantic import BaseModel
from vector_store import search_vector
from bm25_store import search_bm25
from chunking import CHUNKING
#Later Planning to add Hieharchial chunking as a strategy

#Each function will take input 

class Retriever_Input(BaseModel):
    query:str
    top_k:int
    
    
class Retriever_Output(BaseModel):
    chunk_id:str
    content:str
    source:str
    title:str
    score:float
#fastapi_simple
#fastapi_markdown

#Simple Chunking + Semantic Search (Semantic -> Search is based on the meaning)
def vector_simple(input:Retriever_Input)->list[Retriever_Output]:
    return list(map(lambda x:Retriever_Output(**x) ,search_vector("fastapi_simple",input.query,input.top_k)))

#Markdown Aware Chunking + Semantic Search
def vector_markdown(input:Retriever_Input)->list[Retriever_Output]:
    return list(map(lambda x:Retriever_Output(**x),search_vector("fastapi_markdown",input.query,input.top_k)))


#Simple Chunking + keyword search for chunks
def bm25_simple(input:Retriever_Input)->list[Retriever_Output]:
    return list(map(lambda x:Retriever_Output(**x),search_bm25("simple",input.query,input.top_k)))
    

#Markdown Aware Chunking + keyword search for chunks
def bm25_markdown(input:Retriever_Input)->list[Retriever_Output]:
    return list(map(lambda x:Retriever_Output(**x),search_bm25("markdown",input.query,input.top_k)))


    
#Hybrid Markdown-> Combine the vector_markdown with bm25_markdown,
# We take there output chunks and use RRF Reciprocal Rank Fusion
# 
# RRF(d)=1/(k+rank[vector](d))+1/(k+rank[bm25](d)) where k=60

def hybrid_markdown(input:Retriever_Input)->list[Retriever_Output]:
    #This is because possible the top_k of each vector_markdown and bm25_markdown are not necessarily the best
    # say top_k=4 , but the 5th ranking hcunk of vector_markdown and 6th ranking chunk of bm25_markdown (Chunk id are same so same chunks), together ]
    #in hybprid markdown score more then top ranker of each individual list
    candidate_input=input.model_copy(update={"top_k":input.top_k*3})
    
    vector_chunks=vector_markdown(candidate_input)
    bm25_chunks=bm25_markdown(candidate_input)
    
    # k is an constant of the rrf ranking formulae
    k=60
    
    # we are making a dict[str,float] named rrf_scores which stores the chunkid= score 
    # also an item by chunk_id which stores the chunk by there chunk_id also a dict[str,float]
    rrf_scores:dict[str,float]={}
    item_by_chunkid:dict[str,Retriever_Output]={}
    for rank,item in enumerate(vector_chunks,start=1):
        if item.chunk_id not in item_by_chunkid:
            item_by_chunkid[item.chunk_id]=item
            
        rrf_scores[item.chunk_id] = rrf_scores.get(item.chunk_id, 0.0) + 1.0 / (k + rank)
        
    for rank,item in enumerate(bm25_chunks,start=1):
        if item.chunk_id not in item_by_chunkid:
            item_by_chunkid[item.chunk_id]=item
        
        rrf_scores[item.chunk_id] = rrf_scores.get(item.chunk_id, 0.0) + 1.0 / (k + rank)
        
    top_chunks=sorted(rrf_scores,key=lambda item:rrf_scores[item],reverse=True)[:input.top_k]
    
    return [item_by_chunkid[cid].model_copy(update={"score":rrf_scores[cid]}) for cid in top_chunks]

#Retirever registry this function are a first class object, functions are stored inside the dictionary
#
RETRIEVERS = {
    "vector_simple": vector_simple,
    "vector_markdown": vector_markdown,
    "bm25_simple": bm25_simple,
    "bm25_markdown": bm25_markdown,
    "hybrid_markdown": hybrid_markdown,
}
if __name__ == "__main__":
    sample = Retriever_Input(query="How does jsonable_encoder work?", top_k=4)
    for name, fn in RETRIEVERS.items():
        hits = fn(sample)
        print(f"\n=== {name} ({len(hits)} hits) ===")
        for h in hits:
            print(f"  [{h.score:.4f}] {h.source} — {h.title}")