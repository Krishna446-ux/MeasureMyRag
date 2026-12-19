import json
from pathlib import Path

from config import GOLDEN_DATASET
from retriever import RETRIEVERS,Retriever_Output,Retriever_Input

top_k=10
def document_recall_k(query_chunks:dict[str,list[Retriever_Output]],ground_truths:dict[str,list[str]])->dict[str,float]:
    '''
    Input- dictionary contains query_id along with the retrieved chunks list+expectated sources related to the id dict
    Output-dictionary contatins the query_id along with document_Recall_k
    
    Used set on the document_id to make sure we do not count the document id twice
    '''
    document_recall={}
    for query_id in query_chunks:
        retrieved_docs=set()
        for chunk in query_chunks[query_id]:
            retrieved_docs.add(chunk.chunk_id.split("_")[0])  # "9f86d081"
        actual_docs=set()
        for doc_id in ground_truths[query_id]:
            actual_docs.add(doc_id)
        document_recall[query_id]=(1.0*len(retrieved_docs&actual_docs))/len(actual_docs)
    return document_recall

#Mean reciprocal rank@k (@ here means out of k top_chunks)
#we basically try to find the rank of the relavant chunk and then 1/rank them
def document_rr_k(
    query_chunks: dict[str, list[Retriever_Output]],
    ground_truths: dict[str, list[str]],
) -> dict[str, float]:
    document_mrr: dict[str, float] = {}
    for query_id, chunks in query_chunks.items():
        actual_docs = set(ground_truths[query_id])
        ranked_doc_ids = list(
            dict.fromkeys(chunk.chunk_id.split("_")[0] for chunk in chunks)
        )
        rr = 0.0
        for rank, doc_id in enumerate(ranked_doc_ids, start=1):
            if doc_id in actual_docs:
                rr = 1.0 / rank
                break
        document_mrr[query_id] = rr
    return document_mrr
    

def retriever_data(retriever:str,top_k:int)->dict:
    with open(GOLDEN_DATASET, "r", encoding="utf-8") as file:
        dataset = json.load(file)
        query_chunks={}
        ground_truths={}
        
        for query in dataset:
            input=Retriever_Input(query=query["question"],top_k=top_k)
            retrieved_chunks=RETRIEVERS[retriever](input)
            query_chunks[query["id"]]=retrieved_chunks
            ground_truths[query["id"]]=[s["doc_id"] for s in query["expected_sources"]]
            
        document_recall=document_recall_k(query_chunks,ground_truths)
        document_rr=document_rr_k(query_chunks,ground_truths)
        mean_recall = sum(document_recall.values()) / len(document_recall)
        mrr = sum(document_rr.values()) / len(document_rr)
        print(f"{retriever} Retriever Data{retriever:<18} | Recall@{top_k}: {mean_recall:.4f} | MRR@{top_k}: {mrr:.4f}")
        failed_ids = [qid for qid, score in document_recall.items() if score == 0.0]
        print(f"Missed queries ({len(failed_ids)}): {failed_ids}")
        return {
            f"Recall@{top_k}":mean_recall,
            f"MRR@{top_k}":mrr,
            f"Missed queries ({len(failed_ids)})":failed_ids
        }
        
    
if __name__=="__main__":
    print(f"Top_k =>{top_k}")
    RESULTS_PATH=Path(__file__).resolve().parents[2]/"results"/f"retriever_eval.json"
    results={}
    with open(GOLDEN_DATASET, "r", encoding="utf-8") as file:
        dataset = json.load(file)
        for retriever in RETRIEVERS:
            query_chunks={}
            ground_truths={}
            
            for query in dataset:
                input=Retriever_Input(query=query["question"],top_k=top_k)
                retrieved_chunks=RETRIEVERS[retriever](input)
                query_chunks[query["id"]]=retrieved_chunks
                
                ground_truths[query["id"]]=[s["doc_id"] for s in query["expected_sources"]]
                
            document_recall=document_recall_k(query_chunks,ground_truths)
            document_rr=document_rr_k(query_chunks,ground_truths)
            mean_recall = sum(document_recall.values()) / len(document_recall)
            mrr = sum(document_rr.values()) / len(document_rr)
            print(f"{retriever:<18} | Recall@{top_k}: {mean_recall:.4f} | MRR@{top_k}: {mrr:.4f}")
            failed_ids = [qid for qid, score in document_recall.items() if score == 0.0]
            print(f"  Missed queries ({len(failed_ids)}): {failed_ids}")    
            results[retriever]={
                f"Recall@{top_k}":mean_recall,
                f"MRR@{top_k}":mrr,
                f"  Missed queries ({len(failed_ids)})":failed_ids
            }
            #All those whose score is document recall is zero, means that no relevant
            #document got retrieved
            RESULTS_PATH.write_text(json.dumps(results,indent=2),encoding="utf-8")
        

