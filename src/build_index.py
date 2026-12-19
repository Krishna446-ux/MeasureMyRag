
'''
Builds the index when new chunkig gets introduced
Scans the collections and bm_25 store, and which ever is new 
get selected, docs are ingested,chunks are formed
'''
from pathlib import Path

from config import CHROMADB_PATH,BM_25_PATH,INGESTION_PATH
from ingest import load_docs
from chunking import CHUNKERS
from bm25_store import bm25_store_exists, load_create_bm25,delete_bm25_store
from vector_store import save_collections,collections_exists,delete_collections
import argparse
if __name__=="__main__":
    
    parser = argparse.ArgumentParser(
        description="BuildIndex For VectorStore and BM25_Store"
    )
    #Select your specific strat on which you want to run,
    #Otherwise checks for the new one
    parser.add_argument("--strategy",choices=["all", *CHUNKERS.keys()],default="all",type=str,help="Strategy used for chunking")
    
    #Force 
    parser.add_argument("--force",action="store_true",help="Runs each one again, remove the current")
    
    args=parser.parse_args()
    #Lazy Loading
    files=None
    print(f"Strategy:{args.strategy} Force:{args.force}")
    for name,chunk_fn in CHUNKERS.items():
        print(f"Processing {name} chunking strategy")
        collections_name=f"fastapi_{name}"
        bm_25_name=BM_25_PATH/f"{name}"
        if args.strategy !="all" and name!=args.strategy:
            continue
        else:
            chunks=None
            if args.force:
                print(f"Force deleting collections and bm_25 store for the chunking {name}")
                delete_collections(collections_name)
                delete_bm25_store(bm_25_name)
            
            if not bm25_store_exists(bm_25_name):
                if files is None:
                    print(f"Loading files")
                    files=load_docs(INGESTION_PATH)
                if chunks is None:
                    print(f"Loading chunks")
                    chunks=chunk_fn(files)
                print(f"Creating store for {name}")
                store=load_create_bm25(chunks,BM_25_PATH/f"{name}")
                print(f"Store is created")
            else:
                print(f"Store was already present skipping")
            if not collections_exists(collections_name):
                if files is None:
                    print(f"Loading files")
                    files=load_docs(INGESTION_PATH)
                if chunks is None:
                    print(f"Loading chunks")
                    chunks=chunk_fn(files)
                print(f"Creating collections for {name}")
                save_collections(chunks,collections_name)
                print(f"Created collections for {name}")
                
            else:
                print(f"Collections was already present skipping")

        
            
            
            
            
            
              
                
        
        


