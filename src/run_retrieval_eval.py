import argparse,json
import sys
from retriever import RETRIEVERS
from config import RETRIEVER_EVAL_PATH,TARGET_RETRIEVER,MIN_RECALL_5,MIN_MRR_5
from evals.retriever_eval import retriever_data

parser=argparse.ArgumentParser(
     description="Retriever Evaluations"
)

parser.add_argument("--retriever",choices=["all",*RETRIEVERS.keys()],type=str,default="all",help="Default check all strategies")
parser.add_argument("--force",action="store_true",help="Forces to retriever on each retrieval strat")
parser.add_argument("--top_k",type=int,default=5,help="Forces to retriever on each retrieval strat")

args=parser.parse_args()

if __name__=="__main__":
    # eval_data=json.loads(RETRIEVER_EVAL_PATH.read_text(encoding="utf-8"))
    if RETRIEVER_EVAL_PATH.exists():
        print(f"Loading retriever eval_data")
        eval_data = json.loads(RETRIEVER_EVAL_PATH.read_text(encoding="utf-8"))
    else:
        print(f"No retriever eval_data found")
        eval_data = {}
    print(f"Retriever:{args.retriever} Force:{args.force} top_k:{args.top_k}")
    for name,retriever_func in RETRIEVERS.items():
        print(f"Processing {name} retriever")
        if args.retriever!="all" and args.retriever!=name:
            continue
        else:
            if args.force or name not in eval_data:
                data=retriever_data(name,args.top_k)
                eval_data[name]=data
        
    # RETRIEVER_EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)  # Creates the folder if missing
    RETRIEVER_EVAL_PATH.write_text(json.dumps(eval_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Data at {RETRIEVER_EVAL_PATH}")
    
    if eval_data[TARGET_RETRIEVER][f"Recall@{args.top_k}"]>=MIN_RECALL_5 and eval_data[TARGET_RETRIEVER][f"MRR@{args.top_k}"]>=MIN_MRR_5:
        print(f"PASS: {TARGET_RETRIEVER} Recall={eval_data[TARGET_RETRIEVER][f"Recall@{args.top_k}"]:.4f}, MRR={eval_data[TARGET_RETRIEVER][f"MRR@{args.top_k}"]:.4f}")
    else:
        print(f"FAIL: {TARGET_RETRIEVER} Recall={eval_data[TARGET_RETRIEVER][f"Recall@{args.top_k}"]:.4f}, MRR={eval_data[TARGET_RETRIEVER][f"MRR@{args.top_k}"]:.4f}")
        sys.exit(1)
            
                