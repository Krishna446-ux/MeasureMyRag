import os
import json
from retriever import  Retriever_Output,RETRIEVERS,Retriever_Input
from generator import generate_answer, generator_answer, PipelineStageError, GeneratorLLMError
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field
import time
from openai import RateLimitError, APIConnectionError, APITimeoutError, APIStatusError
from pydantic import ValidationError
import argparse

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")
DATASET_PATH=REPO_ROOT/"tests"/"fastapi_qa_dataset_paths.json"
class JudgeLLMError(PipelineStageError):
    """Raised when the judge LLM fails after all retries."""
    pass
def call_judge_with_retry(fn,stage_name="judge_pipeline",error=JudgeLLMError,max_retries=3):
    last_error=None
    for attempt in range(max_retries):
        try:
            return fn()
        except RateLimitError as e:
            last_error=e
            wait = 60 if attempt == 0 else 90
            print(f"429 rate limit hit. Sleeping {wait}s...")
            time.sleep(wait)
        except (APIConnectionError, APITimeoutError, APIStatusError) as e:
            last_error=e
            wait = 5 * (attempt + 1)
            print(f"API error ({e}). Retrying in {wait}s...")
            time.sleep(wait)
        except (ValidationError, ValueError, TypeError) as e:
            last_error=e
            print(f"Schema/JSON parse failed: {e}")
    raise error(f"{stage_name} raised an error") from last_error

client = OpenAI(
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=os.getenv("GEMINI_API_KEY"),
)
class ChunkVerdict(BaseModel):
    chunk_id:int
    relevant:bool
    reason:str
    
class ClaimVerdict(BaseModel):
    claim:str
    supported:bool
    reason:str
    
class PipelineJudgeResult(BaseModel):
    chunk_verdicts: list[ChunkVerdict]
    claim_verdicts: list[ClaimVerdict]
    answer_relevancy_score: float = Field(ge=0.0, le=1.0)
    answer_relevancy_reason: str
    
# {
#     "id": "eval_013",
#     "question": "I've configured CORSMiddleware with an explicit allowed frontend origin but haven't specified allow_methods or max_age. Which HTTP methods are allowed by default for cross-origin requests, and how long can the browser cache a successful CORS preflight response?",
#     "ground_truth": "By default, allow_methods is ['GET'] and max_age is 600 seconds (10 minutes).",
#     "expected_sources": [
#       {
#         "doc_id": "1b46ab9d53508467",
#         "source": "docs/en/docs/tutorial/cors.md",
#         "context_text": "## Use `CORSMiddleware`\n\nYou can configure it in your **FastAPI** application using the `CORSMiddleware`.\n\n* Import `CORSMiddleware`.\n* Create a list of allowed origins (as strings).\n* Add it as a \"middleware\" to your **FastAPI** application.\n\nYou can also specify whether your backend allows:\n\n* Credentials (Authorization headers, Cookies, etc).\n* Specific HTTP methods (`POST`, `PUT`) or all of them with the wildcard `\"*\"`.\n* Specific HTTP headers or all of them with the wildcard `\"*\"`.\n\n{* ../../docs_src/cors/tutorial001.py hl[2,6:11,13:19] *}\n\n\nThe default parameters used by the `CORSMiddleware` implementation are restrictive by default, so you'll need to explicitly enable particular origins, methods, or headers, in order for browsers to be permitted to use them in a Cross-Domain context.\n\nThe following arguments are supported:\n\n* `allow_origins` - A list of origins that should be permitted to make cross-origin requests. E.g. `['https://example.org', 'https://www.example.org']`. You can use `['*']` to allow any origin.\n* `allow_origin_regex` - A regex string to match against origins that should be permitted to make cross-origin requests. e.g. `'https://.*\\.example\\.org'`.\n* `allow_methods` - A list of HTTP methods that should be allowed for cross-origin requests. Defaults to `['GET']`. You can use `['*']` to allow all standard methods.\n* `allow_headers` - A list of HTTP request headers that should be supported for cross-origin requests. Defaults to `[]`. You can use `['*']` to allow all headers. The `Accept`, `Accept-Language`, `Content-Language` and `Content-Type` headers are always allowed for [simple CORS requests](https://developer.mozilla.org/en-US/docs/Web/HTTP/CORS#simple_requests).\n* `allow_credentials` - Indicate that cookies should be supported for cross-origin requests. Defaults to `False`.\n\n    None of `allow_origins`, `allow_methods` and `allow_headers` can be set to `['*']` if `allow_credentials` is set to `True`. All of them must be [explicitly specified](https://developer.mozilla.org/en-US/docs/Web/HTTP/CORS#credentialed_requests_and_wildcards).\n\n* `expose_headers` - Indicate any response headers that should be made accessible to the browser. Defaults to `[]`.\n* `max_age` - Sets a maximum time in seconds for browsers to cache CORS responses. Defaults to `600`.\n\nThe middleware responds to two particular types of HTTP request..."
#       }
#     ]
#   }
    
# class generator_answer(BaseModel):
# answer: str
# cited_sources:list[str]
# context_chunk_ids: list[str]

system_prompt='''You are a strict RAG evaluator. Evaluate the retrieved chunks, the generated answer, and the user question.
1. Context Relevance: For each numbered chunk [Chunk 1]..[Chunk N], mark relevant=true ONLY if it contains information useful for answering the question.
2. Faithfulness: Extract every distinct factual claim from the Answer. Mark supported=true ONLY if the claim is directly stated in the provided chunks. Do not use outside knowledge. If the answer simply states that context is insufficient, return an empty claim_verdicts list.
3. Answer Relevance: Score from 0.0 to 1.0 how directly and completely the Answer addresses the Question (1.0 = fully answered, 0.0 = off-topic or wrong). Provide a 1-sentence reason.'''





RESULTS_PIPELINE_PATH = REPO_ROOT / "results" / "pipeline_eval.json"
RESULTS_GOLDEN_PATH = REPO_ROOT / "results" / "generator_golden.json"

def save_results(RESULTS_PATH:Path,data: dict):
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def compute_summary(pipeline_eval: dict, retriever: str, top_k: int):
    results = pipeline_eval["results"].values()
    n = len(results)
    pipeline_eval["summary"] = {
        "retriever": retriever,
        "top_k": top_k,
        "total_queries": n,
        "avg_context_relevance": round(sum(r["scores"]["context_relevance"] for r in results) / n, 4) if n else 0.0,
        "avg_faithfulness": round(sum(r["scores"]["faithfulness"] for r in results) / n, 4) if n else 0.0,
        "avg_answer_relevance": round(sum(r["scores"]["answer_relevance"] for r in results) / n, 4) if n else 0.0,
    }

def calculate_scores(retriever: str = "hybrid_markdown", top_k: int = 5,mode:str="pipeline"):
    # Resume if a previous run already saved progress
    RESULTS_PATH=REPO_ROOT/"results"/f"pipeline_{retriever}_k{top_k}.json" if mode=="pipeline" else RESULTS_GOLDEN_PATH
    if RESULTS_PATH.exists():
        with open(RESULTS_PATH, "r", encoding="utf-8") as f:
            pipeline_eval = json.load(f)
    else:
        pipeline_eval = {"summary": {}, "results": {}}

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    for query in dataset:
        qid = query["id"]
        question = query["question"]
        #Obviosuly query id is being treated as a key
        if qid in pipeline_eval["results"]:
            print(f"[{qid}] Already evaluated, skipping.")
            continue

        print(f"[{qid}] Evaluating...")
        if mode == "golden":
            # This is for generator eval: use expected sources as perfect retrieval context.
            chunks = [
                Retriever_Output(
                    chunk_id=src["doc_id"],
                    content=src["context_text"],
                    source=src["source"],
                    score=1.0,
                    title="",
                )
                for src in query["expected_sources"]
            ]
        else:
            inp = Retriever_Input(query=question, top_k=top_k)
            chunks = RETRIEVERS[retriever](inp)

        try:
            ans = generate_answer(question, chunks)
        except GeneratorLLMError as e:
            print(f"[{qid}] Generator failed due to error: {e}. Skipping for now.")
            continue

        formatted_chunks = "\n\n".join(
            f"[Chunk {i}]\n{chunk.content}" for i, chunk in enumerate(chunks, start=1)
        )
        user_prompt = f"""Question:
{question}

Retrieved Chunks:
{formatted_chunks}

Generated Answer:
{ans.answer}"""

        def _judge_call():
            return client.beta.chat.completions.parse(
                model="gemini-3.1-flash-lite",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format=PipelineJudgeResult,
                temperature=0,
            )
        try:
            response = call_judge_with_retry(_judge_call)
        except JudgeLLMError as e:
            print(f"[{qid}] Judge failed,Due to error{e} skipping for now.")
            continue
            

        verdict: PipelineJudgeResult = response.choices[0].message.parsed
        context_relevance = (
            sum(c.relevant for c in verdict.chunk_verdicts) / len(verdict.chunk_verdicts)
            if verdict.chunk_verdicts else 0.0
        )
        faithfulness = (
            sum(c.supported for c in verdict.claim_verdicts) / len(verdict.claim_verdicts)
            if verdict.claim_verdicts else 1.0
        )
        answer_relevance = verdict.answer_relevancy_score

        pipeline_eval["results"][qid] = {
            "question": question,
            "answer": ans.answer,
            "scores": {
                "context_relevance": round(context_relevance, 4),
                "faithfulness": round(faithfulness, 4),
                "answer_relevance": round(answer_relevance, 4),
            },
            "chunk_verdicts": [c.model_dump() for c in verdict.chunk_verdicts],
            "claim_verdicts": [c.model_dump() for c in verdict.claim_verdicts],
            "answer_relevancy_reason": verdict.answer_relevancy_reason,
        }

        compute_summary(pipeline_eval, retriever, top_k)
        save_results(RESULTS_PATH,pipeline_eval)
        time.sleep(5)  # Stay safely under Gemini 15 RPM

    return pipeline_eval


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["pipeline", "golden"],
        default="pipeline",
        help="pipeline = real retriever, golden = expected_sources context",
    )
    parser.add_argument("--retriever", default="hybrid_markdown")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    data = calculate_scores(retriever=args.retriever, top_k=args.top_k, mode=args.mode)
    print(f"\n=== {args.mode.upper()} Eval Summary ===")
    print(json.dumps(data["summary"], indent=2))
