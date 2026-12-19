from __future__ import annotations
import time
from jsonschema import ValidationError
from pydantic import BaseModel
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, NotFoundError

from retriever import Retriever_Input, Retriever_Output,RETRIEVERS

OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_MODEL = "qwen3:4b-instruct-2507-q4_K_M"

_client = OpenAI(
    base_url=OLLAMA_BASE_URL, 
    api_key="ollama"
)

class PipelineStageError(Exception):
    """Base exception for pipeline failures."""
    pass

class GeneratorLLMError(PipelineStageError):
    """Raised when the generator LLM fails after all retries."""
    pass



SYSTEM_PROMPT = """You are a grounded question-answering assistant for FastAPI documentation.

Rules:
- Answer ONLY using the provided FastAPI context chunks.
- Do NOT add outside knowledge, assumptions, or general advice not supported by the context.
- If the context does not contain enough information to answer the question, say so explicitly (e.g., "The provided context does not contain enough information to answer this question.").
- When you use information from the context, cite the source file path(s) you relied on.
- Keep the answer concise and factual.
"""

class generator_answer(BaseModel):
    answer: str
    cited_sources:list[str]
    context_chunk_ids: list[str]
    
# How a RAG Generator Works Under the Hood ?
# Context Assembly (Formatting):
# You don't just dump raw strings into the prompt. You label each chunk with an index and its source file path (e.g., [Chunk 1 | docs/en/docs/tutorial/request-files.md]\n<text>). Why? So the model knows where each fact came from, and you can track exact citations.

# Grounding Boundary (System Prompt):
# LLMs like qwen3:4b already know FastAPI from pre-training. Without a strict system prompt, if your retriever misses eval_006, the LLM will still answer it correctly from memory—which hides retrieval bugs and destroys your Faithfulness metric. Your system prompt forces it to treat the retrieved chunks as the entire universe of truth.

# Deterministic Decoding (temperature=0):
# Setting temperature=0 removes randomness. For the same question and same chunks, you want the generator to return the same answer every time you run an evaluation, so metric changes reflect real code changes—not sampling luck.

# Structured Output Return:
# Instead of just returning a raw string, returning a dictionary/Pydantic object with answer, sources (deduplicated file paths), and optionally the raw chunks makes wiring it into DeepEval or a future FastAPI endpoint trivial.

def _format_context(chunks: list[Retriever_Output]) -> str:
    if not chunks:
        return "(no context retrieved)"
    parts: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        # Retriever_Output fields: chunk_id, content, source, title, score
        #Python implictly joins strnig that sit together with
        #\n or whitespace 
        
        parts.append(
            f"[Chunk {i}]\n"
            f"Source: {chunk.source}\n"
            f"Title: {chunk.title}\n"
            f"Content:\n{chunk.content}"
        )
#         • parts is your list of individual strings (one 
#           string per chunk, created by parts.append(...)).
# • "\n\n---\n\n" is the separator placed between items:
# 	• \n\n — creates a blank line after the previous chunk.
# 	• --- — draws a clean Markdown horizontal divider.
# 	• \n\n — creates a blank line before the next chunk.

    return "\n\n---\n\n".join(parts)
def call_judge_with_retry(fn, stage_name="generator",error=GeneratorLLMError,max_retries=3):
    last_error=None
    for attempt in range(max_retries):
        try:
            return fn()
        except (APIConnectionError, APITimeoutError, APIStatusError) as e:
            last_error=e
            wait = 5 * (attempt + 1)
            print(f"Generator API error ({e}).Make sure to run Ollama Serve Retrying in {wait}s...")
            time.sleep(wait)
        
    raise error(f"{stage_name} raised an error") from last_error

def generate_answer(query: str, chunks: list[Retriever_Output]) -> generator_answer:
    """
    Generate a grounded answer from retrieved FastAPI documentation chunks.

    Returns:
        dict with keys:
            - answer: str
            - cited_sources: list[str] (unique source paths from provided chunks)
            - context_chunk_ids: list[str]
    """
    context = _format_context(chunks)
    cited_sources = list(dict.fromkeys(chunk.source for chunk in chunks))

    user_prompt = (
        f"Question:\n{query}\n\n"
        f"FastAPI context chunks:\n{context}\n\n"
        "Instructions:\n"
        "- Use only the context above.\n"
        "- If the context is insufficient, state that clearly.\n"
        "- End your answer with a 'Sources:' line listing the source file path(s) you cited."
    )

    
    def _judge_call():
        return _client.chat.completions.create(
        model=OLLAMA_MODEL,
        temperature=0,
        timeout=120,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    
    response = call_judge_with_retry(_judge_call)
    answer = (response.choices[0].message.content or "").strip()

    return generator_answer(
        answer=answer,
        cited_sources= cited_sources,
        context_chunk_ids= [chunk.chunk_id for chunk in chunks],
    )
    
    
if __name__=="__main__":
    query=input("Enter the query :")
    input=Retriever_Input(query=query,top_k=10)
    chunks=RETRIEVERS["bm25_markdown"](input)
    print(generate_answer(query,chunks).model_dump_json(indent=2))
