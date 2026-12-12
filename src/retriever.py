from pydantic import BaseModel,validate_call
from vector_store import search_vector
#Later Planning to add Hieharchial chunking as a strategy

#Each function will take input 

class Retriever_Input(BaseModel):
    query:str
    top_k:int
    
    
class Retriever_Output(BaseModel):
    chunk_id:int
    content:str
    source:str
    title:str
    score:float
#fastapi_simple
#fastapi_markdown
@validate_call
def vector_simple(input:Retriever_Input)->list[Retriever_Output]:
    return list(map(lambda x:Retriever_Output(**x) ,search_vector("fastapi_simple",input.query,input.top_k)))

@validate_call
def vector_markdown(input:Retriever_Input)->list[Retriever_Output]:
    return list(map(lambda x:Retriever_Output(**x),search_vector("fastapi_markdown",input.query,input.top_k)))


    