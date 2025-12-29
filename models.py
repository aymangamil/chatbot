from pydantic import BaseModel
from typing import List

# Embedding schemas
class EmbeddingRequest(BaseModel):
    texts: List[str]

class EmbeddingResponse(BaseModel):
    embeddings: List[List[float]]

# Completion schemas
class CompletionRequest(BaseModel):
    context: str
    question: str

class CompletionResponse(BaseModel):
    answer: str
