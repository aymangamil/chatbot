from fastapi import FastAPI
from sentence_transformers import SentenceTransformer
from models import EmbeddingRequest, EmbeddingResponse
from config import EMBEDDING_MODEL

app = FastAPI(title="Embedding Service")

model = SentenceTransformer(EMBEDDING_MODEL)

@app.post("/embed", response_model=EmbeddingResponse)
def embed(req: EmbeddingRequest):
    texts = [f"query: {t}" for t in req.texts]
    vectors = model.encode(
        texts,
        normalize_embeddings=True
    )
    return {"embeddings": vectors.tolist()}


