from fastapi import FastAPI
from models import CompletionRequest, CompletionResponse
from config import LLM_MODEL
from vllm import LLM

app = FastAPI(title="LLM Completion Service")

# load HF model with vLLM
llm = LLM(LLM_MODEL)

@app.post("/generate", response_model=CompletionResponse)
def generate(req: CompletionRequest):
    prompt = f"""
You are an educational assistant.
Answer clearly and accurately using the given context.

Context:
{req.context}

Question:
{req.question}

Answer:
"""
    # generate output
    outputs = llm.generate(prompt)
    answer = next(outputs).text.strip()
    return {"answer": answer}

# لتشغيل:
# uvicorn llm_api:app --host 0.0.0.0 --port 8001
