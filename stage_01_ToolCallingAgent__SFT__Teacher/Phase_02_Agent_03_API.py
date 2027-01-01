#!/usr/bin/env python
import os
from fastapi import FastAPI
from pydantic import BaseModel

from stage01_ToolCallingAgent__CPT.Phase_02_Agent_02_Orchestrator import Agent

VLLM_PORT = int(os.environ.get("VLLM_PORT", 8000))
MODEL_NAME = os.environ.get("MODEL_NAME", "qwen2.5-1.5b-finetuned-ep-001")

app = FastAPI(title="ReflectLM Phase 2 — Single-Agent Tool-Calling Assistant")
agent = Agent(base_url=f"http://localhost:{VLLM_PORT}/v1", model_name=MODEL_NAME)


class ChatRequest(BaseModel):
    query: str
    max_iterations: int = 4


class ChatResponse(BaseModel):
    final_answer: str
    tool_calls_made: list
    n_iterations: int
    total_latency_s: float
    error: str | None


@app.get("/health")
def health():
    return {"status": "ok", "model_name": MODEL_NAME, "vllm_port": VLLM_PORT}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    agent.max_iterations = req.max_iterations
    trace = agent.run(req.query)
    return ChatResponse(
        final_answer=trace.final_answer,
        tool_calls_made=trace.tool_calls_made,
        n_iterations=trace.n_iterations,
        total_latency_s=trace.total_latency_s,
        error=trace.error,
    )