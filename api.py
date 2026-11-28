"""FastAPI service wrapping the SpotifyCares AI support agent.

Run locally:   uvicorn api:app --reload
Interactive docs (auto-generated):   http://localhost:8000/docs
"""
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from groq import Groq
from pydantic import BaseModel, Field, field_validator

import pipeline
from retrieval import ResolutionRetriever

load_dotenv()
logger = logging.getLogger("api")

RESOLVED_PAIRS_PATH = ROOT / "data" / "processed" / "resolved_pairs.csv"


# ---------- Request / response models ----------
class AskRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The customer's message.",
        examples=["I was charged twice this month, please help"],
    )

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must not be blank")
        return value


class GroundingExample(BaseModel):
    customer_text: str
    reply_text: str
    similarity: float


class AskResponse(BaseModel):
    intent: str = Field(description="One of the 7 intent categories.")
    drafted_reply: str
    decision: str = Field(description="AUTO_HANDLE or ESCALATE.")
    reason: str = Field(description="One-sentence explanation of the decision.")
    grounding: list[GroundingExample] = Field(
        description="Similar past cases the reply was grounded in (may be empty)."
    )


# ---------- App startup: build expensive objects once ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY environment variable is not set. "
            "Put it in a .env file or export it before starting the server."
        )
    app.state.client = Groq(api_key=api_key)
    app.state.retriever = ResolutionRetriever(pd.read_csv(RESOLVED_PAIRS_PATH))
    logger.info("Startup complete: Groq client and retriever ready.")
    yield


app = FastAPI(
    title="SpotifyCares AI Support Agent API",
    description=(
        "Classifies a customer message, retrieves similar past resolutions, "
        "drafts a grounded reply, and decides whether to auto-handle or escalate."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------- Endpoints ----------
@app.get("/")
def root():
    return {"message": "SpotifyCares AI Support Agent API is running.", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok"}


# Plain `def` (not `async def`): the pipeline makes blocking network calls,
# so FastAPI runs this in a worker thread instead of freezing the event loop.
@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, request: Request):
    client = request.app.state.client
    retriever = request.app.state.retriever
    try:
        intent = pipeline.classify_intent(client, body.query)
        reply, retrieved = pipeline.draft_reply(client, retriever, body.query, intent)
        decision, reason = pipeline.decide_escalation(
            client, body.query, intent, retrieved, reply
        )
    except RuntimeError as exc:  # call_groq raises this once all retries are used up
        logger.error("LLM call failed: %s", exc)
        raise HTTPException(
            status_code=502,
            detail="The language model service failed after several retries. Please try again later.",
        )
    return AskResponse(
        intent=intent,
        drafted_reply=reply,
        decision=decision,
        reason=reason,
        grounding=[GroundingExample(**r) for r in retrieved],
    )
