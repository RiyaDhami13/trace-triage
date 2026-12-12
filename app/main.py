"""FastAPI entry point for the local Ollama + Sentry TraceTriage demo."""
from __future__ import annotations

import os
import urllib.error
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
import sentry_sdk

load_dotenv()


def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


environment = os.getenv("SENTRY_ENVIRONMENT", "development")
is_production = environment.lower() in {"prod", "production"}
sample_rate = 0.1 if is_production else 1.0
capture_ai_content = env_bool("SENTRY_CAPTURE_AI_CONTENT", default=True)
ollama_model = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")

# Only the Sentry SDK sends data off this computer. The model call itself goes
# to the local Ollama server at 127.0.0.1; no hosted model API key is required.
sentry_sdk.init(
    dsn=os.getenv("SENTRY_DSN") or None,
    environment=environment,
    release=os.getenv("SENTRY_RELEASE", "trace-triage@0.1.0"),
    data_collection={
        "gen_ai": {
            "inputs": capture_ai_content,
            "outputs": capture_ai_content,
        }
    },
    traces_sample_rate=sample_rate,
    profile_session_sample_rate=sample_rate,
    profile_lifecycle="trace",
)

from agent import AgentLoopLimitError, ToolExecutionError, run_agent  # noqa: E402

app = FastAPI(title="TraceTriage")


class TriageRequest(BaseModel):
    issue: str = Field(min_length=10, max_length=4000)
    mode: str = "retrieval"
    reproduce_bug: bool = False
    conversation_id: str | None = None


@app.get("/")
async def read_root() -> dict[str, str]:
    """Basic service health check."""
    sentry_sdk.logger.info(
        "Health check handled in {environment}",
        environment=environment,
    )
    return {
        "status": "ok",
        "service": "trace-triage",
        "environment": environment,
    }


@app.get("/demo", include_in_schema=False)
async def demo_page():
    """Serve the browser UI; API requests remain same-origin on Windows."""
    page = Path(__file__).resolve().parent.parent / "static" / "index.html"
    return FileResponse(page, media_type="text/html")


@app.get("/api/health")
async def health() -> dict[str, bool | str]:
    return {
        "service": "trace-triage",
        "ollama_model": ollama_model,
        "ollama_url_configured": bool(os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")),
        "sentry_configured": bool(os.getenv("SENTRY_DSN", "").strip()),
        "ai_content_capture": capture_ai_content,
    }


@app.post("/api/triage", response_model=None)
async def triage(payload: TriageRequest):
    if payload.mode not in {"retrieval", "full_context"}:
        raise HTTPException(status_code=422, detail="mode must be retrieval or full_context")

    try:
        return await run_in_threadpool(
            run_agent,
            payload.issue,
            payload.conversation_id or "",
            payload.mode,
            payload.reproduce_bug,
        )
    except ToolExecutionError as exc:
        return JSONResponse(
            status_code=502,
            content={
                "error": "A tool call failed; inspect its execute_tool span in Sentry.",
                "tool": exc.tool_name,
                "cause_type": exc.cause_type,
                "hint": "This is expected in bug-reproduction mode. Turn it off for the corrected schema.",
            },
        )
    except AgentLoopLimitError as exc:
        sentry_sdk.capture_exception(exc)
        return JSONResponse(
            status_code=502,
            content={"error": "The local model did not finish the tool loop.", "hint": "Check the trace, then retry once."},
        )
    except (urllib.error.URLError, TimeoutError) as exc:
        sentry_sdk.capture_exception(exc)
        return JSONResponse(
            status_code=502,
            content={
                "error": "Could not reach the local Ollama server.",
                "detail": type(exc).__name__,
                "hint": "Keep the PowerShell window running `ollama serve` open, then retry.",
            },
        )
    except Exception as exc:
        sentry_sdk.capture_exception(exc)
        return JSONResponse(
            status_code=500,
            content={"error": "Unexpected local agent error. Check Sentry and the server terminal."},
        )
