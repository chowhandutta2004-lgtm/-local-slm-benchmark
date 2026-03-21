"""
Local SLM App - Backend Server
===============================
This is the brain of our app. It:
1. Receives chat messages from the frontend
2. Sends them to Ollama (which runs the AI model locally)
3. Measures performance (speed, memory)
4. Returns the response + metrics to the frontend
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import httpx
import time
import json

from benchmark import run_benchmark, run_full_comparison, get_system_info
from structured import (
    generate_structured,
    run_temperature_experiment,
    STRUCTURED_TASKS,
)

# ──────────────────────────────────────────────
# CREATE THE APP
# ──────────────────────────────────────────────
# FastAPI() creates our web server application.
# Think of it as opening a restaurant — this is the restaurant itself.
app = FastAPI(title="Local SLM Benchmark App")

# ──────────────────────────────────────────────
# CORS MIDDLEWARE
# ──────────────────────────────────────────────
# CORS = Cross-Origin Resource Sharing
# Our frontend (running on, say, port 5500) needs to talk to our backend (port 8001).
# Browsers block this by default for security. CORS says "it's okay, let them talk."
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # Allow any frontend to connect
    allow_credentials=True,
    allow_methods=["*"],       # Allow GET, POST, etc.
    allow_headers=["*"],       # Allow any headers
)

# ──────────────────────────────────────────────
# OLLAMA CONFIG
# ──────────────────────────────────────────────
# This is where Ollama's local server runs after you install it.
# All communication with AI models goes through this URL.
OLLAMA_BASE_URL = "http://localhost:11434"

# The 3 models we'll compare
MODELS = ["phi3:mini", "llama3.2:3b", "gemma2:2b"]


# ──────────────────────────────────────────────
# REQUEST/RESPONSE MODELS (Pydantic)
# ──────────────────────────────────────────────
# These define the SHAPE of data coming in and going out.
# Pydantic validates the data automatically — if someone sends
# bad data, FastAPI returns a clear error.

class ChatRequest(BaseModel):
    """What the frontend sends us"""
    model: str       # Which model to use (e.g., "phi3:mini")
    prompt: str      # The user's message


class StructuredRequest(BaseModel):
    """Request for structured output generation"""
    model: str                      # Which model to use
    task: str                       # Task type: sentiment, entities, summary, code_review
    input: str                      # The text to process
    temperature: float = 0.0        # 0.0 = deterministic, 0.7 = creative


class TemperatureExperimentRequest(BaseModel):
    """Request for temperature comparison experiment"""
    model: str
    task: str
    input: str


class ChatResponse(BaseModel):
    """What we send back to the frontend"""
    model: str                # Which model answered
    response: str             # The AI's response text
    total_duration_ms: float  # Total time in milliseconds
    tokens_per_second: float  # How fast the model generated text
    token_count: int          # How many tokens (word-pieces) were generated
    time_to_first_token_ms: float  # How long before the first word appeared


# ──────────────────────────────────────────────
# API ENDPOINTS (Routes)
# ──────────────────────────────────────────────
# Endpoints are like menu items in our restaurant.
# Each one does something specific when called.

@app.get("/")
async def root():
    """Health check — just confirms the server is running"""
    return {"status": "running", "message": "Local SLM Benchmark App"}


@app.get("/models")
async def list_models():
    """
    GET /models
    Returns the list of available models from Ollama.
    The frontend calls this to populate the model dropdown.
    """
    async with httpx.AsyncClient() as client:
        response = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
        data = response.json()
        # Extract just the model names
        available = [m["name"] for m in data.get("models", [])]
        return {"models": available}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    POST /chat
    This is the main endpoint. It:
    1. Takes a prompt and model name
    2. Sends it to Ollama
    3. Measures how long it takes (benchmarking!)
    4. Returns the response + performance metrics

    Why POST? Because we're SENDING data (the prompt) to the server.
    GET is for retrieving data, POST is for sending data.
    """
    start_time = time.perf_counter()
    first_token_time = None
    full_response = ""
    token_count = 0

    # ── Call Ollama's API ──
    # We use "streaming" — Ollama sends the response word-by-word
    # instead of waiting for the entire response. This lets us measure
    # "time to first token" (how fast the model starts responding).
    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream(
            "POST",
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": request.model,
                "prompt": request.prompt,
                "stream": True,   # Stream = get tokens one by one
            },
        ) as stream:
            async for line in stream.aiter_lines():
                if not line:
                    continue
                chunk = json.loads(line)

                # Record when the first token arrives
                if first_token_time is None and chunk.get("response"):
                    first_token_time = time.perf_counter()

                # Accumulate the response text
                full_response += chunk.get("response", "")

                # Count tokens as they arrive
                if chunk.get("response"):
                    token_count += 1

                # Ollama sends done=true when finished
                if chunk.get("done"):
                    break

    end_time = time.perf_counter()

    # ── Calculate metrics ──
    total_duration = (end_time - start_time) * 1000  # Convert to ms
    ttft = ((first_token_time - start_time) * 1000) if first_token_time else 0
    tps = token_count / ((end_time - start_time)) if (end_time - start_time) > 0 else 0

    return ChatResponse(
        model=request.model,
        response=full_response,
        total_duration_ms=round(total_duration, 2),
        tokens_per_second=round(tps, 2),
        token_count=token_count,
        time_to_first_token_ms=round(ttft, 2),
    )


@app.post("/benchmark")
async def benchmark(request: ChatRequest):
    """
    POST /benchmark
    Runs a structured benchmark on a specific model.
    Sends multiple prompts and averages the results.
    Returns detailed performance data for comparison charts.
    """
    results = await run_benchmark(request.model, OLLAMA_BASE_URL)
    return results


@app.get("/benchmark/compare")
async def benchmark_compare():
    """
    GET /benchmark/compare
    The big one — benchmarks ALL 3 models with the same prompts
    and returns side-by-side comparison data.
    This powers the comparison chart in the frontend.
    """
    all_results = {}
    for model in MODELS:
        # Check if model is available before benchmarking
        async with httpx.AsyncClient() as client:
            tags = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            available = [m["name"] for m in tags.json().get("models", [])]
            if model in available:
                all_results[model] = await run_benchmark(model, OLLAMA_BASE_URL)
    return {"comparisons": all_results, "system_info": get_system_info()}


@app.get("/system")
async def system_info():
    """Returns info about the machine running the models"""
    return get_system_info()


# ──────────────────────────────────────────────
# PHASE 2: STRUCTURED OUTPUT ENDPOINTS
# ──────────────────────────────────────────────

@app.get("/structured/tasks")
async def list_structured_tasks():
    """
    GET /structured/tasks
    Returns available structured tasks and their schemas.
    The frontend uses this to show the task picker.
    """
    tasks = {}
    for key, config in STRUCTURED_TASKS.items():
        tasks[key] = {
            "name": config["name"],
            "description": config["description"],
            "example_output": config["example_output"],
        }
    return {"tasks": tasks}


@app.post("/structured/generate")
async def structured_generate(request: StructuredRequest):
    """
    POST /structured/generate
    The Phase 2 core endpoint. It:
    1. Sends a prompt designed to get JSON output
    2. Validates the JSON against a Pydantic schema
    3. Retries up to 3 times if validation fails
    4. Returns the structured result + retry metadata
    """
    result = await generate_structured(
        model=request.model,
        task=request.task,
        user_input=request.input,
        ollama_url=OLLAMA_BASE_URL,
        temperature=request.temperature,
    )
    return result


@app.post("/benchmark/full-single")
async def full_single_model(request: ChatRequest):
    """
    POST /benchmark/full-single
    Runs the full 30-prompt benchmark on ONE model at a time.
    The frontend calls this 3 times (once per model) to avoid timeout.
    """
    result = await run_benchmark(request.model, OLLAMA_BASE_URL, full=True)
    return result


@app.get("/benchmark/full-study-info")
async def full_study_info():
    """
    Returns model metadata and system info for the report header.
    Called once before running individual model benchmarks.
    """
    from benchmark import get_model_info, BENCHMARK_PROMPTS
    async with httpx.AsyncClient() as client:
        tags = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
        available = [m["name"] for m in tags.json().get("models", [])]

    models_to_test = [m for m in MODELS if m in available]
    model_infos = {}
    for model in models_to_test:
        model_infos[model] = await get_model_info(model, OLLAMA_BASE_URL)

    return {
        "models": models_to_test,
        "models_info": model_infos,
        "system_info": get_system_info(),
        "total_prompts": len(BENCHMARK_PROMPTS),
        "categories": list(set(p["category"] for p in BENCHMARK_PROMPTS)),
    }


@app.post("/structured/temperature-experiment")
async def temperature_experiment(request: TemperatureExperimentRequest):
    """
    POST /structured/temperature-experiment
    Runs the same prompt at different temperatures (0.0, 0.3, 0.7, 1.0)
    to demonstrate how temperature affects output determinism.
    This is the "wow factor" endpoint for your portfolio.
    """
    result = await run_temperature_experiment(
        model=request.model,
        task=request.task,
        user_input=request.input,
        ollama_url=OLLAMA_BASE_URL,
    )
    return result


# ──────────────────────────────────────────────
# SERVE FRONTEND (Static Files)
# ──────────────────────────────────────────────
# This lets us serve the frontend from the same server.
# No need for a separate file server — just run `python main.py`
# and open http://localhost:8001 in your browser.

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

@app.get("/app")
async def serve_frontend():
    """Serves the frontend HTML page"""
    return FileResponse(FRONTEND_DIR / "index.html")

# Mount static files (CSS, JS) — must be AFTER all API routes
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")


# ──────────────────────────────────────────────
# RUN THE SERVER
# ──────────────────────────────────────────────
# This block runs when you execute: python main.py
# uvicorn is the ASGI server that actually handles HTTP requests.
# host="0.0.0.0" means accept connections from any IP (not just localhost).
# port=8001 means the server runs at http://localhost:8001
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001, timeout_keep_alive=1800)
