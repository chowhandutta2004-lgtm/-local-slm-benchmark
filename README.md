# Local SLM Benchmark App

A full-stack benchmarking tool for comparing Small Language Models (SLMs) running locally via [Ollama](https://ollama.com). Chat with models, generate structured JSON output, experiment with temperature settings, and run a comprehensive 30-prompt study across 10 categories.

![Full Study Report](https://img.shields.io/badge/Prompts-30-blue) ![Models](https://img.shields.io/badge/Models-3-green) ![Categories](https://img.shields.io/badge/Categories-10-orange)

## Features

- **Chat** — Talk to any local model with real-time performance metrics (tokens/sec, latency, duration)
- **Structured Output** — Force models to return validated JSON with automatic retry on validation failure
- **Temperature Lab** — Run the same prompt at temperatures 0.0, 0.3, 0.7, and 1.0 to visualize how randomness affects output
- **Quick Benchmark** — Compare all models with 4 prompts for a fast overview
- **Full Study** — 30 prompts across 10 categories (reasoning, coding, creativity, summarization, instruction following, knowledge, math, classification, translation, extraction) with a generated technical report including rankings, per-category breakdowns, bar charts, and memory analysis

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Vanilla HTML/CSS/JS |
| Backend | Python, FastAPI, Pydantic |
| AI Runtime | Ollama (local inference) |
| Models | phi3:mini, llama3.2:3b, gemma2:2b |

## Setup

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed and running

### 1. Pull the models

```bash
ollama pull phi3:mini
ollama pull llama3.2:3b
ollama pull gemma2:2b
```

### 2. Install dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 3. Run

```bash
python main.py
```

Open **http://localhost:8001** in your browser. That's it — the frontend is served from the same server.

## Project Structure

```
local-slm-app/
├── backend/
│   ├── main.py           # FastAPI server + all API endpoints
│   ├── benchmark.py      # 30-prompt benchmark engine + rankings
│   ├── structured.py     # Structured JSON output + validation
│   └── requirements.txt
├── frontend/
│   ├── index.html        # UI layout (5 tabs)
│   ├── script.js         # All frontend logic
│   └── style.css         # Dark theme styling
└── README.md
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/models` | List available Ollama models |
| POST | `/chat` | Chat with a model + metrics |
| POST | `/benchmark` | Quick benchmark (4 prompts) |
| GET | `/benchmark/compare` | Compare all models (quick) |
| POST | `/benchmark/full-single` | Full benchmark one model (30 prompts) |
| GET | `/benchmark/full-study-info` | Study metadata before running |
| GET | `/structured/tasks` | List structured output tasks |
| POST | `/structured/generate` | Generate validated JSON output |
| POST | `/structured/temperature-experiment` | Temperature comparison experiment |
| GET | `/system` | System hardware info |
