"""
Benchmark Module — Phase 3: Full Model Comparison Study
=========================================================
Phase 1 had 4 prompts. Phase 3 expands to 30+ prompts across 10 categories,
tracks actual model memory from Ollama's API, and produces data for a
technical report.

WHY 30+ PROMPTS?
  - 4 prompts is a demo. 30+ is a study.
  - More data = more reliable averages (law of large numbers)
  - Covering many categories shows models' strengths and weaknesses
  - Hiring managers want to see rigorous methodology, not toy examples

CATEGORIES:
  We test 10 different abilities. Each category has 3 prompts = 30 total.
  This covers the full range of what SLMs are used for in production.
"""

import time
import json
import psutil
import httpx
from datetime import datetime


# ──────────────────────────────────────────────
# BENCHMARK PROMPTS — 30 prompts across 10 categories
# ──────────────────────────────────────────────

BENCHMARK_PROMPTS = [
    # ── REASONING (logical thinking) ──
    {"category": "reasoning", "prompt": "Explain why the sky is blue in exactly 3 sentences."},
    {"category": "reasoning", "prompt": "If all roses are flowers and some flowers fade quickly, can we conclude that some roses fade quickly? Explain your reasoning."},
    {"category": "reasoning", "prompt": "A bat and ball cost $1.10 total. The bat costs $1.00 more than the ball. How much does the ball cost? Show your work."},

    # ── CODING (code generation) ──
    {"category": "coding", "prompt": "Write a Python function that checks if a string is a palindrome."},
    {"category": "coding", "prompt": "Write a Python function that returns the Fibonacci sequence up to n numbers."},
    {"category": "coding", "prompt": "Write a Python function to find the second largest number in a list without using sort."},

    # ── CREATIVITY (creative writing) ──
    {"category": "creativity", "prompt": "Write a haiku about artificial intelligence."},
    {"category": "creativity", "prompt": "Write a 4-line poem about a robot learning to feel emotions."},
    {"category": "creativity", "prompt": "Create a creative product name and one-line tagline for an AI-powered alarm clock."},

    # ── SUMMARIZATION (compression) ──
    {"category": "summarization", "prompt": "Summarize the concept of machine learning in 2 sentences for a beginner."},
    {"category": "summarization", "prompt": "Summarize the differences between SQL and NoSQL databases in 3 bullet points."},
    {"category": "summarization", "prompt": "In one sentence, explain what an API is to someone who has never programmed."},

    # ── INSTRUCTION FOLLOWING (precision) ──
    {"category": "instruction", "prompt": "List exactly 5 programming languages. Number them 1-5. Do not add descriptions."},
    {"category": "instruction", "prompt": "Write exactly 3 sentences about the moon. Each must start with 'The'."},
    {"category": "instruction", "prompt": "Name 4 colors. Separate them with semicolons. No other text."},

    # ── KNOWLEDGE (factual recall) ──
    {"category": "knowledge", "prompt": "What is the capital of Australia and what is its approximate population?"},
    {"category": "knowledge", "prompt": "Explain the difference between TCP and UDP in networking."},
    {"category": "knowledge", "prompt": "What are the three states of matter and give one example of each?"},

    # ── MATH (numerical reasoning) ──
    {"category": "math", "prompt": "What is 17 * 24? Show your calculation steps."},
    {"category": "math", "prompt": "If a train travels at 60 mph for 2.5 hours, how far does it go?"},
    {"category": "math", "prompt": "What is 15% of 240? Show your work."},

    # ── CLASSIFICATION (categorization) ──
    {"category": "classification", "prompt": "Classify this as spam or not spam: 'Congratulations! You've won a free iPhone! Click here now!' Explain why."},
    {"category": "classification", "prompt": "Is the following a question, statement, or command: 'Please close the door.' Explain."},
    {"category": "classification", "prompt": "Categorize these as fruits or vegetables: tomato, banana, carrot, strawberry, broccoli."},

    # ── TRANSLATION (language tasks) ──
    {"category": "translation", "prompt": "Translate 'Hello, how are you today?' to French and Spanish."},
    {"category": "translation", "prompt": "Rewrite this in formal English: 'hey bro can u help me w/ this thing real quick'"},
    {"category": "translation", "prompt": "Convert this technical jargon to plain English: 'The API endpoint returns a 429 status code due to rate limiting.'"},

    # ── EXTRACTION (information pulling) ──
    {"category": "extraction", "prompt": "Extract the name, age, and city from: 'John Smith is a 34-year-old engineer living in Seattle.'"},
    {"category": "extraction", "prompt": "Extract all numbers from this text: 'The project took 3 months, cost $45,000, and involved 12 team members.'"},
    {"category": "extraction", "prompt": "Extract the date and event from: 'The company will launch its new product on March 15, 2025.'"},
]

# Quick subset for the fast "Compare All Models" button (original 4)
QUICK_BENCHMARK_PROMPTS = [
    {"category": "reasoning", "prompt": "Explain why the sky is blue in exactly 3 sentences."},
    {"category": "coding", "prompt": "Write a Python function that checks if a string is a palindrome."},
    {"category": "creativity", "prompt": "Write a haiku about artificial intelligence."},
    {"category": "summarization", "prompt": "Summarize the concept of machine learning in 2 sentences for a beginner."},
]


# ──────────────────────────────────────────────
# OLLAMA MODEL MEMORY TRACKING
# ──────────────────────────────────────────────

async def get_model_memory(model: str, ollama_url: str) -> dict:
    """
    Gets the ACTUAL memory usage of a model from Ollama's API.

    Ollama's /api/ps endpoint shows running models and their VRAM/RAM usage.
    This is much more accurate than measuring Python process memory,
    because the model runs INSIDE Ollama's process, not ours.

    This is critical for the report — it shows the real cost of running
    each model on your hardware.
    """
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{ollama_url}/api/ps")
            data = response.json()
            for m in data.get("models", []):
                if m.get("name") == model or m.get("model") == model:
                    size_bytes = m.get("size", 0)
                    size_vram = m.get("size_vram", 0)
                    return {
                        "model_ram_mb": round(size_bytes / (1024 * 1024), 2),
                        "model_vram_mb": round(size_vram / (1024 * 1024), 2),
                    }
    except Exception:
        pass
    return {"model_ram_mb": 0, "model_vram_mb": 0}


async def get_model_info(model: str, ollama_url: str) -> dict:
    """
    Gets model metadata from Ollama — parameter count, quantization, family.
    This goes into the technical report.
    """
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{ollama_url}/api/tags")
            data = response.json()
            for m in data.get("models", []):
                if m.get("name") == model:
                    details = m.get("details", {})
                    return {
                        "name": model,
                        "parameter_size": details.get("parameter_size", "unknown"),
                        "quantization": details.get("quantization_level", "unknown"),
                        "family": details.get("family", "unknown"),
                        "size_gb": round(m.get("size", 0) / (1024**3), 2),
                    }
    except Exception:
        pass
    return {"name": model, "parameter_size": "unknown", "quantization": "unknown",
            "family": "unknown", "size_gb": 0}


# ──────────────────────────────────────────────
# CORE BENCHMARK FUNCTIONS
# ──────────────────────────────────────────────

async def run_single_prompt(model: str, prompt: str, ollama_url: str) -> dict:
    """
    Sends ONE prompt to ONE model and measures everything.
    """
    process = psutil.Process()
    mem_before = process.memory_info().rss / (1024 * 1024)

    start_time = time.perf_counter()
    first_token_time = None
    full_response = ""
    token_count = 0

    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            async with client.stream(
                "POST",
                f"{ollama_url}/api/generate",
                json={"model": model, "prompt": prompt, "stream": True},
            ) as stream:
                async for line in stream.aiter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)

                    if first_token_time is None and chunk.get("response"):
                        first_token_time = time.perf_counter()

                    full_response += chunk.get("response", "")
                    if chunk.get("response"):
                        token_count += 1

                    if chunk.get("done"):
                        break
    except Exception as e:
        return {
            "response": f"Error: {str(e)}",
            "total_duration_ms": 0,
            "tokens_per_second": 0,
            "token_count": 0,
            "time_to_first_token_ms": 0,
            "memory_usage_mb": 0,
            "error": True,
        }

    end_time = time.perf_counter()
    mem_after = process.memory_info().rss / (1024 * 1024)

    total_duration = (end_time - start_time) * 1000
    ttft = ((first_token_time - start_time) * 1000) if first_token_time else 0
    tps = token_count / (end_time - start_time) if (end_time - start_time) > 0 else 0

    return {
        "response": full_response,
        "total_duration_ms": round(total_duration, 2),
        "tokens_per_second": round(tps, 2),
        "token_count": token_count,
        "time_to_first_token_ms": round(ttft, 2),
        "memory_usage_mb": round(mem_after - mem_before, 2),
    }


async def run_benchmark(model: str, ollama_url: str, full: bool = False) -> dict:
    """
    Runs benchmark prompts on a single model.
    full=False uses 4 quick prompts (for the "Compare All" button).
    full=True uses all 30 prompts (for Phase 3 study).
    """
    prompts = BENCHMARK_PROMPTS if full else QUICK_BENCHMARK_PROMPTS
    results = []

    for test in prompts:
        result = await run_single_prompt(model, test["prompt"], ollama_url)
        result["category"] = test["category"]
        result["prompt"] = test["prompt"]
        results.append(result)

    # Filter out errors for averaging
    valid = [r for r in results if not r.get("error")]
    if not valid:
        valid = results

    avg_tps = sum(r["tokens_per_second"] for r in valid) / len(valid)
    avg_ttft = sum(r["time_to_first_token_ms"] for r in valid) / len(valid)
    avg_duration = sum(r["total_duration_ms"] for r in valid) / len(valid)
    total_tokens = sum(r["token_count"] for r in valid)

    # Get model memory from Ollama
    model_memory = await get_model_memory(model, ollama_url)

    # Per-category breakdown
    categories = {}
    for r in valid:
        cat = r["category"]
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(r)

    category_averages = {}
    for cat, cat_results in categories.items():
        category_averages[cat] = {
            "avg_tokens_per_second": round(
                sum(r["tokens_per_second"] for r in cat_results) / len(cat_results), 2
            ),
            "avg_duration_ms": round(
                sum(r["total_duration_ms"] for r in cat_results) / len(cat_results), 2
            ),
            "avg_ttft_ms": round(
                sum(r["time_to_first_token_ms"] for r in cat_results) / len(cat_results), 2
            ),
            "total_tokens": sum(r["token_count"] for r in cat_results),
            "prompt_count": len(cat_results),
        }

    return {
        "model": model,
        "prompt_count": len(prompts),
        "individual_results": results,
        "averages": {
            "tokens_per_second": round(avg_tps, 2),
            "time_to_first_token_ms": round(avg_ttft, 2),
            "total_duration_ms": round(avg_duration, 2),
            "total_tokens": total_tokens,
        },
        "category_averages": category_averages,
        "model_memory": model_memory,
    }


async def run_full_comparison(models: list[str], ollama_url: str) -> dict:
    """
    Phase 3: Full comparison study across all models with 30 prompts.
    Returns comprehensive data for the technical report.

    This is the centerpiece of the portfolio project.
    """
    results = {}
    model_infos = {}

    for model in models:
        # Get model metadata
        model_infos[model] = await get_model_info(model, ollama_url)

        # Run full 30-prompt benchmark
        results[model] = await run_benchmark(model, ollama_url, full=True)

    # Build the report data
    report = {
        "title": "Local SLM Benchmark Report",
        "timestamp": datetime.now().isoformat(),
        "system_info": get_system_info(),
        "models_tested": model_infos,
        "total_prompts_per_model": len(BENCHMARK_PROMPTS),
        "categories_tested": list(set(p["category"] for p in BENCHMARK_PROMPTS)),
        "results": results,
        "rankings": build_rankings(results),
    }

    return report


def build_rankings(results: dict) -> dict:
    """
    Analyzes all model results and determines rankings.
    Who's fastest? Who generates most tokens? Who starts quickest?

    This is the analysis that makes the report valuable —
    raw numbers are useless without interpretation.
    """
    models = list(results.keys())
    if not models:
        return {}

    # Overall rankings
    speed_ranking = sorted(
        models, key=lambda m: results[m]["averages"]["tokens_per_second"], reverse=True
    )
    latency_ranking = sorted(
        models, key=lambda m: results[m]["averages"]["time_to_first_token_ms"]
    )
    duration_ranking = sorted(
        models, key=lambda m: results[m]["averages"]["total_duration_ms"]
    )
    verbosity_ranking = sorted(
        models, key=lambda m: results[m]["averages"]["total_tokens"], reverse=True
    )

    # Per-category winners
    all_categories = set()
    for m in models:
        all_categories.update(results[m].get("category_averages", {}).keys())

    category_winners = {}
    for cat in all_categories:
        cat_speeds = {}
        for m in models:
            cat_avg = results[m].get("category_averages", {}).get(cat)
            if cat_avg:
                cat_speeds[m] = cat_avg["avg_tokens_per_second"]
        if cat_speeds:
            winner = max(cat_speeds, key=cat_speeds.get)
            category_winners[cat] = {
                "fastest_model": winner,
                "speed": cat_speeds[winner],
                "all_speeds": cat_speeds,
            }

    # Memory comparison
    memory_ranking = sorted(
        models,
        key=lambda m: results[m].get("model_memory", {}).get("model_ram_mb", 0),
    )

    return {
        "fastest_generation": speed_ranking,
        "lowest_latency": latency_ranking,
        "shortest_duration": duration_ranking,
        "most_verbose": verbosity_ranking,
        "lowest_memory": memory_ranking,
        "category_winners": category_winners,
        "summary": {
            "best_speed": speed_ranking[0] if speed_ranking else None,
            "best_latency": latency_ranking[0] if latency_ranking else None,
            "best_overall_time": duration_ranking[0] if duration_ranking else None,
            "most_efficient_memory": memory_ranking[0] if memory_ranking else None,
        },
    }


def get_system_info() -> dict:
    """Returns hardware info about the machine."""
    mem = psutil.virtual_memory()
    return {
        "cpu_count": psutil.cpu_count(logical=True),
        "cpu_percent": psutil.cpu_percent(interval=0.5),
        "ram_total_gb": round(mem.total / (1024**3), 2),
        "ram_available_gb": round(mem.available / (1024**3), 2),
        "ram_used_percent": mem.percent,
    }
