"""
Phase 2: Structured Output & Determinism
==========================================
This is what separates a toy project from production-grade AI engineering.

THE PROBLEM:
  LLMs return free-form text. But real apps need STRUCTURED data.
  Example: You ask "Extract the name and age from this text."
  - Bad:  "The person's name is John and they are 25 years old."
  - Good: {"name": "John", "age": 25}

  The "good" answer is JSON — a machine-readable format that your code
  can actually USE (store in a database, display in a UI, etc.).

THE SOLUTION:
  1. Tell the model to respond in JSON format (via the prompt)
  2. Validate the response with Pydantic (check if it matches our schema)
  3. If invalid, RETRY with a corrected prompt (retry logic)
  4. If still invalid after max retries, fail gracefully

WHY THIS MATTERS:
  In production, you can't just hope the model returns the right format.
  You need GUARANTEES. This is called "deterministic output" — you control
  the shape of what comes back, even though the model is probabilistic.

TEMPERATURE:
  Temperature controls how "random" the model's output is:
  - temp=0.0 → Very deterministic. Same prompt = nearly same answer every time.
               Best for structured data, factual Q&A.
  - temp=0.7 → More creative. Same prompt = different answers each time.
               Best for creative writing, brainstorming.
  - temp=1.0+ → Wild and unpredictable. Often incoherent.

  We'll experiment with this and MEASURE the difference.
"""

from pydantic import BaseModel, ValidationError
from typing import Optional
import httpx
import json
import time


# ──────────────────────────────────────────────
# OUTPUT SCHEMAS (Pydantic Models)
# ──────────────────────────────────────────────
# These define EXACTLY what shape of JSON we expect from the model.
# If the model returns anything that doesn't match, Pydantic rejects it.

class SentimentResult(BaseModel):
    """Schema for sentiment analysis output"""
    sentiment: str          # "positive", "negative", or "neutral"
    confidence: float       # 0.0 to 1.0 — how sure the model is
    reasoning: str          # Why it chose this sentiment


class EntityResult(BaseModel):
    """Schema for named entity extraction"""
    entities: list[dict]    # List of {name, type, context}
    count: int              # How many entities found


class SummaryResult(BaseModel):
    """Schema for text summarization"""
    summary: str            # The summary text
    key_points: list[str]   # Bullet points
    word_count: int         # Word count of summary


class CodeReviewResult(BaseModel):
    """Schema for code review output"""
    issues: list[dict]      # List of {severity, description, suggestion}
    overall_quality: str    # "good", "fair", "poor"
    score: int              # 1-10 rating


# ──────────────────────────────────────────────
# SCHEMA REGISTRY
# ──────────────────────────────────────────────
# Maps task names to their schemas, prompts, and example outputs.
# This is how the frontend knows what structured tasks are available.

STRUCTURED_TASKS = {
    "sentiment": {
        "name": "Sentiment Analysis",
        "description": "Analyze the sentiment of a given text",
        "schema": SentimentResult,
        "prompt_template": (
            "Analyze the sentiment of the following text. "
            "Respond with ONLY a JSON object in this exact format:\n"
            '{{"sentiment": "positive|negative|neutral", '
            '"confidence": 0.0-1.0, '
            '"reasoning": "brief explanation"}}\n\n'
            "Text to analyze: {input}"
        ),
        "example_output": {
            "sentiment": "positive",
            "confidence": 0.85,
            "reasoning": "The text expresses enthusiasm and satisfaction."
        },
    },
    "entities": {
        "name": "Entity Extraction",
        "description": "Extract named entities (people, places, organizations) from text",
        "schema": EntityResult,
        "prompt_template": (
            "Extract all named entities from the following text. "
            "Respond with ONLY a JSON object in this exact format:\n"
            '{{"entities": [{{"name": "entity name", "type": "person|place|organization|date|other", '
            '"context": "how it appears in text"}}], '
            '"count": number_of_entities}}\n\n'
            "Text: {input}"
        ),
        "example_output": {
            "entities": [{"name": "Google", "type": "organization", "context": "tech company"}],
            "count": 1
        },
    },
    "summary": {
        "name": "Structured Summary",
        "description": "Summarize text into a structured format with key points",
        "schema": SummaryResult,
        "prompt_template": (
            "Summarize the following text. "
            "Respond with ONLY a JSON object in this exact format:\n"
            '{{"summary": "2-3 sentence summary", '
            '"key_points": ["point 1", "point 2", "point 3"], '
            '"word_count": number}}\n\n'
            "Text: {input}"
        ),
        "example_output": {
            "summary": "A brief summary here.",
            "key_points": ["Point 1", "Point 2"],
            "word_count": 15
        },
    },
    "code_review": {
        "name": "Code Review",
        "description": "Review code and return structured feedback",
        "schema": CodeReviewResult,
        "prompt_template": (
            "Review the following code. "
            "Respond with ONLY a JSON object in this exact format:\n"
            '{{"issues": [{{"severity": "high|medium|low", '
            '"description": "what is wrong", '
            '"suggestion": "how to fix it"}}], '
            '"overall_quality": "good|fair|poor", '
            '"score": 1-10}}\n\n'
            "Code:\n```\n{input}\n```"
        ),
        "example_output": {
            "issues": [{"severity": "medium", "description": "No error handling", "suggestion": "Add try-except"}],
            "overall_quality": "fair",
            "score": 6
        },
    },
}


# ──────────────────────────────────────────────
# CORE: STRUCTURED GENERATION WITH RETRY
# ──────────────────────────────────────────────

async def generate_structured(
    model: str,
    task: str,
    user_input: str,
    ollama_url: str,
    temperature: float = 0.0,
    max_retries: int = 3,
) -> dict:
    """
    The main function. Sends a prompt, validates the response, retries if needed.

    FLOW:
    1. Build the prompt using the task's template
    2. Send to Ollama with the specified temperature
    3. Try to parse the response as JSON
    4. Validate against the Pydantic schema
    5. If invalid → retry with a correction prompt
    6. Return the result + metadata (retries used, validation status)

    Parameters:
    - model: which Ollama model to use
    - task: which structured task (sentiment, entities, etc.)
    - user_input: the text to process
    - ollama_url: Ollama API base URL
    - temperature: controls randomness (0.0 = deterministic, 0.7 = creative)
    - max_retries: how many times to retry on invalid output
    """

    if task not in STRUCTURED_TASKS:
        return {"error": f"Unknown task: {task}. Available: {list(STRUCTURED_TASKS.keys())}"}

    task_config = STRUCTURED_TASKS[task]
    schema_class = task_config["schema"]
    prompt = task_config["prompt_template"].format(input=user_input)

    attempts = []
    last_error = None

    for attempt in range(max_retries):
        start_time = time.perf_counter()

        # ── If this is a retry, add the error to the prompt ──
        # This is called "self-correction" — we tell the model what it did wrong
        if attempt > 0 and last_error:
            prompt = (
                f"Your previous response was invalid JSON. Error: {last_error}\n"
                f"Please try again. Respond with ONLY valid JSON, no other text.\n\n"
                f"{task_config['prompt_template'].format(input=user_input)}\n\n"
                f"Example of valid output: {json.dumps(task_config['example_output'])}"
            )

        # ── Call Ollama ──
        raw_response = await call_ollama(model, prompt, ollama_url, temperature)
        end_time = time.perf_counter()
        duration_ms = round((end_time - start_time) * 1000, 2)

        # ── Try to parse JSON from the response ──
        parsed_json, parse_error = extract_json(raw_response)

        if parse_error:
            last_error = parse_error
            attempts.append({
                "attempt": attempt + 1,
                "success": False,
                "error": parse_error,
                "raw_response": raw_response[:500],  # Truncate for readability
                "duration_ms": duration_ms,
            })
            continue

        # ── Validate with Pydantic ──
        try:
            validated = schema_class(**parsed_json)
            # Success!
            attempts.append({
                "attempt": attempt + 1,
                "success": True,
                "duration_ms": duration_ms,
            })

            return {
                "status": "success",
                "task": task,
                "model": model,
                "temperature": temperature,
                "result": validated.model_dump(),
                "raw_response": raw_response,
                "attempts": attempts,
                "total_attempts": attempt + 1,
                "total_duration_ms": round(sum(a["duration_ms"] for a in attempts), 2),
            }

        except ValidationError as e:
            last_error = str(e)
            attempts.append({
                "attempt": attempt + 1,
                "success": False,
                "error": f"Schema validation failed: {last_error}",
                "raw_response": raw_response[:500],
                "duration_ms": duration_ms,
            })

    # ── All retries exhausted — graceful failure ──
    return {
        "status": "failed",
        "task": task,
        "model": model,
        "temperature": temperature,
        "result": None,
        "error": f"Failed after {max_retries} attempts. Last error: {last_error}",
        "attempts": attempts,
        "total_attempts": max_retries,
        "total_duration_ms": round(sum(a["duration_ms"] for a in attempts), 2),
    }


def extract_json(text: str) -> tuple[Optional[dict], Optional[str]]:
    """
    Extracts JSON from a model's response.

    Models often wrap JSON in markdown code blocks or add extra text.
    This function handles those cases:
    - Pure JSON: {"key": "value"}
    - Markdown wrapped: ```json\n{"key": "value"}\n```
    - Text before/after: "Here is the result: {"key": "value"} Hope this helps!"

    Returns (parsed_dict, error_message)
    """
    text = text.strip()

    # Try 1: Direct parse (best case — model returned pure JSON)
    try:
        return json.loads(text), None
    except json.JSONDecodeError:
        pass

    # Try 2: Extract from markdown code block
    if "```" in text:
        # Find content between ``` markers
        parts = text.split("```")
        for part in parts:
            clean = part.strip()
            # Remove "json" language tag if present
            if clean.startswith("json"):
                clean = clean[4:].strip()
            try:
                return json.loads(clean), None
            except json.JSONDecodeError:
                continue

    # Try 3: Find JSON object in the text (between first { and last })
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end + 1]), None
        except json.JSONDecodeError:
            pass

    return None, f"Could not extract valid JSON from response: {text[:200]}"


async def call_ollama(
    model: str,
    prompt: str,
    ollama_url: str,
    temperature: float,
) -> str:
    """
    Sends a prompt to Ollama and returns the full response text.
    Non-streaming version — we need the complete response for JSON parsing.
    """
    async with httpx.AsyncClient(timeout=300.0) as client:
        response = await client.post(
            f"{ollama_url}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,        # No streaming — we need complete JSON
                "options": {
                    "temperature": temperature,
                },
            },
        )
        data = response.json()
        return data.get("response", "")


# ──────────────────────────────────────────────
# TEMPERATURE EXPERIMENT
# ──────────────────────────────────────────────

async def run_temperature_experiment(
    model: str,
    task: str,
    user_input: str,
    ollama_url: str,
    temperatures: list[float] = [0.0, 0.3, 0.7, 1.0],
    runs_per_temp: int = 3,
) -> dict:
    """
    Runs the SAME prompt at DIFFERENT temperatures, multiple times each.

    This demonstrates STOCHASTICITY (randomness):
    - At temp=0.0, you should get nearly identical results every run
    - At temp=0.7, results should vary
    - At temp=1.0, results should vary a lot (and may even fail validation)

    This is powerful portfolio material because it shows you understand
    how to CONTROL AI output for production use cases.
    """
    experiment_results = {}

    for temp in temperatures:
        runs = []
        for run_num in range(runs_per_temp):
            try:
                result = await generate_structured(
                    model=model,
                    task=task,
                    user_input=user_input,
                    ollama_url=ollama_url,
                    temperature=temp,
                )
            except Exception as e:
                result = {
                    "status": "failed",
                    "error": f"Request error: {str(e)}",
                    "total_duration_ms": 0,
                    "total_attempts": 1,
                    "result": None,
                }
            runs.append(result)

        # ── Analyze variance at this temperature ──
        successes = [r for r in runs if r["status"] == "success"]
        success_rate = len(successes) / len(runs) * 100

        # Check if results are consistent (for sentiment task, compare sentiment values)
        unique_results = set()
        for r in successes:
            if r["result"]:
                # Convert result to a comparable string
                unique_results.add(json.dumps(r["result"], sort_keys=True))

        experiment_results[str(temp)] = {
            "temperature": temp,
            "runs": runs,
            "success_rate": round(success_rate, 1),
            "total_runs": len(runs),
            "successful_runs": len(successes),
            "unique_outputs": len(unique_results),
            "is_deterministic": len(unique_results) <= 1,
            "avg_duration_ms": round(
                sum(r["total_duration_ms"] for r in runs) / len(runs), 2
            ) if runs else 0,
        }

    return {
        "model": model,
        "task": task,
        "input": user_input,
        "temperatures_tested": temperatures,
        "results": experiment_results,
    }
