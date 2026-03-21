/*
  Frontend JavaScript
  ====================
  This file handles ALL user interaction:
  1. Loading available models from the backend
  2. Sending chat messages and displaying responses
  3. Running benchmarks and displaying results
  4. Tab switching between Chat and Benchmark views

  KEY CONCEPT: This frontend talks to our FastAPI backend (port 8001),
  which then talks to Ollama (port 11434). The frontend NEVER talks
  to Ollama directly — the backend is the middleman.

  Why? Separation of concerns:
  - Frontend = presentation (how things look)
  - Backend = logic (benchmarking, data processing)
  - Ollama = AI inference (running the models)
*/

// ──────────────────────────────────────────────
// CONFIGURATION
// ──────────────────────────────────────────────
// Use relative URL when served from FastAPI, fallback to localhost for dev
const API_URL = window.location.port === "8001" ? "" : "http://localhost:8001";

// ──────────────────────────────────────────────
// DOM ELEMENTS
// ──────────────────────────────────────────────
// document.getElementById grabs HTML elements so we can modify them.
// We store them in variables so we don't have to look them up every time.
const modelSelect = document.getElementById("model-select");
const modelInfo = document.getElementById("model-info");
const systemInfoDiv = document.getElementById("system-info");
const chatMessages = document.getElementById("chat-messages");
const chatInput = document.getElementById("chat-input");
const btnSend = document.getElementById("btn-send");
const btnBenchmark = document.getElementById("btn-benchmark");
const btnCompare = document.getElementById("btn-compare");
const benchmarkResults = document.getElementById("benchmark-results");

// ──────────────────────────────────────────────
// TAB SWITCHING
// ──────────────────────────────────────────────
// When you click "Chat" or "Benchmark Results" tab,
// this shows/hides the correct content.
document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
        // Remove 'active' from all tabs and content
        document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
        document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));

        // Add 'active' to clicked tab and matching content
        tab.classList.add("active");
        document.getElementById(`tab-${tab.dataset.tab}`).classList.add("active");
    });
});

// ──────────────────────────────────────────────
// LOAD MODELS
// ──────────────────────────────────────────────
// Called when the page loads. Fetches available models from our backend.
async function loadModels() {
    try {
        const response = await fetch(`${API_URL}/models`);
        const data = await response.json();

        // Clear the dropdown and populate with models
        modelSelect.innerHTML = "";

        if (data.models.length === 0) {
            modelSelect.innerHTML = '<option value="">No models found</option>';
            return;
        }

        // Add each model as an option in the dropdown
        data.models.forEach((model) => {
            const option = document.createElement("option");
            option.value = model;
            option.textContent = model;
            modelSelect.appendChild(option);
        });

        // Enable chat input once models are loaded
        chatInput.disabled = false;
        btnSend.disabled = false;
        btnBenchmark.disabled = false;

        // Show info about the selected model
        updateModelInfo(data.models[0]);
    } catch (error) {
        modelSelect.innerHTML = '<option value="">Backend not connected</option>';
        console.error("Failed to load models:", error);
    }
}

// ──────────────────────────────────────────────
// MODEL INFO
// ──────────────────────────────────────────────
// Shows which model is selected and its key details.
const MODEL_DETAILS = {
    "phi3:mini": { params: "3.8B", maker: "Microsoft", size: "~2.3 GB" },
    "llama3.2:3b": { params: "3B", maker: "Meta", size: "~2 GB" },
    "gemma2:2b": { params: "2B", maker: "Google", size: "~1.6 GB" },
};

function updateModelInfo(model) {
    const details = MODEL_DETAILS[model];
    if (details) {
        modelInfo.innerHTML = `
            <div class="info-row"><span class="info-label">Maker</span><span class="info-value">${details.maker}</span></div>
            <div class="info-row"><span class="info-label">Parameters</span><span class="info-value">${details.params}</span></div>
            <div class="info-row"><span class="info-label">Size</span><span class="info-value">${details.size}</span></div>
        `;
    } else {
        modelInfo.innerHTML = `<div class="info-row"><span class="info-label">Model</span><span class="info-value">${model}</span></div>`;
    }
}

modelSelect.addEventListener("change", () => {
    updateModelInfo(modelSelect.value);
});

// ──────────────────────────────────────────────
// SYSTEM INFO
// ──────────────────────────────────────────────
// Loads hardware info from the backend.
async function loadSystemInfo() {
    try {
        const response = await fetch(`${API_URL}/system`);
        const data = await response.json();
        systemInfoDiv.innerHTML = `
            <div class="info-row"><span class="info-label">CPU Cores</span><span class="info-value">${data.cpu_count}</span></div>
            <div class="info-row"><span class="info-label">CPU Usage</span><span class="info-value">${data.cpu_percent}%</span></div>
            <div class="info-row"><span class="info-label">RAM Total</span><span class="info-value">${data.ram_total_gb} GB</span></div>
            <div class="info-row"><span class="info-label">RAM Free</span><span class="info-value">${data.ram_available_gb} GB</span></div>
            <div class="info-row"><span class="info-label">RAM Used</span><span class="info-value">${data.ram_used_percent}%</span></div>
        `;
    } catch {
        systemInfoDiv.innerHTML = "<p>Could not load system info</p>";
    }
}

// ──────────────────────────────────────────────
// CHAT FUNCTIONALITY
// ──────────────────────────────────────────────
// This is the core feature: send a message, get a response.

function addMessage(role, content, metrics = null) {
    /*
      Adds a message bubble to the chat.
      role: "user", "assistant", or "system"
      content: the text
      metrics: optional performance data to show below the response
    */
    const div = document.createElement("div");
    div.className = `message ${role}`;

    let html = `<p>${content}</p>`;

    // If this is an AI response, show performance metrics
    if (metrics) {
        html += `
            <div class="metrics">
                <div class="metric">Speed: <span>${metrics.tokens_per_second} tok/s</span></div>
                <div class="metric">Tokens: <span>${metrics.token_count}</span></div>
                <div class="metric">Total: <span>${metrics.total_duration_ms}ms</span></div>
                <div class="metric">First token: <span>${metrics.time_to_first_token_ms}ms</span></div>
            </div>
        `;
    }

    div.innerHTML = html;
    chatMessages.appendChild(div);

    // Auto-scroll to the newest message
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

async function sendMessage() {
    const prompt = chatInput.value.trim();
    if (!prompt) return;

    const model = modelSelect.value;
    if (!model) return;

    // Show user message
    addMessage("user", prompt);
    chatInput.value = "";

    // Show loading indicator
    const loadingDiv = document.createElement("div");
    loadingDiv.className = "message system";
    loadingDiv.innerHTML = '<span class="loading"></span> Thinking...';
    chatMessages.appendChild(loadingDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;

    // Disable input while waiting
    chatInput.disabled = true;
    btnSend.disabled = true;

    try {
        // Send the prompt to our backend
        const response = await fetch(`${API_URL}/chat`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model, prompt }),
        });

        const data = await response.json();

        // Remove loading indicator
        loadingDiv.remove();

        // Show the AI's response with metrics
        addMessage("assistant", data.response, {
            tokens_per_second: data.tokens_per_second,
            token_count: data.token_count,
            total_duration_ms: data.total_duration_ms,
            time_to_first_token_ms: data.time_to_first_token_ms,
        });
    } catch (error) {
        loadingDiv.remove();
        addMessage("system", `Error: ${error.message}. Is the backend running?`);
    }

    // Re-enable input
    chatInput.disabled = false;
    btnSend.disabled = false;
    chatInput.focus();
}

// Send on Enter key or button click
chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") sendMessage();
});
btnSend.addEventListener("click", sendMessage);

// ──────────────────────────────────────────────
// BENCHMARK: SINGLE MODEL
// ──────────────────────────────────────────────
btnBenchmark.addEventListener("click", async () => {
    const model = modelSelect.value;
    if (!model) return;

    // Switch to benchmark tab
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
    document.querySelector('[data-tab="benchmark"]').classList.add("active");
    document.getElementById("tab-benchmark").classList.add("active");

    benchmarkResults.innerHTML = `<p><span class="loading"></span> Running benchmark on ${model}... This takes about a minute.</p>`;

    btnBenchmark.disabled = true;
    btnCompare.disabled = true;

    try {
        const response = await fetch(`${API_URL}/benchmark`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model, prompt: "" }),
        });
        const data = await response.json();
        displaySingleBenchmark(data);
    } catch (error) {
        benchmarkResults.innerHTML = `<p>Benchmark failed: ${error.message}</p>`;
    }

    btnBenchmark.disabled = false;
    btnCompare.disabled = false;
});

function displaySingleBenchmark(data) {
    let html = `
        <div class="benchmark-section">
            <h3>Benchmark: ${data.model}</h3>
            <table class="comparison-table">
                <thead>
                    <tr>
                        <th>Category</th>
                        <th>Tokens/sec</th>
                        <th>First Token</th>
                        <th>Duration</th>
                        <th>Tokens</th>
                    </tr>
                </thead>
                <tbody>
    `;

    data.individual_results.forEach((r) => {
        html += `
            <tr>
                <td>${r.category}</td>
                <td>${r.tokens_per_second}</td>
                <td>${r.time_to_first_token_ms}ms</td>
                <td>${r.total_duration_ms}ms</td>
                <td>${r.token_count}</td>
            </tr>
        `;
    });

    html += `
                </tbody>
            </table>
            <div style="margin-top: 16px; padding: 12px; background: var(--bg-panel); border-radius: var(--radius);">
                <strong>Averages:</strong>
                ${data.averages.tokens_per_second} tok/s |
                First token: ${data.averages.time_to_first_token_ms}ms |
                Duration: ${data.averages.total_duration_ms}ms
            </div>
        </div>
    `;

    benchmarkResults.innerHTML = html;
}

// ──────────────────────────────────────────────
// BENCHMARK: COMPARE ALL MODELS
// ──────────────────────────────────────────────
btnCompare.addEventListener("click", async () => {
    // Switch to benchmark tab
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
    document.querySelector('[data-tab="benchmark"]').classList.add("active");
    document.getElementById("tab-benchmark").classList.add("active");

    benchmarkResults.innerHTML = `<p><span class="loading"></span> Comparing all models... This may take a few minutes.</p>`;

    btnBenchmark.disabled = true;
    btnCompare.disabled = true;

    try {
        const response = await fetch(`${API_URL}/benchmark/compare`);
        const data = await response.json();
        displayComparison(data);
    } catch (error) {
        benchmarkResults.innerHTML = `<p>Comparison failed: ${error.message}</p>`;
    }

    btnBenchmark.disabled = false;
    btnCompare.disabled = false;
});

function displayComparison(data) {
    const models = Object.keys(data.comparisons);

    if (models.length === 0) {
        benchmarkResults.innerHTML = "<p>No models available for comparison.</p>";
        return;
    }

    let html = `
        <div class="benchmark-section">
            <h3>Model Comparison</h3>
    `;

    // ── System Info ──
    if (data.system_info) {
        html += `
            <p style="color: var(--text-secondary); margin-bottom: 16px; font-size: 0.85rem;">
                Hardware: ${data.system_info.cpu_count} cores |
                RAM: ${data.system_info.ram_total_gb} GB total,
                ${data.system_info.ram_available_gb} GB free
            </p>
        `;
    }

    // ── Comparison Table ──
    html += `
        <table class="comparison-table">
            <thead>
                <tr>
                    <th>Metric</th>
                    ${models.map((m) => `<th>${m}</th>`).join("")}
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td>Avg Tokens/sec</td>
                    ${models.map((m) => `<td>${data.comparisons[m].averages.tokens_per_second}</td>`).join("")}
                </tr>
                <tr>
                    <td>Avg First Token</td>
                    ${models.map((m) => `<td>${data.comparisons[m].averages.time_to_first_token_ms}ms</td>`).join("")}
                </tr>
                <tr>
                    <td>Avg Duration</td>
                    ${models.map((m) => `<td>${data.comparisons[m].averages.total_duration_ms}ms</td>`).join("")}
                </tr>
                <tr>
                    <td>Total Tokens</td>
                    ${models.map((m) => `<td>${data.comparisons[m].averages.total_tokens}</td>`).join("")}
                </tr>
            </tbody>
        </table>
    `;

    // ── Bar Chart: Tokens per Second ──
    const maxTps = Math.max(...models.map((m) => data.comparisons[m].averages.tokens_per_second));

    html += `
        <div class="benchmark-section" style="margin-top: 24px;">
            <h3>Speed Comparison (Tokens/sec)</h3>
            <div class="bar-chart">
    `;

    models.forEach((model, i) => {
        const tps = data.comparisons[model].averages.tokens_per_second;
        const width = (tps / maxTps) * 100;
        html += `
            <div class="bar-row">
                <div class="bar-label">${model}</div>
                <div class="bar-track">
                    <div class="bar-fill model-${i}" style="width: ${width}%">${tps} tok/s</div>
                </div>
            </div>
        `;
    });

    html += `</div></div>`;

    // ── Bar Chart: Time to First Token ──
    const maxTtft = Math.max(...models.map((m) => data.comparisons[m].averages.time_to_first_token_ms));

    html += `
        <div class="benchmark-section" style="margin-top: 24px;">
            <h3>Latency Comparison (Time to First Token)</h3>
            <div class="bar-chart">
    `;

    models.forEach((model, i) => {
        const ttft = data.comparisons[model].averages.time_to_first_token_ms;
        const width = (ttft / maxTtft) * 100;
        html += `
            <div class="bar-row">
                <div class="bar-label">${model}</div>
                <div class="bar-track">
                    <div class="bar-fill model-${i}" style="width: ${width}%">${ttft}ms</div>
                </div>
            </div>
        `;
    });

    html += `</div></div></div>`;

    benchmarkResults.innerHTML = html;
}

// ──────────────────────────────────────────────
// PHASE 2: STRUCTURED OUTPUT
// ──────────────────────────────────────────────
// This section handles JSON-validated AI output.
// Instead of free text, the model MUST return valid JSON
// matching a predefined schema. If it fails, we retry.

const taskSelect = document.getElementById("task-select");
const tempSlider = document.getElementById("temp-slider");
const tempValue = document.getElementById("temp-value");
const structuredInput = document.getElementById("structured-input");
const btnStructured = document.getElementById("btn-structured");
const structuredResults = document.getElementById("structured-results");

// Update temperature display when slider moves
// Slider goes 0-10, we divide by 10 to get 0.0-1.0
tempSlider.addEventListener("input", () => {
    tempValue.textContent = (tempSlider.value / 10).toFixed(1);
});

btnStructured.addEventListener("click", async () => {
    const model = modelSelect.value;
    const task = taskSelect.value;
    const input = structuredInput.value.trim();
    const temperature = tempSlider.value / 10;

    if (!model || !input) return;

    structuredResults.innerHTML = `<p><span class="loading"></span> Generating structured output (temp=${temperature})... Retrying if needed.</p>`;
    btnStructured.disabled = true;

    try {
        const response = await fetch(`${API_URL}/structured/generate`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model, task, input, temperature }),
        });
        const data = await response.json();
        displayStructuredResult(data);
    } catch (error) {
        structuredResults.innerHTML = `<p>Error: ${error.message}</p>`;
    }

    btnStructured.disabled = false;
});

function displayStructuredResult(data) {
    const isSuccess = data.status === "success";
    const statusClass = isSuccess ? "success" : "failed";
    const statusText = isSuccess ? "Validated" : "Failed";

    let html = `
        <div class="benchmark-section">
            <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 16px;">
                <h3 style="margin: 0;">Result</h3>
                <span class="status-badge ${statusClass}">${statusText}</span>
                ${data.total_attempts > 1 ? `<span class="status-badge retry">${data.total_attempts} attempts</span>` : ""}
            </div>

            <div style="display: flex; gap: 12px; margin-bottom: 12px; flex-wrap: wrap;">
                <div class="metric">Model: <span>${data.model}</span></div>
                <div class="metric">Task: <span>${data.task}</span></div>
                <div class="metric">Temperature: <span>${data.temperature}</span></div>
                <div class="metric">Duration: <span>${data.total_duration_ms}ms</span></div>
            </div>
    `;

    if (isSuccess && data.result) {
        html += `
            <h4 style="font-size: 0.85rem; color: var(--text-secondary); margin-bottom: 6px;">VALIDATED JSON OUTPUT</h4>
            <div class="json-output">${JSON.stringify(data.result, null, 2)}</div>
        `;
    } else if (data.error) {
        html += `<p style="color: var(--danger);">${data.error}</p>`;
    }

    // Show attempt log
    if (data.attempts && data.attempts.length > 0) {
        html += `
            <h4 style="font-size: 0.85rem; color: var(--text-secondary); margin-top: 16px; margin-bottom: 6px;">ATTEMPT LOG</h4>
            <div class="attempt-log">
        `;
        data.attempts.forEach((a) => {
            const icon = a.success ? "&#10003;" : "&#10007;";
            const color = a.success ? "var(--success)" : "var(--danger)";
            html += `
                <div class="attempt-item">
                    <span class="attempt-num">#${a.attempt}</span>
                    <span style="color: ${color}; font-weight: 600;">${icon}</span>
                    <span>${a.success ? "Valid JSON" : a.error.substring(0, 100)}</span>
                    <span style="margin-left: auto; color: var(--text-secondary);">${a.duration_ms}ms</span>
                </div>
            `;
        });
        html += `</div>`;
    }

    // Show raw response if available
    if (data.raw_response) {
        html += `
            <h4 style="font-size: 0.85rem; color: var(--text-secondary); margin-top: 16px; margin-bottom: 6px;">RAW MODEL RESPONSE</h4>
            <div class="json-output" style="color: var(--text-secondary);">${escapeHtml(data.raw_response)}</div>
        `;
    }

    html += `</div>`;
    structuredResults.innerHTML = html;
}

// ──────────────────────────────────────────────
// PHASE 2: TEMPERATURE EXPERIMENT
// ──────────────────────────────────────────────
// Runs the same prompt at 4 different temperatures (3x each)
// to demonstrate how temperature affects determinism.

const tempExpTask = document.getElementById("temp-exp-task");
const tempExpInput = document.getElementById("temp-exp-input");
const btnTempExperiment = document.getElementById("btn-temp-experiment");
const temperatureResults = document.getElementById("temperature-results");

btnTempExperiment.addEventListener("click", async () => {
    const model = modelSelect.value;
    const task = tempExpTask.value;
    const input = tempExpInput.value.trim();

    if (!model || !input) return;

    temperatureResults.innerHTML = `<p><span class="loading"></span> Running temperature experiment (12 total runs across 4 temperatures)... This takes a few minutes.</p>`;
    btnTempExperiment.disabled = true;

    try {
        const response = await fetch(`${API_URL}/structured/temperature-experiment`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model, task, input }),
        });
        const data = await response.json();
        displayTemperatureExperiment(data);
    } catch (error) {
        temperatureResults.innerHTML = `<p>Experiment failed: ${error.message}</p>`;
    }

    btnTempExperiment.disabled = false;
});

function displayTemperatureExperiment(data) {
    let html = `
        <div class="benchmark-section">
            <h3>Temperature Experiment: ${data.model}</h3>
            <p class="helper-text">Same prompt run 3 times at each temperature. Lower temperature = more consistent output.</p>
    `;

    // Summary table
    const temps = Object.keys(data.results);
    html += `
        <table class="comparison-table">
            <thead>
                <tr>
                    <th>Temperature</th>
                    <th>Success Rate</th>
                    <th>Unique Outputs</th>
                    <th>Deterministic?</th>
                    <th>Avg Duration</th>
                </tr>
            </thead>
            <tbody>
    `;

    temps.forEach((t) => {
        const r = data.results[t];
        const detClass = r.is_deterministic ? "yes" : "no";
        const detText = r.is_deterministic ? "Yes" : "No";
        html += `
            <tr>
                <td>${r.temperature}</td>
                <td>${r.success_rate}%</td>
                <td>${r.unique_outputs} / ${r.successful_runs}</td>
                <td><span class="determinism-badge ${detClass}">${detText}</span></td>
                <td>${r.avg_duration_ms}ms</td>
            </tr>
        `;
    });

    html += `</tbody></table>`;

    // Detail cards for each temperature
    temps.forEach((t) => {
        const r = data.results[t];
        html += `
            <div class="temp-card">
                <h4>Temperature: ${r.temperature}</h4>
                <div class="temp-stats">
                    <div class="temp-stat">Success: <span>${r.successful_runs}/${r.total_runs}</span></div>
                    <div class="temp-stat">Unique: <span>${r.unique_outputs}</span></div>
                    <div class="temp-stat">Avg Time: <span>${r.avg_duration_ms}ms</span></div>
                </div>
        `;

        // Show each run's result
        r.runs.forEach((run, i) => {
            if (run.status === "success" && run.result) {
                html += `
                    <div style="margin-top: 8px;">
                        <span class="attempt-num">Run ${i + 1}</span>
                        <span class="status-badge success" style="margin-left: 8px;">Valid</span>
                        <div class="json-output" style="margin-top: 6px; font-size: 0.75rem;">${JSON.stringify(run.result, null, 2)}</div>
                    </div>
                `;
            } else {
                html += `
                    <div style="margin-top: 8px;">
                        <span class="attempt-num">Run ${i + 1}</span>
                        <span class="status-badge failed" style="margin-left: 8px;">Failed</span>
                    </div>
                `;
            }
        });

        html += `</div>`;
    });

    html += `</div>`;
    temperatureResults.innerHTML = html;
}

// Helper to escape HTML in raw model output
function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
}

// ──────────────────────────────────────────────
// PHASE 3: FULL STUDY / TECHNICAL REPORT
// ──────────────────────────────────────────────
// Runs 30 prompts x 3 models = 90 total inferences.
// Produces a comprehensive report with rankings and analysis.

const btnFullStudy = document.getElementById("btn-full-study");
const studyProgress = document.getElementById("study-progress");
const studyStatus = document.getElementById("study-status");
const reportResults = document.getElementById("report-results");

btnFullStudy.addEventListener("click", async () => {
    studyProgress.style.display = "block";
    studyStatus.textContent = "Fetching study info...";
    btnFullStudy.disabled = true;
    reportResults.innerHTML = "";

    try {
        // Step 1: Get study info (models, system info)
        const infoRes = await fetch(`${API_URL}/benchmark/full-study-info`);
        const info = await infoRes.json();

        const allResults = {};
        const models = info.models;

        // Step 2: Benchmark each model ONE AT A TIME (avoids timeout)
        const skippedModels = [];
        for (let i = 0; i < models.length; i++) {
            const model = models[i];
            studyStatus.textContent = `Benchmarking ${model}... (${i + 1}/${models.length}) — 30 prompts, this may take 15-30 min per model`;

            try {
                const res = await new Promise((resolve, reject) => {
                    const xhr = new XMLHttpRequest();
                    xhr.open("POST", `${API_URL}/benchmark/full-single`);
                    xhr.setRequestHeader("Content-Type", "application/json");
                    xhr.timeout = 1800000; // 30 min per model
                    xhr.onload = () => {
                        if (xhr.status === 200) resolve(JSON.parse(xhr.responseText));
                        else reject(new Error(`Error benchmarking ${model}: ${xhr.status}`));
                    };
                    xhr.onerror = () => reject(new Error(`Network error for ${model}`));
                    xhr.ontimeout = () => reject(new Error(`Timeout benchmarking ${model}`));
                    xhr.send(JSON.stringify({ model, prompt: "" }));
                });

                allResults[model] = res;
            } catch (modelError) {
                console.error(`Skipping ${model}:`, modelError.message);
                skippedModels.push({ model, reason: modelError.message });
            }
        }

        if (Object.keys(allResults).length === 0) {
            throw new Error("All models failed. Check that Ollama is running and models are available.");
        }

        // Step 3: Build the report data structure
        studyStatus.textContent = "Building report...";
        const reportData = buildReportFromResults(info, allResults);

        studyProgress.style.display = "none";
        if (skippedModels.length > 0) {
            const skippedMsg = skippedModels.map(s => `${s.model}: ${s.reason}`).join(", ");
            reportResults.innerHTML = `<p style="color: var(--warning);">Warning: Skipped ${skippedModels.length} model(s): ${skippedMsg}</p>`;
        }
        displayFullReport(reportData);
    } catch (error) {
        studyProgress.style.display = "none";
        reportResults.innerHTML = `<p style="color: var(--danger);">Study failed: ${error.message}</p>`;
    }

    btnFullStudy.disabled = false;
});

function buildReportFromResults(info, results) {
    // Build rankings
    const models = Object.keys(results);
    const speedRank = [...models].sort((a, b) => results[b].averages.tokens_per_second - results[a].averages.tokens_per_second);
    const latencyRank = [...models].sort((a, b) => results[a].averages.time_to_first_token_ms - results[b].averages.time_to_first_token_ms);
    const durationRank = [...models].sort((a, b) => results[a].averages.total_duration_ms - results[b].averages.total_duration_ms);
    const verboseRank = [...models].sort((a, b) => results[b].averages.total_tokens - results[a].averages.total_tokens);
    const memoryRank = [...models].sort((a, b) => (results[a].model_memory?.model_ram_mb || 0) - (results[b].model_memory?.model_ram_mb || 0));

    // Category winners
    const allCats = new Set();
    models.forEach(m => Object.keys(results[m].category_averages || {}).forEach(c => allCats.add(c)));
    const categoryWinners = {};
    allCats.forEach(cat => {
        const speeds = {};
        models.forEach(m => {
            const ca = results[m].category_averages?.[cat];
            if (ca) speeds[m] = ca.avg_tokens_per_second;
        });
        const winner = Object.keys(speeds).sort((a, b) => speeds[b] - speeds[a])[0];
        if (winner) categoryWinners[cat] = { fastest_model: winner, speed: speeds[winner], all_speeds: speeds };
    });

    return {
        timestamp: new Date().toISOString(),
        system_info: info.system_info,
        models_tested: info.models_info,
        total_prompts_per_model: info.total_prompts,
        categories_tested: info.categories,
        results,
        rankings: {
            fastest_generation: speedRank,
            lowest_latency: latencyRank,
            shortest_duration: durationRank,
            most_verbose: verboseRank,
            lowest_memory: memoryRank,
            category_winners: categoryWinners,
            summary: {
                best_speed: speedRank[0],
                best_latency: latencyRank[0],
                best_overall_time: durationRank[0],
                most_efficient_memory: memoryRank[0],
            },
        },
    };
}

function displayFullReport(data) {
    const models = Object.keys(data.results);
    const rankings = data.rankings;

    let html = "";

    // ── SECTION 1: Report Header ──
    html += `
        <div class="report-section">
            <h3>Technical Report: Local SLM Benchmark</h3>
            <p style="color: var(--text-secondary); font-size: 0.85rem;">
                Generated: ${new Date(data.timestamp).toLocaleString()} |
                Prompts per model: ${data.total_prompts_per_model} |
                Categories: ${data.categories_tested.length} |
                Models: ${models.length}
            </p>
        </div>
    `;

    // ── SECTION 2: System Hardware ──
    if (data.system_info) {
        html += `
            <div class="report-section">
                <h3>Test Hardware</h3>
                <div class="model-card">
                    <div class="model-meta">
                        <div>CPU Cores: <span>${data.system_info.cpu_count}</span></div>
                        <div>RAM Total: <span>${data.system_info.ram_total_gb} GB</span></div>
                        <div>RAM Free: <span>${data.system_info.ram_available_gb} GB</span></div>
                        <div>RAM Used: <span>${data.system_info.ram_used_percent}%</span></div>
                    </div>
                </div>
            </div>
        `;
    }

    // ── SECTION 3: Models Tested ──
    html += `<div class="report-section"><h3>Models Tested</h3>`;
    for (const [name, info] of Object.entries(data.models_tested)) {
        html += `
            <div class="model-card">
                <h4>${name}</h4>
                <div class="model-meta">
                    <div>Parameters: <span>${info.parameter_size}</span></div>
                    <div>Quantization: <span>${info.quantization}</span></div>
                    <div>Family: <span>${info.family}</span></div>
                    <div>Disk Size: <span>${info.size_gb} GB</span></div>
                </div>
            </div>
        `;
    }
    html += `</div>`;

    // ── SECTION 4: Rankings Summary ──
    if (rankings && rankings.summary) {
        html += `
            <div class="report-section">
                <h3>Rankings Summary</h3>
                <div style="display: flex; flex-wrap: wrap; gap: 8px;">
        `;
        if (rankings.summary.best_speed) {
            html += `<div class="ranking-card"><span class="ranking-medal">1st</span><span>${rankings.summary.best_speed}</span><span class="ranking-label">Fastest Generation</span></div>`;
        }
        if (rankings.summary.best_latency) {
            html += `<div class="ranking-card"><span class="ranking-medal">1st</span><span>${rankings.summary.best_latency}</span><span class="ranking-label">Lowest Latency</span></div>`;
        }
        if (rankings.summary.best_overall_time) {
            html += `<div class="ranking-card"><span class="ranking-medal">1st</span><span>${rankings.summary.best_overall_time}</span><span class="ranking-label">Fastest Overall</span></div>`;
        }
        if (rankings.summary.most_efficient_memory) {
            html += `<div class="ranking-card"><span class="ranking-medal">1st</span><span>${rankings.summary.most_efficient_memory}</span><span class="ranking-label">Lowest Memory</span></div>`;
        }
        html += `</div></div>`;
    }

    // ── SECTION 5: Overall Comparison Table ──
    html += `
        <div class="report-section">
            <h3>Overall Performance (30-Prompt Average)</h3>
            <table class="comparison-table">
                <thead>
                    <tr>
                        <th>Metric</th>
                        ${models.map((m) => `<th>${m}</th>`).join("")}
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td>Avg Tokens/sec</td>
                        ${models.map((m) => `<td>${data.results[m].averages.tokens_per_second}</td>`).join("")}
                    </tr>
                    <tr>
                        <td>Avg Time to First Token</td>
                        ${models.map((m) => `<td>${data.results[m].averages.time_to_first_token_ms}ms</td>`).join("")}
                    </tr>
                    <tr>
                        <td>Avg Duration</td>
                        ${models.map((m) => `<td>${data.results[m].averages.total_duration_ms}ms</td>`).join("")}
                    </tr>
                    <tr>
                        <td>Total Tokens (30 prompts)</td>
                        ${models.map((m) => `<td>${data.results[m].averages.total_tokens}</td>`).join("")}
                    </tr>
                    <tr>
                        <td>Model RAM (MB)</td>
                        ${models.map((m) => `<td>${data.results[m].model_memory?.model_ram_mb || "N/A"}</td>`).join("")}
                    </tr>
                    <tr>
                        <td>Model VRAM (MB)</td>
                        ${models.map((m) => `<td>${data.results[m].model_memory?.model_vram_mb || "N/A"}</td>`).join("")}
                    </tr>
                </tbody>
            </table>
        </div>
    `;

    // ── SECTION 6: Speed Bar Chart ──
    const maxTps = Math.max(...models.map((m) => data.results[m].averages.tokens_per_second));
    html += `
        <div class="report-section">
            <h3>Speed Comparison (Tokens/sec) — Higher is Better</h3>
            <div class="bar-chart">
    `;
    models.forEach((model, i) => {
        const tps = data.results[model].averages.tokens_per_second;
        const width = (tps / maxTps) * 100;
        html += `
            <div class="bar-row">
                <div class="bar-label">${model}</div>
                <div class="bar-track">
                    <div class="bar-fill model-${i}" style="width: ${width}%">${tps} tok/s</div>
                </div>
            </div>
        `;
    });
    html += `</div></div>`;

    // ── SECTION 7: Latency Bar Chart ──
    const maxTtft = Math.max(...models.map((m) => data.results[m].averages.time_to_first_token_ms));
    html += `
        <div class="report-section">
            <h3>Latency Comparison (Time to First Token) — Lower is Better</h3>
            <div class="bar-chart">
    `;
    models.forEach((model, i) => {
        const ttft = data.results[model].averages.time_to_first_token_ms;
        const width = (ttft / maxTtft) * 100;
        html += `
            <div class="bar-row">
                <div class="bar-label">${model}</div>
                <div class="bar-track">
                    <div class="bar-fill model-${i}" style="width: ${width}%">${Math.round(ttft)}ms</div>
                </div>
            </div>
        `;
    });
    html += `</div></div>`;

    // ── SECTION 8: Per-Category Breakdown ──
    html += `<div class="report-section"><h3>Per-Category Performance</h3>`;

    // Get all categories
    const allCategories = new Set();
    models.forEach((m) => {
        Object.keys(data.results[m].category_averages || {}).forEach((c) => allCategories.add(c));
    });

    html += `
        <table class="comparison-table">
            <thead>
                <tr>
                    <th>Category</th>
                    ${models.map((m) => `<th>${m} (tok/s)</th>`).join("")}
                    <th>Winner</th>
                </tr>
            </thead>
            <tbody>
    `;

    allCategories.forEach((cat) => {
        const winner = rankings?.category_winners?.[cat];
        html += `<tr><td style="text-transform: capitalize;">${cat}</td>`;
        models.forEach((m) => {
            const catAvg = data.results[m].category_averages?.[cat];
            const val = catAvg ? catAvg.avg_tokens_per_second : "N/A";
            const isWinner = winner && winner.fastest_model === m;
            html += `<td style="${isWinner ? "color: var(--success); font-weight: 600;" : ""}">${val}</td>`;
        });
        html += `<td style="color: var(--accent);">${winner ? winner.fastest_model : "N/A"}</td></tr>`;
    });

    html += `</tbody></table></div>`;

    // ── SECTION 9: Category Speed Bar Charts ──
    html += `<div class="report-section"><h3>Category-by-Category Speed Breakdown</h3>`;

    allCategories.forEach((cat) => {
        const catSpeeds = models.map((m) => data.results[m].category_averages?.[cat]?.avg_tokens_per_second || 0);
        const catMax = Math.max(...catSpeeds);
        if (catMax === 0) return;

        html += `<h4 style="text-transform: capitalize; margin-top: 16px;">${cat}</h4><div class="bar-chart">`;
        models.forEach((model, i) => {
            const speed = data.results[model].category_averages?.[cat]?.avg_tokens_per_second || 0;
            const width = catMax > 0 ? (speed / catMax) * 100 : 0;
            html += `
                <div class="bar-row">
                    <div class="bar-label">${model}</div>
                    <div class="bar-track">
                        <div class="bar-fill model-${i}" style="width: ${width}%">${speed} tok/s</div>
                    </div>
                </div>
            `;
        });
        html += `</div>`;
    });

    html += `</div>`;

    // ── SECTION 10: Conclusions ──
    if (rankings) {
        html += `
            <div class="report-section">
                <h3>Key Findings</h3>
                <div class="model-card">
                    <p style="line-height: 1.8; font-size: 0.9rem;">
                        <strong>Fastest token generation:</strong> ${rankings.fastest_generation?.[0] || "N/A"}
                        — best for real-time streaming applications.<br>
                        <strong>Lowest latency (first token):</strong> ${rankings.lowest_latency?.[0] || "N/A"}
                        — best for interactive chat where responsiveness matters.<br>
                        <strong>Shortest total duration:</strong> ${rankings.shortest_duration?.[0] || "N/A"}
                        — best for batch processing where total time is the constraint.<br>
                        <strong>Most verbose:</strong> ${rankings.most_verbose?.[0] || "N/A"}
                        — generates the most detailed responses.<br>
                        <strong>Lowest memory:</strong> ${rankings.lowest_memory?.[0] || "N/A"}
                        — best for resource-constrained environments.
                    </p>
                </div>
            </div>
        `;
    }

    reportResults.innerHTML = html;
}

// ──────────────────────────────────────────────
// INITIALIZE
// ──────────────────────────────────────────────
// These run when the page loads.
loadModels();
loadSystemInfo();

// Refresh system info every 10 seconds
setInterval(loadSystemInfo, 10000);
