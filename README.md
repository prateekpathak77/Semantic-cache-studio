# Semantic Cache Studio

An interactive full-stack workbench and standalone Python implementation for a **production-ready semantic cache** powered by the official `google-genai` SDK (`gemini-embedding-2` + Gemini generation fallback).

Reduce LLM latency and token cost by resolving exact repeats in O(1), serving paraphrased queries via 768-dimensional cosine similarity, scoping keys safely across tenants/system prompts/tool state, guarding against negated or entity-flipped contradictions, calibrating thresholds with precision/recall sweeps, and benchmarking hit rate, p50/p95 latency, and token savings.

---

## Features

- **Two-Tier Lookup + Fallback**
  1. **Exact-Match Fast Path:** Normalizes prompts (`trim().toLowerCase()`) and checks a hash map first to skip embedding API calls.
  2. **Semantic Lookup:** Embeds missed prompts with `gemini-embedding-2` (768 dimensions) and computes cosine similarity against non-expired vectors in the same composite scope.
  3. **Generation Fallback:** Calls Gemini only on cache misses (or when `bypassCache` is enabled), records token usage (`api` metadata or `~chars/4` estimate), and stores the entry.
- **Server-Side Key Isolation & Bypass Toggle**
  - All Gemini embedding and generation calls run strictly inside the Express backend (`server.ts`); `GEMINI_API_KEY` is never exposed to client bundles or network headers.
  - Supports `bypassCache` in `POST /api/cache/query`, plus a **Refresh / Bypass Cache** button and **Always bypass cache on send** toggle in the UI.
- **Composite Cache Key Scoping & Per-Entry TTL**
  - Keys are scoped by `tenant_or_user_id`, `model_version`, `system_prompt_hash` (SHA-256), `tool_state_hash` (SHA-256 of canonicalized state), and the normalized query/embedding.
  - Enforces per-entry `ttl_seconds` expiry (`now > created_at + ttl_seconds`) and bounded LRU capacity (`max_entries`).
- **Paraphrase vs. Contradiction Evaluation & Threshold Sweep**
  - Includes `eval_pairs.json` (**32 pairs**: 14 paraphrase `HIT` pairs and 18 negated / entity-flipped `MISS` pairs).
  - Contradiction guard blocks opposite intents and entity flips (for example, `admin` vs. `guest`, `enable` vs. `disable`, `reset password` vs. `reset billing password`).
  - Sweeps thresholds (default `0.82, 0.86, 0.90, 0.94`) to plot precision, recall, and adversarial false-positive rate and saves the calibrated threshold to `cache_config.json`.
- **120-Query Replay Benchmark**
  - Replays `benchmark_workload.json` (**120 queries**: exact repeats, paraphrases, novel misses, and adversarial contradictions) against a cold, isolated cache instance.
  - Streams live NDJSON progress and outputs a summary table with hit rate, `p50`/`p95` latency for hits vs. misses (`hit p95 < miss p95` check), token and estimated cost savings, spot-check answer accuracy samples, and JSON/CSV exports.
- **Standalone Python Reference (`semantic_cache.py`)**
  - SQLite (WAL mode) + NumPy cosine similarity implementation mirroring the web app's scoping, TTL/LRU eviction, bypass flag, config loading (`cache_config.json`), and structured `CacheResult` observability dataclass.

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| Web UI | React 19, TypeScript, Vite 8, Tailwind CSS v4, Lucide icons |
| Backend Proxy | Express 4 (`server.ts`, run via `tsx`) |
| AI SDK & Models | `@google/genai` (Node) / `google-genai` (Python), `gemini-embedding-2` (768d), `gemini-helium` (web default; `gemini-3.5-flash-lite` & `gemini-3.8-flash` selectable), `gemini-3.8-flash` (Python default) |
| Python Storage | SQLite (WAL) + NumPy vector similarity |

---

## Project Structure

```text
.
├── server.ts                  # Express backend proxy, semantic cache engine, eval & benchmark APIs
├── cache_config.json          # Persisted threshold, TTL, LRU cap, model, guard & calibration metadata
├── eval_pairs.json            # 32 paraphrase vs. contradiction test pairs
├── benchmark_workload.json    # 120-query replay benchmark workload
├── semantic_cache.py          # Standalone production Python semantic cache (SQLite + NumPy)
├── run_eval.py                # CLI evaluator & threshold sweep script
├── benchmark_cache.py         # CLI replay benchmark runner
├── requirements.txt           # Python dependencies (google-genai, numpy)
├── .env.example               # Environment variable template
├── index.html
├── package.json
├── vite.config.ts
└── src/
    ├── App.tsx                # Workspace shell, sidebar controls, Playground view
    ├── types.ts               # Shared TypeScript interfaces
    ├── index.css              # Tailwind CSS entry and theme rules
    └── components/
        ├── BenchmarkView.tsx  # Streaming 120-query benchmark, latency chart, spot checks & CSV/JSON export
        ├── EntriesView.tsx    # Live cache entry inspector with TTL countdown, prune & delete
        ├── EvalSuiteView.tsx  # 32-pair paraphrase/contradiction runner & threshold sweep chart
        ├── PythonCodeView.tsx # Syntax-viewable & downloadable semantic_cache.py
        ├── SimilarityMeter.tsx
        ├── Sparkline.tsx
        ├── StatusLabel.tsx
        └── TestSuiteView.tsx  # Sequential 5-case smoke test + embedded EvalSuiteView
```

---

## Getting Started

### Prerequisites

- **Node.js** 18+ (20+ recommended)
- **Python** 3.10+ (for the standalone scripts)
- A **Gemini API key** (`GEMINI_API_KEY`)

### 1. Configure Environment Variables

Copy `.env.example` to `.env` and add your Gemini API key:

```bash
cp .env.example .env
```

```env
GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
APP_URL="http://localhost:3000"
```

> Never commit your `.env` file or hardcode API keys in source code.

### 2. Install & Run the Web App

```bash
npm install
npm run dev
```

The server starts on `http://localhost:3000` (Express mounts Vite middleware in development with HMR/WebSocket disabled to keep proxy preview environments error-free).

#### Available npm scripts

| Command | Description |
| --- | --- |
| `npm run dev` | Start development server (`tsx server.ts`) on port 3000 |
| `npm run build` | Build frontend production bundle into `dist/` |
| `npm run start` | Start server (`tsx server.ts`) |
| `npm run lint` | Run TypeScript type check (`tsc --noEmit`) |
| `npm run clean` | Remove build artifacts |

To serve the built frontend in production mode:

```bash
npm run build
NODE_ENV=production npm start
```

---

## Web App Tabs

1. **Playground** — Send prompts, inspect `EXACT_HIT` / `SEMANTIC_HIT` / `MISS` results, view cosine similarity vs. threshold bars, toggle `bypassCache`, and switch `tenant_or_user_id`, `system_prompt`, or `tool_state` to verify namespace isolation.
2. **Test Suite** — Run the 5-case interactive verification flow and the 32-pair paraphrase vs. contradiction suite, toggle the contradiction guard, sweep thresholds, and save the calibrated value directly to `cache_config.json`.
3. **Benchmark** — Replay all 120 queries from `benchmark_workload.json` with live progress, p50/p95 latency table and bar chart, token/cost savings, spot-check answer accuracy table, and full filterable log with JSON/CSV export.
4. **Entries** — Browse active cached vectors, composite scope keys, hit counts, TTL countdowns, prune expired entries, or delete individual entries.
5. **Python Code** — Inspect and download `semantic_cache.py`.

---

## Standalone Python Usage

Install Python dependencies:

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
```

### Run the Semantic Cache Demo

```bash
python3 semantic_cache.py
```

Key classes/helpers in `semantic_cache.py`:
- `GeminiSemanticCache` — high-level cache orchestrating exact lookup, semantic lookup, generation fallback, composite key scoping, bypass mode, and TTL/LRU eviction.
- `SQLiteVectorStore` — persistent SQLite (WAL) vector store with NumPy cosine similarity.
- `CacheResult` — structured result containing `answer`, `cache_status`, `matched_query`, `similarity_score`, and `latency_ms`.
- `load_cache_config("cache_config.json")` — loads calibrated settings shared with the web app.

### Run the Evaluation Suite & Threshold Sweep

```bash
# Single evaluation run
python3 run_eval.py --dataset eval_pairs.json --threshold 0.90 --guard on --out eval_report.json

# Sweep multiple thresholds and save the best zero-FP threshold to cache_config.json
python3 run_eval.py --sweep 0.82,0.86,0.90,0.94 --guard on --save-config cache_config.json
```

### Run the 120-Query Replay Benchmark (CLI)

With the web server running on `http://localhost:3000`:

```bash
python3 benchmark_cache.py \
  --workload benchmark_workload.json \
  --url http://localhost:3000/api/cache/query \
  --tenant benchmark-runner \
  --out benchmark_report.json
```

Outputs a terminal summary table with hit rate, exact/semantic/miss `p50` and `p95` latencies, `hit p95 < miss p95` verification, token savings, and writes detailed per-query logs to `benchmark_report.json`.

---

## REST API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/cache/state` | Current config, telemetry counters, active entries, and lookup history |
| `PATCH` | `/api/cache/config` | Update threshold, TTL, max entries, generation model, guard, or calibration |
| `POST` | `/api/cache/query` | Execute semantic cache lookup (`prompt`, `bypassCache`, `tenantOrUserId`, `systemPrompt`, `toolState`) |
| `POST` | `/api/cache/prune` | Prune expired entries and enforce LRU cap |
| `DELETE` | `/api/cache/entries/:id` | Delete a single cache entry |
| `POST` | `/api/cache/clear` | Clear all cached entries and history |
| `GET` | `/api/eval/dataset` | Fetch `eval_pairs.json` |
| `GET` | `/api/eval/download` | Download `eval_pairs.json` |
| `POST` | `/api/eval/run` | Evaluate all 32 pairs at a threshold |
| `POST` | `/api/eval/sweep` | Sweep multiple thresholds and recommend the best zero-FP cutoff |
| `GET` | `/api/benchmark/download` | Download `benchmark_workload.json` |
| `POST` | `/api/benchmark/run` | Stream NDJSON progress and summary for the 120-query replay benchmark |
| `GET` | `/api/python/source` | Fetch `semantic_cache.py` and `requirements.txt` |
| `GET` | `/api/python/download` | Download `semantic_cache.py` |

---

## Configuration (`cache_config.json`)

```json
{
  "similarityThreshold": 0.9,
  "ttlSeconds": 3600,
  "maxEntries": 1000,
  "generationModel": "gemini-helium",
  "contradictionGuard": true,
  "calibration": null
}
```

When you save a threshold from the **Test Suite** sweep or run `run_eval.py --save-config cache_config.json`, the `calibration` object is populated with precision, recall, F1, false-positive rate, and timestamp metadata.

---

## License

Apache-2.0
