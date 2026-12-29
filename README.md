# G3_EMBED

`G3_EMBED` is a local FastAPI + React/Vite embedding server extracted from the Genesis3 memory-vector path and shaped like `G3_WHISPER`.

It serves the public embedding API, OpenAPI docs, landing page, and protected admin dashboard from one process on port `8777`.

## Features

- Genesis-compatible `POST /embed`
- OpenAI-compatible `POST /v1/embeddings` and `GET /v1/models`
- `GET /health` with runtime and hardware status
- Admin dashboard at `/admin`, protected by username/password login
- Admin-managed client API keys for public endpoints
- Served models chosen by the admin (`loaded_models`, several at once, each with its own device/precision/...),
  plus a cache manager; requests never load or download a model
- Dynamic batching by `(model_id, backend, target, precision)`
- Hybrid runtime selection:
  - `auto`: PyTorch CUDA -> OpenVINO NPU -> OpenVINO GPU -> PyTorch XPU -> CPU
  - `nvidia`: PyTorch CUDA
  - `intel_npu`: OpenVINO NPU
  - `intel_igpu`: OpenVINO GPU, then PyTorch XPU fallback
  - `cpu`: CPU fallback
  - OpenVINO targets are currently unavailable (see [OpenVINO](#openvino)); they fall back to PyTorch.
- Embedding Lab with two-text vector generation, cosine similarity, dot product, distance, timings, and raw vector copy
- Image, audio and video (frame list) inputs for EmbeddingGemma 2, with configurable limits and a per-pass VRAM budget (see [Image, Audio and Video Inputs](#image-audio-and-video-inputs))

## Models

The v1 model catalog is intentionally curated:

- `google/embeddinggemma-2` default (768 dims, 8k context), multimodal: text, image, audio and video in one vector space
- `intfloat/multilingual-e5-small`
- `intfloat/multilingual-e5-base`
- `intfloat/multilingual-e5-large`
- `BAAI/bge-m3`
- `sentence-transformers/all-MiniLM-L6-v2`
- `BAAI/bge-multilingual-gemma2` experimental XL option for high-VRAM tests
- `Qwen/Qwen3-Embedding-0.6B`, `Qwen/Qwen3-Embedding-4B`, `Qwen/Qwen3-Embedding-8B` long-context (32k) models

Embeddings are normalized. Prompts are only added when a request sets `input_type` (see [Query and Document Prompts](#query-and-document-prompts)).

Switching models changes the vector space (and usually the dimension). Re-embed stored vectors after switching; vectors from different models must not be mixed.

### Served models (`loaded_models`)

Only the server decides which models are loaded. The setting `loaded_models` lists the served models in order, each
`{"id": "<catalog id>", ...overrides}`; `default_model` is one of them (else the first). Set them on the dashboard's
Models tab ("Served models": Served checkbox for downloaded models, one Default, an override editor per model, and
the state resident / loading / failed / not downloaded with device and VRAM) or with `PUT /api/admin/settings`.

- **Requests:** `model` empty or missing = the default model; a served id (case-insensitive) = that model; anything
  else (another catalog model, any Hugging Face id) = HTTP 404 `model_not_loaded` with the served ids. No request
  ever loads an unconfigured model or downloads anything: loads use local files only, and a served model that is not
  downloaded answers HTTP 503 `model_not_ready`. A served model that is not resident (idle, still loading) is
  loaded on demand. After a failed load, requests for it answer 503 `model_not_ready` with the error for 60 s
  (`FAILED_LOAD_RETRY_SECONDS`) instead of each retrying the load; saving the settings retries at once.
- **Listing:** `GET /v1/models` lists exactly the served models, default first, with `default` and `loaded`
  (resident right now). `/health` adds `served_models`; `loaded_models` there stays the resident list.
- **Per-model overrides** (`MODEL_OVERRIDE_KEYS`): `execution_target`, `gpu_device`, `backend_override`,
  `precision`, `quantization`, `compile_mode`, `cuda_graphs`, `warmup_on_load`, `max_seq_length`,
  `encode_batch_size`. A missing key uses the global value from Settings. `bfloat16` (global or per model) on a
  card older than Ampere (compute capability < 8.0, e.g. the RTX 2070 SUPER) loads as `float16` with a log line;
  the Models tab shows it as `bfloat16 → float16`. Example, the old and the new model side by
  side during a migration, the second one on the second card:

  ```json
  "loaded_models": [
    {"id": "google/embeddinggemma-2"},
    {"id": "Qwen/Qwen3-Embedding-0.6B", "gpu_device": "cuda:1", "precision": "float16", "encode_batch_size": 1}
  ]
  ```

  Everything else (batching queue, media limits, idle trim, cache path, token, auth) is service-wide.
- **Applying:** saving starts a background apply: models removed from the list are unloaded (only their memory is
  released), added ones are loaded, and an entry whose effective settings changed (its own overrides or a global
  value it does not override) is reloaded; the other models keep serving. Startup loads every entry, default first,
  one after another; a model that is missing or fails is logged and reported, the others still load.
- **Migration:** a settings file without `loaded_models` serves `[{"id": <its default_model>}]`, i.e. exactly what
  it served before. Presets never set `loaded_models` and, on the dashboard, never change the default model (a
  preset's `default_model` only seeds a first start). A `PUT` whose `default_model` is not served answers 400.

## Quick Start

Windows:

```bat
start.bat
```

Linux/macOS:

```bash
bash ./start.sh
```

The scripts create `venv`, install a suitable PyTorch backend, install Python and frontend dependencies, build the frontend, and start the server.

Default URLs:

- Landing page: `http://127.0.0.1:8777/`
- Admin dashboard: `http://127.0.0.1:8777/admin`
- OpenAPI docs: `http://127.0.0.1:8777/docs`
- Native API: `POST http://127.0.0.1:8777/embed`

## Docker

Linux host with Docker Engine, Compose v2 (>= 2.24.0) and the NVIDIA Container Toolkit:

```bash
echo "HUGGINGFACE_TOKEN=hf_..." > .env   # optional: only for gated models (also settable in the dashboard)
docker compose up -d --build
```

The image uses the same PyTorch build as the native install (torch 2.11.0 + torchvision 0.26.0, CUDA 12.8 wheels; the host driver comes from the NVIDIA Container Toolkit), so the first start applies the `24GB VRAM` preset and runs EmbeddingGemma 2 in bf16 with CUDA graphs on the GPU. OpenVINO stays installed for the CPU/Intel targets. `docker-compose.yml` reserves the NVIDIA GPU like the other G3 services, publishes port `8777`, keeps models in the `embed_models` volume (`/app/models`) and settings, keys and logs in `embed_logs` (`/app/logs`), and checks `/health` (start period 300 s for load, warmup and graph capture). The image ships no models; download them from the dashboard (Models).

HTTPS in Docker: put `G3_TLS_ENABLED=1` and `G3_TLS_NAMES=<IP or name of the Docker host>` into `.env` and publish the port with the commented `18777:18777` line in `docker-compose.yml` (same number inside and outside, `GET /v1/tls` reports the inner one). Before you change the HTTPS port in the dashboard, publish the new one here as well; until then nobody outside the container reaches it (the same goes for a firewall). The certificate lives in the `embed_logs` volume and survives a new container; see [HTTPS Access](#https-access-optional).

CPU-only host: remove the `deploy:` block from `docker-compose.yml` and build with the CPU wheels (much smaller image):

```bash
TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu docker compose up -d --build
```

## HTTPS Access (optional)

Off by default. With `G3_TLS_ENABLED=1` the server also listens on `https://<host>:18777` with the same API, streaming and API keys (TLS 1.2 or newer, HTTP/1.1). The HTTP port `8777` stays as it is.

| Variable | Meaning |
| --- | --- |
| `G3_TLS_ENABLED` | `1` switches the HTTPS port on |
| `G3_TLS_PORT` | HTTPS port (default `18777`, HTTP port + 10000); a port changed in the dashboard goes first |
| `G3_TLS_HOST` | listen address (default as for HTTP, `0.0.0.0`) |
| `G3_TLS_NAMES` | IPs and host names clients use, comma-separated, for a new certificate, e.g. `192.0.2.10,embed.example`. Default: this machine's host name and primary IP. Set it when the machine has several networks and always in Docker. Anything that is neither an IP nor a host name is an error |
| `G3_TLS_DIR` | directory of the generated files (default `logs/tls`), writable for the service; in Docker on a volume, else the log warns |
| `G3_TLS_CERT_FILE`, `G3_TLS_KEY_FILE`, `G3_TLS_CA_FILE` | own certificate (with chain), its unencrypted key, and the CA clients should trust (PEM). Nothing is generated then. The CA file is required and holds exactly one root CA (at most 16 KiB) that issued the certificate, directly or through the chain; otherwise HTTPS does not start |

These are environment variables of the server process: set them in the shell before `start.bat` / `start.sh`, in the systemd unit (`Environment=` or `EnvironmentFile=`) or in Docker's `.env`. The server does not read `.env` itself.

- The first start creates a CA of its own and a server certificate for 5 years (`server.key`, `server.pem`, `ca.pem`). The CA's key is never written, so nobody can issue further certificates with it. Back up `logs/tls` like a password.
- Later starts use the same files. They are never replaced or renewed on their own, also not when a file is missing or damaged (HTTPS stays off then), because clients remember the CA. For a new certificate (other names, new term) stop the server, delete the directory, start again, and make the clients trust the new one.
- The end date is checked at the start and once a day: from 60 days before the end the log warns once a day. After the end `GET /v1/tls` shows `enabled: false` with `certificate_expired`. The port stays open, so clients report the expired certificate themselves, and a wrong clock on this machine cuts nobody off.
- The admin dashboard shows IP, port and URL of both ports and the fingerprint of the CA to copy under **Dashboard**, card **Addresses** (the same place in every G3 service).
- The HTTPS port can be changed under **Settings**, panel **Ports** (`PUT /api/admin/ports`), without a restart and without loading models: the new port opens, the choice is saved in `logs/tls-port.json` (next to `G3_TLS_DIR`, as `<directory>-port.json`), then the old port closes. Requests that are running there, streams too, are completed. If the new port is in use or the file cannot be written, everything stays as it was. The certificate stays the same; programs need the new port, and Genesis3 may ask about the fingerprint again. "Reset to default" deletes the file. A damaged file is reported in the log and ignored. The HTTP port is only shown. Versions before this one ignore the file and use `G3_TLS_PORT` again.
- To renew certificates without asking clients again, use an own certificate and keep its CA key outside the service.
- The admin dashboard shows the state under **Settings**, panel **HTTPS access**, right above **Ports**: port, SHA-256 of the CA (in groups of four; copying gives the plain 64 digits, as Genesis3 expects them), names, creation and end date, and what to do when HTTPS does not run.
- Clients get port, fingerprints and CA from `GET /v1/tls` (see `API_DOCUMENTATION.md`). The log line `[G3_TLS] HTTPS on ...` shows the CA's SHA-256 too: compare it once, the answer over plain HTTP could be forged on the way.
- When HTTPS cannot start (port in use, unreadable certificate, mistyped setting), the HTTP port still runs. The log says `[G3_TLS] ERROR: HTTPS is NOT available`, and `GET /v1/tls` shows `enabled: false` with an `error` code. Clients that have used HTTPS before must report that and not fall back to HTTP on their own.
- After `port_unavailable`, `listener_stopped`, `certificate_error` and `internal_error` the server tries HTTPS again about every 30 s, without a restart and without ever creating a certificate or CA on the way: it uses the certificate it has loaded, or the files once they are restored. The log shows the fault and the recovery, not every attempt. `config_error` and `cryptography_missing` need a restart.
- Monitor `GET /v1/tls` over HTTP and alert when `enabled` is not `true`. `/health` and systemd stay green when only HTTPS is down, and clients without a fallback then lose the service.
- `curl` on Windows (Schannel) refuses the connection in spite of the right `--cacert`, because the CA has no revocation list; add `--ssl-no-revoke`.
- Key file rights: on Linux the generated `server.key` is 0600 and set back to it at every start; an own key that every user can read gets a warning and is not changed. On Windows the generated key is readable by the service account, SYSTEM and Administrators only, but the rights are set once, at its creation, and not checked later; for an own key check them yourself.
- Behind a gateway (G3 Bridge, Caddy, nginx) nothing changes: it keeps using the HTTP port. Do not pass `/v1/tls` on, its port belongs to this machine and not to the gateway.
- Admin dashboard: use one of the two addresses per browser. After a login over HTTPS browsers refuse the session cookie of the HTTP address on the same host until you log out there.

## Admin Login and Client API Keys

Admin users log in at `/admin` with a username and password. The default first-run login is `admin` / `admin`, and the server requires changing that password before protected admin actions are available.

Client API keys are managed from the admin dashboard. Public embedding endpoints remain open until at least one client key exists; once keys exist, callers must send `X-API-Key`.

Optional environment variables:

- `GENESIS_TORCH_VARIANT=auto|cpu|cuda|xpu`
- `HUGGINGFACE_TOKEN` or `HF_TOKEN`
- `OPENBLAS_NUM_THREADS` (start scripts and Docker default to `4`; numpy/scipy's OpenBLAS otherwise starts one thread with a 32 MB buffer per core)

## Privacy and Debug Recording

Without debug (the default) nothing about single requests is written to disk: no request log and no access lines, on neither port. The dashboard's History and the list of recent batches hold metadata only (sender, route, model, sizes, times; never the inputs), stay in memory and go 5 minutes after their end; the sums since the start stay. The service log has starts, loads and errors, without inputs, IP addresses or error texts that could quote an input: errors appear as type and code position (`RuntimeError at modeling.py:123`). Each client API key keeps its sums and the day of its last use, not the time.

To look for a fault, switch on "Debug recording" on the Settings tab (or `PUT /api/admin/debug`) for 1 hour (default), 8 hours, 24 hours or until you switch it off. While it is on, every page of the dashboard says so, both lists keep older entries, and `logs/debug.log` records sender (IP address), time, path, model, sizes, durations and errors of each request. The inputs themselves are not recorded, but the full text of an unexpected error is, and that may quote one. Access lines appear for connections opened after the switch. The file rotates at 20 MB to `debug.log.1`. When debug ends or is switched off, both files and the older entries are deleted. The switch survives a restart (`logs/debug.json`); a missing, damaged or expired file means off.

Before going back to a version without this switch, switch debug off while the service still runs. An older version ignores `logs/debug.json`, `logs/debug.log` and `logs/debug.log.1`: the recordings would stay, and "until I switch it off" would be on again after the next update. If the service no longer starts, delete these three files by hand.

At a start with debug off the service also deletes the request log of older versions (`embedding_log.jsonl`). Settings, accounts, keys, certificates and other files are never touched.

## Public API Example

```json
{
  "model": "google/embeddinggemma-2",
  "inputs": ["hello world", "another text"],
  "input_type": "document"
}
```

Response includes `model_id`, `dimension`, `vectors`, backend/device metadata, batching state, timings, `input_tokens` and (for media requests) `media` counts.

Image, audio and video inputs are objects in the same list (see [Image, Audio and Video Inputs](#image-audio-and-video-inputs) and `API_DOCUMENTATION.md`).

## Architecture

- `backend/genesis_embed_server.py`: FastAPI app, lifespan, frontend serving
- `backend/genesis_embed_server_api.py`: public `/embed`, `/v1/*`, `/health`, media validation pipeline, request body limit
- `backend/genesis_embed_server_admin.py`: protected admin endpoints
- `backend/genesis_embed_server_runtime.py`: SentenceTransformers/OpenVINO/PyTorch loading and encoding, media chunking
- `backend/genesis_embed_server_media.py`: image/audio/frame decoding, media limits, token formula, VRAM cost estimate and chunk planner (no model, no GPU)
- `backend/genesis_embed_server_batching.py`: dynamic batching worker
- `backend/genesis_embed_server_hardware.py`: CUDA, XPU, OpenVINO, NPU/iGPU detection
- `backend/genesis_embed_server_model_manager.py`: Hugging Face cache status/download/delete
- `backend/g3_debug.py`: debug switch, `logs/debug.log` and the 5-minute cleanup (shared, identical in all G3 services)
- `backend/g3_tls.py`: optional HTTPS port, its certificate, `GET /v1/tls` and `GET`/`PUT /api/admin/ports` (shared, identical in all G3 services)
- `frontend/src/App.tsx`: admin dashboard and Embedding Lab
- `frontend/src/DebugPanel.tsx`: panel "Debug recording" and the notice while it is on (same file in G3_RERANK)
- `frontend/src/PortsPanel.tsx`: card "Addresses" and panel "Ports" (shared, identical in all four G3 services)
- `frontend/src/TlsPanel.tsx`: panel "HTTPS access" (shared, identical in all four G3 services)
- `tests/`: pytest suite (CPU only by default; see [Tests](#tests))

## Token Window, GPU Batch Size and Quantization

- `too_long_policy` ("Texts Over Token Limit"): `reject` (default) answers HTTP 400 `input_too_long` when any text, including its prompt and special tokens, exceeds the token limit; `truncate` cuts it silently. Requests can override this with `"truncate": true/false`. Oversized texts are rejected before batching, so they never fail other clients' requests.
- `max_seq_length` ("Max Tokens / Text"): token limit per text. `0` uses the model default (EmbeddingGemma 2 and Qwen3: 4096, others: their native limit). Values above a model's limit are clamped (E5: 512, EmbeddingGemma 2: 8192).
- `encode_batch_size` ("GPU Batch Size"): texts per forward pass at the full token window. `0` uses the model default (EmbeddingGemma 2: 4, Qwen3: 2, others: `batch_max_texts`). `batch_max_texts` / `batch_max_chars` only control how queued requests are merged. Bigger is not faster: on an RTX 5090 EmbeddingGemma 2 is fastest at 4; 8 and 16 were slower for every workload (512-token chunks 305 / 266 vs 327 per second, a mixed document batch 115 / 79 vs 133 texts/s) while the process peak grew from 5.3 to 7.6 / 12.3 GB. 2 keeps ~91 % of the batch-4 ingestion throughput at a 4.1 GB peak.
- `idle_trim_seconds` ("Idle Trim", default 5, 0-3600, `0` = off): this many seconds after the last text or media request finished, cached CUDA memory goes back to the driver (`torch.cuda.empty_cache()` on a background thread that holds every model's encode lock, so it never overlaps a pass). Without it a process keeps the peak of its largest pass reserved for good (EmbeddingGemma 2 at batch 4: 5.3 GB instead of 3.0 GB). The CUDA graph pool stays. `/api/admin/system` shows the state under `runtime.idle_trim`.
- `encode_token_batching` ("Pack texts by tokens", default on): forward passes are packed by padded tokens instead of a fixed text count. The budget is `encode_batch_size` x token window (EmbeddingGemma 2: 4 x 4096 = 16384 tokens), at most 128 texts per pass, longest texts first. Full-window texts still run 4 per pass, so peak VRAM stays at the old worst case, while short texts share one pass. Measured with EmbeddingGemma 2, `full` compile, RTX 4090: 512 texts of ~190 chars 3.0 s -> 0.16 s, 256 x 1k chars 1.5 s -> 0.26 s, 48 mixed 265 -> 106 ms (see the table under [CUDA graphs](#cuda-graphs)). Embeddings differ from fixed batches only by bf16 padding noise (cosine >= 0.9997). Off restores the fixed `encode_batch_size`.
- `quantization`: `none`, `int8` or `nf4` via bitsandbytes. Applied only to Qwen3 models on PyTorch CUDA; ignored for other models.

Measured on an RTX 4090 (peak PyTorch allocation; add ~0.5 GB CUDA context). Retrieval quality is nDCG@10 on GermanQuAD (short Wikipedia passages) and a 1000-document GerDaLIR subset (German court decisions, ~3300 tokens), with query/document prompts:

| Model | VRAM 4096 tok, batch 1 | Tokens/s 4096 tok | GermanQuAD | GerDaLIR |
|---|---|---|---|---|
| E5 Large (512 tok max) | 1.1 GB | 157k (512 tok, batch 48) | 94.6 | 34.1 |
| EmbeddingGemma 2 | 1.9 GB | 60k (batch 4) | 95.6 | 62.2 |
| Qwen3 0.6B | 1.7 GB | 44k | 94.2 | 59.9 |
| Qwen3 4B NF4 | 3.4 GB | 11k | 96.2 | 66.7 |
| Qwen3 4B BF16 | 8.4 GB | 12k | 96.5 | 68.0 |
| Qwen3 8B NF4 | 5.5 GB | 7k | 97.3 | 67.8 |
| Qwen3 8B BF16 | 15.1 GB | 7.7k | 97.4 | 67.9 |

At 4096 tokens Qwen3 is saturated at batch 1-2 and EmbeddingGemma 2 at batch 4; larger GPU batches only add VRAM (and on an RTX 5090 lose throughput). The table shows PyTorch allocations; the whole process (CUDA context, model, graph pool, pass) measured on an RTX 5090 with CUDA graphs: EmbeddingGemma 2 3.0 GB idle, 3.6 GB at 4096 tokens batch 1, 5.3 GB at batch 4. Embedding cosine vs. BF16: INT8 ~0.998, NF4 ~0.97-0.98.

## Settings Presets

The Settings panel has a "Presets" block: choose a preset, "Load into form" fills the settings form (nothing changes until Save Settings), "Save as preset" stores the current form under a name, "Delete preset" removes a saved one. Built-in GPU tiers, named identically in every G3 service and read-only:

| Tier | Machine | GPU | `encode_batch_size` | Process VRAM idle / peak |
|---|---|---|---|---|
| `32GB VRAM` | RTX 5090, all G3 services on one card (whole-card peak <= 30 GB) | unchanged | 4 | about 3.0 / 5.3 GB |
| `24GB VRAM` | RTX 4090, all G3 services on one card (whole-card peak <= 23 GB) | unchanged | 2 | about 3.0 / 4.1 GB |
| `24+8 VRAM` | 3090 (24 GB) + 2070S (8 GB), EMBED on the 3090 next to RERANK | the card with ~24 GB, wherever it sits | 2 | about 3.0 / 4.1 GB |

A fresh install (no `logs/genesis_embed_settings.json` yet) starts with the defaults plus `24GB VRAM` and saves them, so the dashboard shows what runs; the same holds in every G3 service. Existing installs keep their settings. In Docker the entrypoint seeds only `model_cache_path` (`/app/models`) with a `_first_start_seed` marker, so a fresh container gets the tier too and keeps the seeded cache path.

All tiers: EmbeddingGemma 2, `precision` auto (bf16), `quantization` none, `compile_mode` off, `cuda_graphs` on, `encode_token_batching` on, `max_seq_length` 0 (4096), `idle_trim_seconds` 5; the batching and media keys keep their defaults. The VRAM figures were measured on the RTX 5090 (process VRAM from nvidia-smi; the peak is full-window ingestion, which the token budget caps whatever a request holds; media passes stay below it). Batch 2 gives ~91 % of the batch-4 ingestion throughput for 1.2 GB less; CUDA graphs cost ~0.95 GB resident for 5x faster queries (5.5 vs 27.5 ms). `compile_mode` stays off: on the measuring box torch.compile fell back to eager. The idle trim brings the process back to the idle figure 5 s after the last request. On the 3090 the throughput is lower than on the 5090; the VRAM figures should carry over. There is no `8+24 VRAM` tier for EMBED: the 2070S (Turing) has no bf16, and `auto` would run the bf16-trained EmbeddingGemma 2 in fp16. Presets store only runtime, VRAM, batching, precision and device settings (`PRESET_KEYS` in `backend/genesis_embed_server_presets.py`), never the cache path or the Hugging Face token. Saved presets live in `logs/genesis_embed_presets.json`. API: see `API_DOCUMENTATION.md`.

## Query and Document Prompts

`POST /embed` and `POST /v1/embeddings` accept an optional `input_type`:

- `"query"`: search queries
- `"document"`: stored passages/documents

The server then prepends the model's prompt. Aliases `passage`, `search_query` and `search_document` are accepted. Without `input_type` (or with any other value), texts are embedded unchanged (previous behavior).

| Model | `query` | `document` |
|---|---|---|
| EmbeddingGemma 2 | `task: search result \| query: ` | `title: none \| text: ` |
| E5 small/base/large | `query: ` | `passage: ` |
| Qwen3 | `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:` | none |
| BGE, MiniLM | none | none |

Use the same `input_type` convention for indexing and searching, and re-embed stored documents if you start using prompts.

## Image, Audio and Video Inputs

`google/embeddinggemma-2` embeds images, audio and video into the same vector space as text. Media are accepted only for models whose catalog entry declares them (today only EmbeddingGemma 2) and only when the request runs on the PyTorch backend; otherwise the request fails with HTTP 400 `media_unsupported`. All other models stay text-only.

### Input format

`inputs` (`/embed`) and `input` (`/v1/embeddings`) accept strings, objects, or a list mixing both. Each object is one input and produces one embedding:

```json
{
  "model": "google/embeddinggemma-2",
  "input_type": "query",
  "inputs": [
    "plain text, as before",
    {"text": "a red bicycle", "image": "iVBORw0KGgo..."},
    {"image": ["data:image/jpeg;base64,/9j/4AAQ...", "UklGR..."]},
    {"audio": "UklGRiQ..."},
    {"text": "what happens here", "video": ["/9j/4AAQ...", "/9j/4AAQ...", "/9j/4AAQ..."]}
  ]
}
```

- `text`: optional string. `image` and `audio`: one base64 string or a list. `video`: one video per object, given as a list of base64 frames. Unknown keys are rejected (HTTP 422); an object needs at least one field (else HTTP 400 `invalid_input`).
- Base64 is decoded strictly: plain base64 or a data URI `data:<type>;base64,<payload>`. Line-wrapped base64 (newlines in the payload) is rejected, so encode with `base64 -w 0` or equivalent.
- The parts of one object are embedded in the order text, images, audio, video, regardless of the key order in the JSON.
- `input_type` prompts are prepended to the `text` part only. A media-only object gets no prompt.
- An object with only `text` behaves like a plain string (batched, `truncate` policy applies).
- Images: PNG, JPEG, WEBP, GIF (first frame) and BMP. EXIF orientation is applied, then the image is converted to RGB. The processor resizes every image, so resolution changes neither tokens nor VRAM much. Images above about 2.6 megapixels (4x the processor's target size) are downscaled right after decoding, so a request never keeps full-resolution pixels in RAM. Progressive JPEGs with more than 64 scans are rejected (`invalid_media`) before decoding: decode time grows with the scan count.
- Audio: WAV, FLAC, OGG and MP3, recognised by their file signature (other containers such as AIFF or CAF are rejected before the audio library parses them), mono or stereo (stereo is downmixed), sample rates 8000, 11025, 16000, 22050, 24000, 32000, 44100 or 48000 Hz (resampled to 16 kHz), 0.1 s to `max_audio_seconds_per_clip` (at most 30 s). Longer clips are rejected, never cut.
- Video: there is no video file decoding. Clients sample the video themselves (about 1 frame per second works well) and send the frames as PNG, JPEG or WEBP. All frames of one video must have the same size, at least 8 pixels on each side and at most 1920x1080 pixels (2,073,600 pixels, either orientation). Frames above about 1.3 megapixels are downscaled after decoding. Every frame sent is embedded; the server does not re-sample.
- Strings are always embedded as text. A string that looks like a URL, file path or data URI is never fetched or read as media.
- With EmbeddingGemma 2, any text (plain string or `text` field) containing `<|image|>`, `<|audio|>` or `<|video|>` is rejected with HTTP 400 `reserved_token`.

### Token cost

Every input counts 2 special tokens plus its text tokens (prompt included) plus:

| Part | Tokens |
|---|---|
| Image | up to 280 plus 2, depending on aspect ratio, not resolution (1024x1024: 258, 640x480: 268, 1920x1080: 266; fewer for extreme aspect ratios) |
| Video frame | up to 140 plus 2 per frame (640x480: 132, 1280x720: 122) |
| Audio | 25 per second plus 2 per clip (30 s: 752) |

The total per input must fit the token window (`max_seq_length`, default 4096 for EmbeddingGemma 2). Inputs with media are never truncated, even with `"truncate": true` or `too_long_policy: truncate`, because cut media tokens break the model's preprocessing; they are rejected with HTTP 400 `input_too_long` instead. Plain strings in the same request still follow the truncate setting. Responses report the counted tokens in `input_tokens` (and in `usage.prompt_tokens` on `/v1/embeddings`).

### Limits

Admin settings (dashboard block "Media limits (image / audio / video)", or `PUT /api/admin/settings`, where a field left out keeps its current value); out-of-range values are clamped to the range below. `/health` publishes the current values under `media.limits`.

| Setting | Default | Range | Meaning |
|---|---|---|---|
| `image_inputs_enabled` / `audio_inputs_enabled` / `video_inputs_enabled` | `true` | | Allow the modality (else HTTP 400 `media_disabled`) |
| `max_images_per_input` | 4 | 1-8 | Images in one input object |
| `max_images_per_request` | 16 | 1-32 | Images over the whole request |
| `max_audio_clips_per_input` | 2 | 1-4 | Audio clips in one input object |
| `max_audio_seconds_per_clip` | 30 | 1-30 | Seconds per clip (the model cuts at 30 s; the server rejects instead) |
| `max_audio_seconds_per_request` | 120 | 1-300 | Audio seconds over the whole request |
| `max_videos_per_request` | 1 | 1-2 | Videos over the whole request (always at most 1 per input) |
| `max_video_frames` | 8 | 1-16 | Frames per video (16 x 142 + 2 = 2274 tokens fits the 4096 window) |
| `max_media_item_mb` | 8 | 1-25 | Decoded size of one image, audio clip or frame; checked on the base64 length before decoding |
| `max_image_megapixels` | 25 | 1-50 | Image size read from the header before the pixels are loaded (decompression bomb guard) |
| `max_request_mb` | 32 | 1-256 | HTTP body size of `POST /embed` and `POST /v1/embeddings` (HTTP 413) |
| `media_pass_budget_mb` | 1200 | 200-4096 | Estimated extra VRAM per media forward pass |
| `max_concurrent_media_requests` | 2 | 1-8 | Media requests decoding/encoding at once (HTTP 429 when full) |

Counts and base64 sizes are checked before anything is decoded, image pixel counts and audio durations from the file headers before the pixels or samples are read, and token counts after decoding. A numeric limit only fails the request that exceeds it: HTTP 400 `media_limit_exceeded` with the limit name, the value and the maximum (`max_request_mb` answers HTTP 413, `max_concurrent_media_requests` HTTP 429).

Fixed caps: a request holds at most 2048 inputs and a media field at most 64 entries (HTTP 422 above, checked before any per-item validation, so a hostile body cannot fan out into millions of validation errors; a 422 lists at most 50 errors). Every other POST/PUT/PATCH/DELETE route (admin, login) takes a body of at most 4 MB (HTTP 413). An oversized body is read and dropped (up to 4x the limit or 10 s) before the 413 is sent, so clients see the 413 instead of a connection reset.

### VRAM

The RTX 4090 is shared with G3_DIA, G3_WHISPER and G3_OMNIVOICE, and often only 3-5 GB are free. The limits keep a media request inside a fixed per-pass budget instead of letting large requests grab whatever is free.

Extra VRAM per forward pass, measured above the loaded model (bf16, SDPA, eager without `torch.compile`, RTX 4090):

| Pass | Tokens per input | Peak extra VRAM |
|---|---|---|
| 1 image (1024x768 or 4000x3000) | 270 | 82 MB |
| 8 images in one input | 2146 | 599 MB |
| 16 single-image inputs | 270 | 1185 MB |
| 30 s audio | 754 | 105 MB |
| 5 x 30 s audio in one input | 3762 | 481 MB |
| Video, 16 frames 1280x720 | 1954 | 574 MB |
| Text, 3975 tokens, batch 1 | 3975 | 480 MB |
| Text, 3975 tokens, batch 4 | 3975 | 1892 MB |

From these the server estimates each pass as `max(74 MB x images + 36 MB x frames + 3.5 MB x audio clips x longest clip seconds, 0.125 MB x rows x longest input tokens) + 50 MB` (the towers and the language model peak at different times). The audio feature extractor pads every clip of a pass to the longest one, so one 30 s clip next to many 0.1 s clips costs like that many 30 s clips; the planner splits such passes. The constants live in the model's `media_cost_mb` entry in `backend/genesis_embed_server_globals.py`.

How a media request runs:

- Requests with media bypass dynamic batching. Media inputs are split, in input order, into forward passes whose estimate stays within `media_pass_budget_mb`; plain strings in the same request use the normal text path. Vectors come back in input order.
- A single input whose own estimate exceeds the budget is rejected with HTTP 400 `media_limit_exceeded` (`limit: media_pass_budget_mb`). With the defaults the largest possible input is estimated at about 845 MB.
- Before each media pass on CUDA, free memory (plus cached but unused memory) must cover the estimate plus a 256 MB margin; otherwise the pass is not attempted and the request returns HTTP 503 `gpu_memory_unavailable`.
- A CUDA out-of-memory error (media or text; also `CUDA error: out of memory` and cuBLAS/cuDNN allocation failures) releases the CUDA cache and returns HTTP 503 `gpu_out_of_memory`.
- After every request that ran media on CUDA, the CUDA cache is released (`torch.cuda.empty_cache()`) so reserved memory goes back to the other services. A successful pass skips `gc.collect()`: its tensors are already freed, and a full collection in a process holding `torch.compile` state took 0.3-1 s per request (1 image 419 -> 80-113 ms, 30 s audio 448 -> 98-116 ms). When a pass fails, `gc.collect()` runs and the cache is released only after the failed pass's tensors are freed, so its memory is returned too.
- All passes share the per-model encode lock, so only one forward pass runs at a time.

The budget covers media passes only. Text keeps `encode_batch_size` (EmbeddingGemma 2 default 4: about 1.9 GB above the loaded model at 4 x 4096 tokens, see the last row; 5.3 GB for the whole process on an RTX 5090). The idle trim (`idle_trim_seconds`) returns a text pass's working set 5 s after the last request; media requests release it right away.

Decoded images and frames stay in CPU RAM until the request finishes, downscaled to at most about 2.6 (images) or 1.3 (frames) megapixels: under 8 MB of RGB each, per concurrent media request.

## Notes

On CUDA the runtime disables the `enable_gqa` SDPA path in transformers. Otherwise Qwen3 (GQA) falls back to the math kernel and materializes the full attention matrix (~3 GB extra per 4096-token sequence). K/V are expanded instead so the memory-efficient kernel is used; cuDNN attention was avoided because it rebuilds a plan for every new sequence length.

`LostGentoo/Qwen3-Embedding-8B-AWQ` (compressed-tensors) is not included: with transformers 4.x it is decompressed to BF16 at runtime (~18 GB VRAM) and diverged noticeably from the BF16 reference. Use `Qwen/Qwen3-Embedding-8B` with `nf4` or `int8` instead.

## torch.compile

`compile_mode` (PyTorch CUDA/XPU only, default `off`):

- `regional`: compiles each transformer layer once and reuses the graph for all layers. Short warmup, roughly 2.5x faster for EmbeddingGemma 2 on varied-length inputs.
- `full`: compiles the whole model. Highest throughput (roughly 3.5x for EmbeddingGemma 2) but a warmup of about 1-3 minutes on every model load.

For multimodal models (EmbeddingGemma 2), `full` compiles only the language model; the vision and audio towers stay eager, so media requests do not trigger recompiles or compile-time VRAM spikes. `regional` compiles only the language model's layers as well. The media VRAM figures above were measured without compile; media VRAM under `full` has not been measured.

Compilation uses `dynamic=True`, so varying text lengths and batch sizes do not trigger recompiles, and it runs as a warmup while the model loads (covering short/long and padded/unpadded batches), not on the first request. A rare remaining input variant may still compile once on first use. Graphs that fail to compile fall back to eager.

torch itself falls back silently, so the warmup checks dynamo's counters: when frames failed and no graph compiled, the log says `torch.compile NOT effective, the model runs eager` with the first error, and `loaded_models[].compile` in the runtime status (dashboard row "Compile") reports `effective: false` with the reason. Seen on Windows when Triton cannot build its C helper: both modes then run eager, and `full` spends ~2 minutes on a useless warmup.

At server start the default model is preloaded in the background when it is already downloaded, so a long `full` warmup does not land on the first request. `/health` stays responsive meanwhile; embedding requests wait until the model is ready. Compile is skipped for bitsandbytes-quantized models and when Triton is missing.

## CUDA graphs

`cuda_graphs` (default on; EmbeddingGemma 2 on PyTorch CUDA in bf16/fp16 only, other models ignore it): short text passes replay captured CUDA graphs instead of launching each kernel from Python. A short query is launch-bound on Windows: about 1.8 ms of GPU work but 15-30 ms of CPU time launching kernels.

- Buckets: 16 to 4096 tokens (13 lengths) x 1-128 texts, at most 4096 padded tokens per graph, 54 graphs. Inputs are padded to the next bucket with padded keys masked out; only the real rows and tokens are returned. A pass with more rows than one graph holds is replayed in row chunks (texts up to 1024 tokens; 64 rows of 128 tokens = 2 x 32). Passes of several texts above 1024 tokens that do not fit one graph, media and anything else run the normal (compiled) forward.
- Captured once at model load (largest bucket first, one shared memory pool, about 650 MB on an RTX 5090, budget 1 GB; a compile warmup's cache is released first). The reported `memory_mb` is the pool's own reserved size (after a compile warmup it used to read 0 MB). With `compile_mode=full` the capture adds about 1.5-2.5 minutes to the load (the graph input path is compiled once more); without compile it takes about 9 s. A failed capture logs a line and the model runs without graphs.
- Outputs match the normal forward up to bf16 padding noise (cosine >= 0.9999).

Warm `encode_texts` latency, EmbeddingGemma 2, `compile_mode=full`, RTX 4090 (before = fixed batch 4 with `gc.collect()` after media; the middle column is token batching and the `to()`/`eval()` fast path without graphs):

| Workload | before | without graphs | with graphs |
|---|---|---|---|
| 1 query (70 chars) | 32-52 ms | 16 ms | 4.3 ms |
| 3 texts x 300 chars | 32 ms | 19 ms | 4.6 ms |
| 4 texts x 1k chars | 41 ms | 23 ms | 11 ms |
| 8 texts x 2k chars | 65 ms | 29 ms | 23 ms |
| 2 texts x 4096 tokens | 66 ms | 54 ms | 55 ms |
| 48 mixed texts | 265 ms | 106 ms | 115 ms |
| 512 texts x 190 chars | 3025 ms | 159 ms | 178 ms |
| 1 image | 419 ms | | 80 ms |
| 30 s audio | 448 ms | | 116 ms |

- `/health` and `/api/admin/system` list `cuda_graphs` per loaded model (graphs, memory, replays, fallbacks).

sentence-transformers calls `model.to(device)` and `model.eval()` on every `encode()`; each walks all ~1500 modules of EmbeddingGemma 2 (~11 ms on a Ryzen 5900X). Both return early now when nothing would change.

Triton: Linux CUDA builds of PyTorch include it. On Windows, `tools/install_torch_backend.py` installs the `triton-windows` release that matches the installed torch minor version (torch 2.11 -> triton 3.7). Set `GENESIS_SKIP_TRITON_WINDOWS=1` to skip it.

`start.bat` runs `tools/install_torch_backend.py --only-missing` on every start: it asks the venv's Python which of torch, torchvision, torchaudio and (Windows CUDA) triton-windows are installed and importable, and installs only the missing ones, pinned to the installed torch build. EmbeddingGemma 2 needs torchvision (its processor fails with "requires the Torchvision library" otherwise).

## OpenVINO

EmbeddingGemma 2 requires transformers 5.18+. `optimum-intel`, which sentence-transformers needs for `backend="openvino"`, currently supports only transformers < 5.6, so it is not installed. Without it, `backend_override=openvino` and the Intel NPU/iGPU targets fall back to PyTorch (CUDA, XPU or CPU). `/health` reports `openvino_backend_available`. Image, audio and video inputs always need the PyTorch backend.

## Switching Between Versions

Two git tags mark the dependency stacks:

- `openvino-transformers4`: transformers 4.57, OpenVINO backend, E5 and Qwen3 (no EmbeddingGemma 2)
- `gemma2-transformers5`: transformers 5.19, EmbeddingGemma 2 default, no OpenVINO backend

After `git checkout <tag>`, reinstall the matching dependencies (`start.bat` does this automatically when `requirements.txt` changed; otherwise run `install.bat` / `bash ./install.sh`). Saved settings that point to a model the checked-out version does not know fall back to that version's default model.

## Shared Admin UI Files

These files are byte-identical in G3_EMBED, G3_RERANK, G3_WHISPER and G3_OmniVoice (G3 admin UI standard, schema 2).
Never edit them in one repo only: change all four copies identically and check that `sha256sum */frontend/src/<file>`
prints one hash per file.

- `frontend/src/g3-base.css`, `frontend/src/perf.css`: tokens, base look, performance graph styles
- `frontend/src/PerfPanel.tsx`, `frontend/src/ApiKeysPanel.tsx`, `frontend/src/TlsPanel.tsx`, `frontend/src/PortsPanel.tsx`,
  `frontend/src/Toasts.tsx`, `frontend/src/usePolling.ts`
- `frontend/src/ServedModelsPanel.tsx` + `frontend/src/served-models.css`: the Models page core (download, delete,
  Loaded/Default, per-model overrides, apply bar) and the header helpers `servedStateBadge` / `servedModelsChip`;
  each repo maps its API into the component's types with a small adapter in repo code
- backend `g3_debug.py`, `g3_gpu.py`, `g3_load.py`, `g3_tls.py` with `tests/test_g3_debug.py` and `tests/test_g3_tls.py`

## Tests

```bat
venv\Scripts\python.exe -m pip install -r requirements-dev.txt
venv\Scripts\python.exe -m pytest tests -q
```

The suite runs on CPU and never loads a model onto the GPU. API tests use a fake model; they do not write to `logs/`. `tests/test_processor_tokens.py` compares the token formula with the real EmbeddingGemma 2 processor on CPU and is skipped when the model is not in `models/`.

`tests/test_gpu_budget.py` is opt-in. It loads EmbeddingGemma 2 (bf16, eager) on CUDA with the process capped at 4 GiB, sends allowed media requests whose planned passes come close to the budget (at least 85%: 15-image passes, 300 s of audio as 4+4+2 clips, one 30 s clip padding many short ones, 16 frames plus 7 images, two text+image rows near 4096 tokens, all modalities in one input) through the real API and encode path, and asserts that the peak stays within `media_pass_budget_mb` and that reserved memory is released afterwards. On CPU it only checks (with the tokenizer) that each case still plans a near-budget pass. It needs at least 3 GiB of free VRAM and shares the GPU with any running services, so run it only when that is acceptable:

```bat
set "G3_EMBED_GPU_TESTS=1" && venv\Scripts\python.exe -m pytest tests/test_gpu_budget.py -q -s
```

PowerShell: `$env:G3_EMBED_GPU_TESTS = "1"; venv\Scripts\python.exe -m pytest tests/test_gpu_budget.py -q -s`. Linux/macOS: `G3_EMBED_GPU_TESTS=1 venv/bin/python -m pytest tests/test_gpu_budget.py -q -s`.
