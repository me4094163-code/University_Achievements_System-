# University Achievements RAG

RAG API for searching university news from South Valley University (SVU) and
South Valley National University (SVNU). Retrieval uses semantic search and
BM25, combines them with reciprocal rank fusion, reranks candidates with a
multilingual cross-encoder, and sends the selected source passages to an
OpenAI-compatible chat completions API or Gemini.

## Run the API

Install packages from `requirements.txt`, copy `.env.example` to `.env` in the
project root, and put your Gemini API key there. Create the key in
[Google AI Studio](https://aistudio.google.com/app/apikey):

```bash
cp .env.example .env
```

Edit `.env` and replace `your-gemini-api-key-here`. The `.env` file is ignored
by Git. The API uses Gemini's Interactions endpoint and defaults to
`gemini-3.8-flash`; change `LLM_MODEL` to another available Gemini model if
needed. The OpenAI-compatible provider remains available by setting
`LLM_PROVIDER=openai-compatible`, `OPENAI_API_KEY`, and optionally
`LLM_BASE_URL`.
Transient provider errors (including HTTP 503) are retried up to three times
with a short backoff; the provider response body is returned if they still fail.

Start the server from the project root:

```bash
RAG_DEVICE=cuda uvicorn api:app --host 0.0.0.0 --port 8000
```

The first retrieval request loads the embedding model and the default reranker
(`BAAI/bge-reranker-v2-m3`). Device selection defaults to `auto`, which uses
CUDA when PyTorch can access it and otherwise uses CPU. To require CUDA, set
`RAG_DEVICE=cuda`; the app reports a clear error if CUDA is unavailable. Set
`RERANKER_MODEL` to use another Sentence Transformers cross-encoder. Set
`RERANKER_ENABLED=false` to skip reranking on memory-limited servers; candidates
will retain their hybrid retrieval order. The model files must be available to
Sentence Transformers on the machine.

Install a CUDA-enabled PyTorch build that matches your NVIDIA driver before
installing the remaining requirements. Choose the command for your driver and
platform from the [official PyTorch install selector](https://pytorch.org/get-started/locally/).
Then verify `nvidia-smi` and `torch.cuda.is_available()` in the same Python
environment used to run the API.

Ask a question:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"ما أبرز إنجازات الجامعة؟","university":"auto"}'
```

`university` accepts `auto`, `svu`, or `svnu`. In `auto`, the API routes a
clearly named university to its index; if the question does not identify one,
it searches both indexes. The service has no custom UI or interactive API-doc
pages. `/ask` returns only the generated answer as JSON:

```json
{"answer":"نص الإجابة على السؤال"}
```

Each team can deploy this API on its own server and share that server's `/ask`
URL with the caller. The API is hosting-provider neutral.
Browser-based clients are allowed by default; set `CORS_ALLOW_ORIGINS` to a
comma-separated list of the UI origins to restrict cross-origin requests.

Other optional settings:

- `RAG_MAX_CONTEXT_CHARS` (default `18000`)
- `RAG_DEVICE` (`auto` by default; set to `cuda`, `cuda:0`, or `cpu`)
- `RERANKER_DEVICE` (optional override for the reranker only; e.g. `cpu`)
- `RERANKER_ENABLED` (default `true`; set `false` to skip the cross-encoder)
- `EMBED_BATCH_SIZE` (default `16`; increase only if GPU memory allows)
- `EMBED_MODEL` (default `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`; rebuild both university indexes after changing it)
- `LLM_TIMEOUT_SECONDS` (default `120` per attempt)
- `GEMINI_THINKING_LEVEL` (default `low` for quicker RAG answers; supported levels depend on the model)
- `LLM_PROVIDER` (default `gemini`)
- `GEMINI_API_KEY` (or `LLM_API_KEY` as a generic fallback)
- `LLM_MODEL` (default `gemini-3.8-flash` for Gemini)
- `CORS_ALLOW_ORIGINS` (default `*`; comma-separated UI origins can be specified)

If index artifacts are missing, build them with `python -m indexing.build_index`.

## Deploy

**Frontend (Vercel):** import the repo in Vercel, set *Root Directory* to `frontend`, no build command. Put your API URL in `DEFAULT_API` inside `frontend/index.html` (or open the site with `?api=https://...`).

**Backend:** the RAG models (PyTorch + cross-encoder) are too large for Vercel functions. Host `api.py` on Render, Railway, or Hugging Face Spaces:
`uvicorn api:app --host 0.0.0.0 --port $PORT`, and set `CORS_ALLOW_ORIGINS` to your Vercel domain.

`POST /ask` now returns `{ "answer": "...", "sources": [{title, university, url, date}] }`.

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
```

## API

- `GET /health` reports how many chunks each index has loaded.
- `POST /ask` → `{ "answer", "sources" }`, limited to `RATE_LIMIT_PER_MINUTE` requests per IP.
- Interactive docs at `/docs`.
