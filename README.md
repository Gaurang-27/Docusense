# DocuSense

DocuSense is a document question-answering workspace for one organization. Admins publish documents to a shared library. Signed-in users search that library or ask questions in private chats. Answers include numbered citations that open the source passage; when evidence is missing or cannot be verified, the app says so.

## Features

- **Shared knowledge library:** Admins upload PDF, TXT, Markdown, and CSV files, then reindex or retire them. Duplicate uploads are detected by content hash.
- **Document search:** Users search only published revisions and can inspect a PDF page, text line, or CSV row behind a result.
- **Optional Pinecone reranking:** When enabled, a hosted reranker reorders a larger set of vector-search candidates before the top passages reach the answer model. Vector order remains available if the reranker is unavailable.
- **Cited answers:** The assistant uses retrieved passages as evidence, checks source numbers, and labels a response as answered, partial, or unable to provide a verified answer.
- **Private conversations:** Each user can create, rename, reopen, and delete their own chats. Up to five recent exchanges help interpret follow-up questions. Saved citations remain visible as historical snippets if a source is later retired.
- **Admin Insights:** An admin can inspect request counts, failures, answer outcomes, and latency for the last 1, 7, or 30 days without storing questions or document text in the metrics.

## Architecture at a glance

```text
Browser (HTML, CSS, JavaScript)
        │ same-origin HTTP
        ▼
FastAPI: auth, documents, search, chats, Insights
        ├── SQLite: users, document status, chats, citations, metrics
        ├── Local state: uploaded originals, token key, vector publication ledger
        ├── Google GenAI: document and query embeddings; optional Gemini chat
        ├── Pinecone: document vectors and optional hosted reranking
        └── Optional Groq: chat model instead of Gemini
```

The server in [`docusense/api.py`](docusense/api.py) serves both the browser at `/` and the API under `/api/v1/`. The browser files in [`docusense/web/`](docusense/web/) have no separate build step. Authentication and document permissions are enforced by the API, not by hiding buttons in the browser.

### Publishing a document

1. An admin uploads a file. [`service.py`](docusense/service.py) checks its type, size, encoding, and content hash, then saves the original in the local state directory.
2. [`rag.py`](docusense/rag.py) extracts text and creates source-aware chunks. PDF chunks retain page numbers, text chunks retain line locations, and CSV rows become retrievable records.
3. [`document_manager.py`](docusense/document_manager.py) creates Gemini embeddings in batches, writes vectors to Pinecone, and verifies that the vectors can be fetched and queried.
4. The document becomes searchable only after verification and a matching active revision are recorded in the local publication ledger and SQLite. A failed reindex leaves the previous active revision available.

### Answering a question

1. [`chat.py`](docusense/chat.py) checks chat ownership, handles repeat request IDs safely, and loads up to five recent exchanges from that chat.
2. [`service.py`](docusense/service.py) searches the active document revisions. Vector search returns the top passages; optional reranking orders a wider candidate set before the best passages are selected.
3. [`answer.py`](docusense/answer.py) sends the question, limited history, and bounded excerpts to the configured chat model. History helps interpret follow-ups but is not treated as document evidence.
4. The answer layer checks claim citations against the supplied excerpts and checks whether question parts were addressed. It can make one repair attempt using the same evidence. Unsupported claims are removed; the final response may be partial, withheld, or an explicit insufficient-evidence answer.
5. The user message, final answer, and citation snapshots are saved together in SQLite. Clicking a current citation reads the original file and verifies its revision before showing the passage.

The citation and completeness checks are conservative text-based safeguards. They improve the app's handling of obvious unsupported output but cannot prove that every claim is factually correct.

## Main code and storage

| Location | Purpose |
| --- | --- |
| [`docusense/api.py`](docusense/api.py) | HTTP routes, authentication checks, app setup, and browser file serving. |
| [`docusense/service.py`](docusense/service.py), [`document_manager.py`](docusense/document_manager.py), [`rag.py`](docusense/rag.py) | Document lifecycle, extraction, embeddings, vector search, and reranking. |
| [`docusense/answer.py`](docusense/answer.py), [`chat.py`](docusense/chat.py) | Cited answer generation, validation, chat history, and saved exchanges. |
| [`docusense/chat_adapter.py`](docusense/chat_adapter.py), [`gemini_adapter.py`](docusense/gemini_adapter.py) | Provider interfaces for Groq/Gemini chat and Gemini embeddings. |
| [`docusense/repository.py`](docusense/repository.py), [`migrations/`](docusense/migrations/) | SQLite access and schema upgrades. |
| [`docusense/security.py`](docusense/security.py), [`manage_users.py`](docusense/manage_users.py) | Password hashing, bearer tokens, and local account creation. |
| [`docusense/observability.py`](docusense/observability.py), [`metrics.py`](docusense/metrics.py) | Safe request timing/events and admin Insights summaries. |
| [`tests/`](tests/) | Automated app checks and their document fixtures. |
| [`results/`](results/) | Saved evaluation outputs; not required to run the app. |

By default, runtime files go into `.docusense/`: SQLite databases, the token key, and uploaded originals. That directory and `.env` are ignored by Git. In Docker, `/data` is the state directory and a named volume preserves it across container restarts. Back up this state together with the Pinecone index configuration; the Docker volume does not contain remote vectors.

## Technology and performance choices

**Stack:** Python 3.12, FastAPI, Uvicorn, vanilla HTML/CSS/JavaScript, SQLite, Google GenAI, Pinecone, LangChain document utilities, PyPDF, python-dotenv, optional Groq chat, Argon2id/Fernet authentication, Docker Compose, and pytest.

**Efficiency and resilience:** documents are split into overlapping chunks rather than sent whole to the model; embeddings and vector writes are batched; duplicate files are identified by SHA-256; provider connections are initialized when needed; retrieval uses a configurable top-k; optional reranking falls back to vector order; chat history, evidence, output length, and repair attempts are bounded. Publication verification and revision filtering keep incomplete or retired vectors out of answers. These mechanisms are implemented in code; measured retrieval results are in [report.md](report.md).

## Requirements and configuration

- Python 3.12 and network access to Google GenAI and Pinecone.
- A Google API key and a Pinecone API key.
- An existing **dense cosine Pinecone index with 3,072 dimensions** for `gemini-embedding-001`. The app checks the actual embedding dimension and index compatibility before writing vectors.
- Optional Groq key and model if `LLM_PROVIDER=groq`; Gemini embeddings are still required.

Copy [`.env.example`](.env.example) to `.env` and replace its placeholder values. Keep `.env` private. `RERANK_ENABLED=false` is the default; `RETRIEVAL_CANDIDATES` and `RETRIEVAL_TOP_K` control candidate and final passage counts.

### Create the Pinecone index

Create a **standard vector index for externally generated vectors**, not a document index or an index that embeds text for you. Set the vector type to **dense**, dimensions to **3072**, and distance metric to **cosine**. The app generates embeddings with Gemini before sending vectors to Pinecone, so an integrated embedding model or a top-level document schema is incompatible with this adapter. Wait until the index reports ready, then put its exact name in `PINECONE_INDEX_NAME`. If the index setup exposes optional metadata-filter fields, make `owner_id`, `document_id`, and `revision` filterable.

### Choose the chat provider

The example `.env` selects **Gemini** chat by default. Keep `GOOGLE_API_KEY` for both embeddings and Gemini chat; `GEMINI_MODEL` is optional and defaults to the model configured in the code. To use **Groq** chat, set `LLM_PROVIDER=groq` and provide `GROQ_API_KEY` and `GROQ_MODEL`. Google is still used for embeddings with either choice. Model availability and usage limits depend on the provider account, so check that the selected chat model works with your key.

The live end-to-end numbers in [report.md](report.md#3-live-questions) used **Groq `openai/gpt-oss-20b`**, not the example's Gemini default. To run that same provider combination, select Groq explicitly in your private `.env`. The saved results are from an older answer prompt and do not benchmark the exact submitted v7 prompt.

### Optional reranking

Reranking is **implemented but disabled by default**. To try it, set these values in your private `.env`, then restart the API:

```dotenv
RERANK_ENABLED=true
PINECONE_RERANK_MODEL=bge-reranker-v2-m3
RETRIEVAL_CANDIDATES=20
RETRIEVAL_TOP_K=4
```

With reranking enabled, the app retrieves up to 20 **active-revision** Pinecone matches, asks Pinecone's hosted rerank model to order them, and sends the best four passages to the answer generator. The model must be available to your Pinecone account. If it is unavailable or returns an error or invalid ranking, the app uses the original vector top four; the request event records the retrieval mode and rerank stage timing. The fallback is tested locally. The saved end-to-end chat runs had reranking **off**; a separate 9-answerable-question retrieval comparison improved MRR@4 from **0.944 to 1.000** while Recall@4 stayed **1.000**. That small trial did not measure improved answer quality or the added latency/provider usage. See [report.md](report.md#4-vector-search-and-optional-reranking).

## Run on macOS

From the project folder:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env`, then create accounts and start the server. Passwords are entered at a prompt.

```bash
.venv/bin/python -m docusense.manage_users create --email admin@example.com --role admin
.venv/bin/python -m docusense.manage_users create --email user@example.com --role user
.venv/bin/python -m uvicorn docusense.api:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
```

## Run on Windows (PowerShell)

From the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env`, then run:

```powershell
.\.venv\Scripts\python.exe -m docusense.manage_users create --email admin@example.com --role admin
.\.venv\Scripts\python.exe -m docusense.manage_users create --email user@example.com --role user
.\.venv\Scripts\python.exe -m uvicorn docusense.api:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/), sign in as admin, publish documents, and start asking questions. The API schema is at `/docs`.

## Run with Docker on one server

After filling in `.env` and creating the Pinecone index:

```bash
docker compose up -d --build
docker compose exec api python -m docusense.manage_users create --email admin@example.com --role admin
curl http://127.0.0.1:8000/health
```

[`compose.yaml`](compose.yaml) publishes port 8000 only on the server's loopback address and mounts a persistent named volume at `/data`. Put an HTTPS reverse proxy in front of it for remote users. The container runs one worker because the SQLite state and publication ledger are designed for one app instance. This is not a multi-server deployment; it does not include SSO, OCR, or automated backups.

## Problems encountered and solutions

| Problem | Solution |
| --- | --- |
| A vector write could succeed only partially or an older revision could still exist. | Verify both fetch and query visibility before publication; search only revisions marked active in SQLite and the vector ledger. |
| A model could give an uncited or incomplete answer. | Ask for individually sourced claims, validate them against excerpts, make one bounded repair attempt, and mark or withhold output that still fails. |
| A shared library needed private user conversations. | Keep document publication shared, but check chat ownership on every chat route and save each user's history separately. |
| Provider failures and telemetry could leak document content. | Return sanitized provider errors and record only allowlisted route, status, timing, and failure-category fields. |

## Tests and measured results

Install `requirements-dev.txt` instead of `requirements.txt` to include pytest and HTTPX, then run `python -m pytest -q` with the virtual environment's Python. A clean install of this repository passed **95 tests** and `pip check`; the command and output summary are saved in [`results/test-summary.txt`](results/test-summary.txt). [report.md](report.md) separates software tests, scripted checks, live provider runs, the current v7 smoke check, and the retrieval-only reranking trial; [`results/`](results/) contains their saved outputs. The submitted v7 prompt passed a two-question Gemini/Pinecone smoke check, but has not been broadly benchmarked live. Independent answer-support review remains open.

For a small live check, first configure `.env` and create your Pinecone index as described above. Then run `.venv/bin/python -m scripts.submission_smoke --index YOUR_INDEX_NAME`, using the same name you set in `PINECONE_INDEX_NAME`. The script uses temporary local accounts and state, uploads the fictional `data/sample.pdf`, checks search, two chat questions, a citation preview, and admin Insights, then removes only the unique vector namespace it created for that run. Its [saved content-free result](results/submission-v7-smoke.json) passed with Gemini chat. This two-question smoke check is not a quality benchmark or a visual browser test.
