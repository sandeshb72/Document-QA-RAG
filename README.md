# Document Q&A using RAG

A FastAPI application for asking questions about PDF, TXT and Markdown files.

## How it works

1. Extract text and split it into overlapping chunks.
2. Create embeddings and index them using FAISS in live mode.
3. Retrieve the three most relevant chunks for a question.
4. Send the retrieved text to the language model and display its answer alongside the source passages.

Offline mode uses hashed word vectors and returns matching text rather than a generated answer. To try it, upload `samples/ai_notes.txt` and ask what retrieval augmented generation means.

## Setup

Python 3.11 or 3.12 is recommended. From the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8001
```

On Linux or macOS, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. Open http://127.0.0.1:8001.

## LLM configuration

To enable model calls, install the extra dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-live.txt
Copy-Item .env.example .env
```

Set `APP_MODE=live` and `OPENAI_API_KEY` in `.env`, then restart the server. The chat and embedding models can be changed in the same file. API calls may incur charges and send data to the model provider. Do not commit `.env` or use sensitive data.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install pytest httpx
.\.venv\Scripts\python.exe -m pytest -q
```

The tests cover offline mode. Live API integration still needs testing with a valid key.

## API

- `GET /api/status` — current mode and document
- `POST /api/documents/upload` — upload a file (multipart field `file`)
- `POST /api/documents/ask` — accepts `{"question": "What is RAG?"}`
- `DELETE /api/documents` — clear the active document

API documentation: `/docs`.

## Limitations

One active document is stored in memory. Files are limited to 5 MB, 50 PDF pages and 250 chunks. Scanned PDFs require OCR before upload. Intended for local use.
