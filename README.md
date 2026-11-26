# RAG Sabz

Small Persian support chat for نسخه سبز. Upload the knowledge files in the app. They are not part of this repository.

Search is hybrid. BM25 over normalized Persian text supplies 70 percent of the score, and `text-embedding-3-small` from GapGPT supplies the rest. Each side is divided by its own best score before they are added, so an article that clearly matches the wording stays above a neighbor with a slightly closer vector. The chat model sees the top 4 chunks and the last 10 messages. Swagger is at `/docs`. The chat page is at `/`.

## Run locally

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements-dev.txt
copy .env.example .env
```

Put the GapGPT key in `API_KEY`. Build the chat page once, then start the API:

```bash
cd web
npm install
npm run build
cd ..
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The page at `/` is the React chat. Answers stream from `POST /api/chat/stream`. `POST /api/chat` still returns the full reply for Swagger.

Open `http://127.0.0.1:8000` and upload `insurance-support.sample.fa.md` and the product PDF. Leave `HANDOFF.fa.md` out of the index. Its rules are already the system prompt.

`GET /api/health` shows whether the key is set, without revealing it.

## Server

Put the repo on the Linux host, create `.env` with `API_KEY`, then:

```bash
bash start.sh
```

The script creates the virtualenv, installs Python packages, and starts the app in the background. With `/root/cert.crt` and `/root/private.key` it listens on 443. Otherwise it listens on 8000. It does not use ports 22, 433, 2096, 2445, or 8443. Logs go to `logs/rag.log`.

Check the chat model against the account before relying on the default:

```bash
curl https://api.gapgpt.app/v1/models -H "Authorization: Bearer $API_KEY"
```

Set `CHAT_MODEL` in `.env` to an id that call returns.

## API

- `POST /api/documents` uploads `.md`, `.txt`, or `.pdf` files and indexes them.
- `GET /api/documents` and `DELETE /api/documents/{id}` manage that index.
- `POST /api/retrieve` returns the top chunks for a query.
- `POST /api/chat` returns a full answer. `POST /api/chat/stream` sends the same answer as server-sent events.
- `GET /api/sessions` and `GET /api/sessions/{id}/messages` are the chat history.

Markdown files are split on `##` headings. A heading such as `KB-INS-001 | ...` becomes the article id. PDF files are split by page.

## Tests

```bash
.venv\Scripts\python -m pytest tests/test_rag.py
```

`tests/test_live.py` calls GapGPT and reads the local knowledge files. It does not run unless `RUN_LIVE=1`.
