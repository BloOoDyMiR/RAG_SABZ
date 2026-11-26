# RAG Sabz

Small Persian support chat for نسخه سبز. Upload the knowledge files in the app. They are not part of this repository.

Search is hybrid. BM25 over normalized Persian text supplies 70 percent of the score, and `text-embedding-3-small` from GapGPT supplies the rest. Each side is divided by its own best score before they are added, so an article that clearly matches the wording stays above a neighbor with a slightly closer vector. The chat model sees the top 4 chunks and the last 10 messages. Swagger is at `/docs`. The chat page is at `/`.

## Run locally

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements-dev.txt
copy .env.example .env
```

Put the GapGPT key in `API_KEY`. Then:

```bash
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` and upload `insurance-support.sample.fa.md` and the product PDF. Leave `HANDOFF.fa.md` out of the index. Its rules are already the system prompt.

`GET /api/health` shows whether the key is set, without revealing it.

## Server

Port 443 is free on the current host. Do not bind 22, 433, 2096, 2445, or 8443.

```bash
cd /opt/rag-sabz
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
# set API_KEY, then:
sudo cp deploy/rag-sabz.service /etc/systemd/system/rag-sabz.service
sudo systemctl enable --now rag-sabz
```

The service uses `/root/cert.crt` and `/root/private.key`. If a browser reports an incomplete chain, point `--ssl-certfile` at the file under `/root/cert` that includes the intermediates.

Check the chat model against the account before relying on the default:

```bash
curl https://api.gapgpt.app/v1/models -H "Authorization: Bearer $API_KEY"
```

Set `CHAT_MODEL` in `.env` to an id that call returns.

## API

- `POST /api/documents` uploads `.md`, `.txt`, or `.pdf` files and indexes them.
- `GET /api/documents` and `DELETE /api/documents/{id}` manage that index.
- `POST /api/retrieve` returns the top chunks for a query.
- `POST /api/chat` with `message` and optional `session_id` answers from those chunks.
- `GET /api/sessions` and `GET /api/sessions/{id}/messages` are the chat history.

Markdown files are split on `##` headings. A heading such as `KB-INS-001 | ...` becomes the article id. PDF files are split by page.

## Tests

```bash
.venv\Scripts\python -m pytest tests/test_rag.py
```

`tests/test_live.py` calls GapGPT and reads the local knowledge files. It does not run unless `RUN_LIVE=1`.
