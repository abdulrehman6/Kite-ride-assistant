# Kite Ride Assistant
**LangGraph + Ollama + Qdrant + FastAPI**, running 100% locally.

A multi-agent support desk for a fictional e-bike and e-scooter sharing company, "Kite Rides".
Riders pay as they go, buy a Day Pass, or join a Member plan. Each message is routed to a
specialist agent. The agents use tools, remember the conversation (short-term) and facts about
the user (long-term), answer from a vector database (RAG), open support tickets, and are served
over a FastAPI REST + streaming API with a small web chat page.

```
 START ─► load_memory ─► supervisor ─┬─► researcher ⇄ researcher_tools   search_knowledge_base (RAG)
                                     ├─► billing    ⇄ billing_tools      calculator, estimate_ride_cost,
                                     │                                   get_current_time, remember_fact
                                     ├─► ticket     ⇄ ticket_tools       create_support_ticket, list_my_tickets
                                     └─► chat       ⇄ chat_tools         remember_fact
                                                 │
                                                END
```

## What changed from the Nimbus Hosting version
| | Nimbus Support Assistant | Kite Ride Assistant |
|---|---|---|
| Vector database | Chroma (`data/chroma`) | **Qdrant** local mode (`data/qdrant`) |
| Company | Web hosting | E-bike / e-scooter sharing |
| Business model | Subscription plans (monthly / yearly) | **Usage-based**: unlock fee + per-minute, Day Pass, Member plan |
| Price tool | `estimate_hosting_cost` | `estimate_ride_cost` (money kept in cents) |
| Documents | plans, policies, faq | pricing, policies, faq |
| Ticket numbers | NB-1001 | KT-1001 |

## Quick start (one command)

Install Python (3.10+) and Ollama first. Then, inside this folder:

```powershell
python run.py
```

| Command | Use it when |
|---|---|
| `python run.py` | Normal start (qwen2.5:7b) |
| `python run.py --small` | Laptop has 8 GB RAM (qwen2.5:3b) |
| `python run.py --reindex` | You added or changed files in `data/docs` |
| `python run.py --port 8001` | Port 8000 is busy |

## Manual start

```powershell
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m app.ingest
.\.venv\Scripts\uvicorn app.main:app
```

Chat page: http://localhost:8000    API docs: http://localhost:8000/docs
Terminal chat: `.\.venv\Scripts\python cli.py --user sara`

## Things to try

| Message | Expected route / tool |
|---|---|
| "How much is an e-bike per minute?" | researcher -> `search_knowledge_base` (pricing.md) |
| "Can I get a refund if the scooter would not unlock?" | researcher -> policies.md |
| "How much is a 40 minute e-bike ride with a helmet?" | billing -> `estimate_ride_cost` |
| "What is 15% of 240?" | billing -> `calculator` |
| "The scooter will not unlock, please help" | ticket -> `create_support_ticket` |
| "Show my tickets" | ticket -> `list_my_tickets` |
| "Hi, my name is Sara and I ride to work" | chat -> `remember_fact` |
| (click New chat) "What's my name?" | chat answers from long-term memory |

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Is Ollama up, are the models pulled |
| POST | `/api/chat` | `{message, thread_id?, user_id}` -> `{reply, route, tools_used, thread_id}` |
| POST | `/api/chat/stream` | Same body, Server-Sent Events: `route`, `tool`, `token`, `done` |
| GET | `/api/threads/{thread_id}` | Conversation history |
| GET / DELETE | `/api/users/{user_id}/memories` | List / wipe long-term memories |
| GET | `/api/users/{user_id}/tickets` | List the tickets of one user |
| POST | `/api/ingest` | `{text, source}` to index text, or `{}` to re-index `data/docs` |

## Configuration (environment variables)

`OLLAMA_BASE_URL`, `CHAT_MODEL` (default `qwen2.5:7b`), `EMBED_MODEL` (default
`nomic-embed-text`), `MAX_HISTORY_MESSAGES` (20), `RAG_TOP_K` (4), `CHUNK_SIZE` (800),
`RECURSION_LIMIT` (15), `SQLITE_PATH`, `QDRANT_DIR`, `DOCS_DIR`.

## Qdrant local mode: one program at a time

Qdrant here is a Python library that saves into `data/qdrant`. It needs no server, but only
ONE program can open that folder at once. So: stop the server (Ctrl + C) before running
`python -m app.ingest` or `show_qdrant.py`. `python run.py --reindex` handles this for you
because it ingests before it starts the server.

## Use your own company

Replace the files in `data/docs/` with your own `.md` / `.txt` files and run
`python run.py --reindex`. If your prices are not the Kite ones, also edit the price table
at the top of the fare section in `app/tools.py`.

## Project layout

```
app/
  config.py     settings from env vars
  llm.py        ChatOllama / OllamaEmbeddings factory
  rag.py        vector DB: ingest + search (Qdrant)
  tools.py      calculator, ride price estimate, time, search, tickets, remember_fact
  memory.py     checkpointer + store (SQLite), history trimming
  graph.py      LangGraph supervisor + 4 agents
  assistant.py  service layer used by API and CLI
  main.py       FastAPI app
  ingest.py     `python -m app.ingest`
  static/       web chat page
run.py          one-command start
cli.py          terminal chat
show_qdrant.py  look inside the vector database
data/docs/      knowledge-base documents
tests/          11 offline tests with a fake LLM
```
