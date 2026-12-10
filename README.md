# Data Analytics Chatbot

A multi-agent assistant that answers questions over your **MySQL databases**,
**CSV/Excel files** and **company documents** (PDF, DOCX, TXT). Ask in everyday
language and get answers in Indonesian, with the queries, code and document
passages they came from, and an automatic check that the numbers in the answer
match the data.

---

## Table of contents

- [Architecture](#architecture)
- [Tech stack](#tech-stack)
- [Prerequisites](#prerequisites)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [How it works](#how-it-works)
- [Services, volumes & network](#services-volumes--network)
- [Operations](#operations)
- [Troubleshooting](#troubleshooting)
- [Local development (without Docker)](#local-development-without-docker)
- [Room for future work](#room-for-future-work)
- [Project layout](#project-layout)

---

## Architecture

```
                         Browser
                            │
                    Streamlit app (:8000)
          ┌─────────────────┴──────────────────┐
        Chat                              Data Sources
          │                                    │
  Classifier Agent                    connect / upload
          │                                    │
  Orchestrator Agent                  profile / extract / chunk
    ├─ query_data ─┬─ SQL Agent                │
    │              └─ Data Agent      LLM drafts a description
    └─ search_docs                             │
          │                           you review and approve
  Answer Agent + number check                  │
          │                                    │
          └──────────────┬─────────────────────┘
                         │
   ┌───────────┬─────────┼──────────┬──────────────┐
 Qdrant      MinIO     SQLite     MySQL          LLM API
 catalog &   files &   sources &  your data      OpenAI-compatible
 vectors     Parquet   run log    (external)     (external)
```

The embedding model runs inside the app container. Messages classified as
greetings, refusals, unclear requests or "summarize our chat" skip the
orchestrator.

## Tech stack

| Area | Technology |
|---|---|
| UI | Streamlit |
| Agent flow | LangGraph, LangChain |
| LLM | any OpenAI-compatible API |
| Embedding | `intfloat/multilingual-e5-base` (HuggingFace, CPU) |
| Vector store / catalog | Qdrant |
| Object storage | MinIO |
| App metadata | SQLite, database passwords encrypted with Fernet |
| Data sources | MySQL (SQLAlchemy, sqlglot), pandas, Parquet |
| Document extraction | PyMuPDF + Tesseract OCR, python-docx |

## Prerequisites

- Docker with Docker Compose
- An API key for an OpenAI-compatible LLM endpoint that supports JSON schema output and tool calling
- Internet access on first run, to download the embedding model
- Optional: a MySQL database to query, preferably with a **read-only** account

## Getting started

The compose file expects the project to live in `/opt/generative`.

```bash
cd /opt/generative
mkdir -p config logs data
cp config/properties.env.example config/properties.env
nano config/properties.env        # see Configuration

docker compose --env-file config/properties.env up -d --build
```

`config/properties.env` must exist **before** `up`, otherwise Docker creates a
directory with that name.

Open `http://<server-ip>:8000`, then:

1. Go to **Data Sources** and connect a database or upload files and documents.
2. Review the drafted descriptions and save them to the catalog.
3. Go to **Chat** and ask, for example: *"berapa transaksi gagal bulan lalu per kanal?"*

> **Warning:** the app has no login. Restrict ports 8000, 9000 and 9001 with a
> firewall or VPN.

## Configuration

All settings are read from `config/properties.env`. Never commit this file.
Restart the app after changing it.

| Key | Required | Value for Docker |
|---|---|---|
| `APP_NAME`, `APP_VERSION`, `API_PREFIX` | no | free text |
| `APP_PORT` | no | `8000` (must match `ports` in the compose file) |
| `DEBUG` | no | `false` |
| `MODEL_API_KEY` | yes | LLM API key |
| `MODEL_BASE_URL` | yes | OpenAI-compatible base URL |
| `MODEL_MODEL` | yes | LLM model name |
| `EMBEDDING_MODEL` | yes | `intfloat/multilingual-e5-base` |
| `EMBEDDING_PASSAGE_PREFIX` | yes | `"passage: "` (quoted, trailing space) |
| `EMBEDDING_QUERY_PREFIX` | yes | `"query: "` (quoted, trailing space) |
| `QDRANT_URL` | yes | `http://qdrant:6333` |
| `QDRANT_API_KEY` | no | empty for the bundled Qdrant |
| `QDRANT_COLLECTION` | yes | `data-analytics` |
| `MINIO_ENDPOINT` | yes | `<server-ip>:9000`, without `http://` |
| `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY` | yes | your choice (secret: at least 8 characters); also used to create the bundled MinIO account |
| `MINIO_SECURE` | no | `false`, or `true` behind HTTPS |
| `MINIO_BUCKET_DATASETS` | yes | `datasets` |
| `MINIO_BUCKET_DOCUMENTS` | yes | `documents` |
| `SQLITE_PATH` | yes | `./data/app.db` |
| `FERNET_KEY` | yes | encryption key, see below |
| `TESSDATA_PREFIX` | no | empty (set by the Docker image) |
| `APP_TIMEZONE` | yes | `Asia/Jakarta` |
| `LOG_PATH` | yes | `./logs/data_analytics.log` |

`MINIO_ENDPOINT` must be an address that **both the app and the browser** can
reach, because source files are opened through presigned URLs. Do not use
`minio:9000`.

Generate `FERNET_KEY` once:

```bash
python3 -c "import base64, os; print(base64.urlsafe_b64encode(os.urandom(32)).decode())"
```

If the key changes, stored database passwords can no longer be read.

MySQL connections are **not** configured here. Add them on the Data Sources page.

## How it works

### Answering a question

1. **Classifier Agent** reads the message and the last 3 turns, picks a route and rewrites follow-ups into a standalone question.
2. **Orchestrator Agent** chooses sources from their descriptions, makes a plan and calls tools (at most 8 calls).
3. **SQL Agent** writes a `SELECT` query; **Data Agent** writes pandas code that runs in a separate process. Each gets up to 3 attempts.
4. **Document search** retrieves relevant passages from Qdrant.
5. **Answer Agent** writes the answer. The app recalculates the figures and asks for one rewrite if they do not match.

### Ingestion

| Source | Process | What is stored |
|---|---|---|
| MySQL | read schema, profile selected tables, draft descriptions | description and profile in Qdrant; data stays in MySQL |
| CSV/Excel (max 50 MB) | clean, infer types, profile, draft description | original and Parquet in MinIO, description in Qdrant |
| PDF, DOCX, TXT (max 50 MB, PDF max 500 pages) | extract (OCR for scanned pages), draft description, chunk | original in MinIO, chunks in Qdrant |

Numbers in CSV/Excel text are read in English format: `1.500` means one and a
half, not one thousand five hundred.

### Data sent to the LLM

> **Important:** real data leaves your server. Sample rows, column values, query
> results and document passages are sent to the LLM API. Marking a column as
> sensitive hides its values from the profile and samples, but does **not** block
> queries on it. Revoke database access or remove the column for confidential data.

More detail (in Indonesian):
[chat flow](docs/flow-chat.md) ·
[ingestion](docs/ingestion.md) ·
[classifier](docs/classifier-agent.md) ·
[orchestrator](docs/orchestrator-agent.md) ·
[SQL agent](docs/sql-agent.md) ·
[data agent](docs/data-agent.md) ·
[answer agent](docs/answer-agent.md) ·
[history summarizer](docs/history-summarizer-agent.md)

## Services, volumes & network

| Service | Image | Published port | Purpose |
|---|---|---|---|
| `app` | built from `Dockerfile` | `8000` | Streamlit UI and agents |
| `qdrant` | `qdrant/qdrant` | `127.0.0.1:6333` | catalog and vectors |
| `minio` | `minio/minio` | `9000` (API), `9001` (console) | file storage |

| Volume or mount | Content |
|---|---|
| `/opt/generative/config/properties.env` | configuration (read-only) |
| `/opt/generative/logs` | `data_analytics.log` |
| `/opt/generative/data` | SQLite database |
| `qdrant_data` | Qdrant storage |
| `minio_data` | uploaded files |
| `hf_cache` | downloaded embedding model |

All services share the default Compose network, where the app reaches Qdrant at
`http://qdrant:6333`.

The Qdrant dashboard is only reachable from the server. From your computer, use
an SSH tunnel and open `http://localhost:6333/dashboard`:

```bash
ssh -L 6333:localhost:6333 user@<server-ip>
```

## Operations

Run these in `/opt/generative`. Every `docker compose` command needs
`--env-file`, so define a shortcut:

```bash
alias dc='docker compose --env-file config/properties.env'
```

| Task | Command |
|---|---|
| Status | `dc ps` |
| Application log | `tail -f logs/data_analytics.log` |
| Container output | `dc logs -f app` |
| Restart after a config change | `dc restart app` |
| Update after a code change | `dc up -d --build` |
| Stop | `dc down` |

> `dc down -v` **deletes** the Qdrant, MinIO and model cache volumes.

**Backup:** keep `config/properties.env` (it holds `FERNET_KEY`),
`/opt/generative/data`, and the `qdrant_data` and `minio_data` volumes together.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `isi MINIO_ACCESS_KEY` when running compose | add `--env-file config/properties.env` |
| "Konfigurasi belum diisi" on the home page | fill the keys listed in the message, then restart |
| "Tidak dapat membaca katalog sumber" in Chat | Qdrant is unreachable; check `dc ps` and `QDRANT_URL` |
| The "Buka" button does not open the file | `MINIO_ENDPOINT` is not reachable from the browser |
| Cannot connect to MySQL on the same server | inside the container `localhost` is the container itself; use the server IP |
| Scanned PDF fails with an OCR message | `TESSDATA_PREFIX` must be empty in `properties.env` when using Docker |
| Message about the model usage limit | the LLM API returned 429; try again later |
| First upload or question is very slow | the embedding model is being downloaded |

## Local development (without Docker)

Requires Python 3.10 or newer.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp config/properties.env.example config/properties.env
```

In `properties.env` use `QDRANT_URL=http://localhost:6333` and
`MINIO_ENDPOINT=localhost:9000`. Start only the backing services, then the app:

```bash
docker compose --env-file config/properties.env up -d qdrant minio
python app.py
```

For scanned PDFs, install the Tesseract `ind` and `eng` language data
([instructions](docs/ingestion.md#8-instalasi)).

## Room for future work

- User login and per-division access control (a division is currently only a label)
- Stronger sandbox for generated Python (it still has network access)
- Run the app container as a non-root user
- Persist chat history (it is lost on page refresh)
- Support databases other than MySQL
- Keep sensitive column choices when appending to a dataset
- Run OCR once per upload instead of twice
- Automated tests and an answer quality evaluation

## Project layout

```
.
├── app.py                  # launcher
├── app/
│   ├── agent/              # LangGraph flow and agents
│   ├── config/             # loads properties.env
│   ├── index/              # Qdrant indexing
│   ├── infra/              # MySQL, MinIO, Qdrant, SQLite clients
│   ├── ingestion/          # SQL, file and document ingestion
│   ├── llm/                # chat model and embedding
│   ├── prompts/            # prompt templates
│   ├── ui/                 # Streamlit pages
│   └── utils/              # chunking, extraction, sandbox, validation, logging
├── config/                 # properties.env.example
├── docs/                   # detailed documentation (Indonesian)
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```
