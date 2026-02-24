# Second Brain — Life OS

A local, private life OS that turns your notes, journal entries, and emails
into genuine insights using **LangChain** (unified LLM interface) +
**ChromaDB** (vector memory) + **sentence-transformers** (local embeddings).

Everything stays on your machine. The only outbound calls are to the LLM API.

---

## Quick Start

```bash
# 1. Clone / navigate to the project
cd second-brain

# 2. Install dependencies  (~2 min, downloads ~350 MB including torch)
pip install -r requirements.txt

# 3. Configure your API key
cp .env.example .env
# Edit .env and set ANTHROPIC_API_KEY=sk-ant-...

# 4. Run
python main.py

# 5. Open your browser
open http://localhost:8000
```

The sentence-transformer model (`all-MiniLM-L6-v2`, ~90 MB) downloads
automatically on first run and is cached locally.

---

## Switching LLM Providers

The LLM layer is built on LangChain's `init_chat_model` — swapping providers
is a one-line env-var change:

| Provider   | `.env` settings                          | Extra package       |
|------------|------------------------------------------|---------------------|
| Anthropic  | `LLM_PROVIDER=anthropic` `LLM_MODEL=claude-sonnet-4-6` | *(default)* |
| OpenAI     | `LLM_PROVIDER=openai` `LLM_MODEL=gpt-4o` | `pip install langchain-openai` |
| Ollama     | `LLM_PROVIDER=ollama` `LLM_MODEL=llama3` | `pip install langchain-ollama` |
| Google     | `LLM_PROVIDER=google_genai` `LLM_MODEL=gemini-1.5-pro` | `pip install langchain-google-genai` |

---

## Features

| Feature | Description |
|---------|-------------|
| **Add Entry** | Paste any text — note, journal, email, meeting notes. Auto-summarised on save. |
| **Vector Memory** | Every entry is chunked + embedded locally via sentence-transformers and stored in ChromaDB. |
| **Chat with Brain** | RAG-powered chat. Ask introspective questions and get answers citing your actual entries. |
| **Weekly Review** | Streams a structured review: Recurring Themes · Blind Spots · Unfinished Loops · Patterns · One Honest Reflection. |
| **Timeline** | Chronological view with tag/type filters. Click any entry to expand the full text. |
| **Sample Data** | "Load Sample Data" seeds 2 weeks of realistic journal entries — instantly demoable. |

---

## Example Questions to Ask

```
What am I avoiding?
What patterns do you see in my stress or anxiety?
What goals did I mention but never followed up on?
What am I spending most mental energy on?
What decisions have I been putting off?
How have my relationships been lately?
What has changed in the past two weeks?
```

---

## Project Structure

```
second-brain/
├── main.py          FastAPI app — all API routes
├── database.py      SQLite setup + CRUD (entries, reviews)
├── memory.py        ChromaDB + sentence-transformers embeddings
├── llm.py           LangChain LLM calls (summarise, chat, review)
├── frontend/
│   └── index.html   Complete single-file UI (dark, minimal)
├── requirements.txt
├── .env.example
└── README.md
```

Generated at runtime:
```
second_brain.db      SQLite database
chroma_db/           ChromaDB vector store
```

---

## API Reference

| Method | Route | Description |
|--------|-------|-------------|
| `POST` | `/entries` | Add entry (auto-embeds + summarises) |
| `GET`  | `/entries` | List entries (`?tags=work&source_type=journal&limit=50`) |
| `POST` | `/chat` | RAG chat — returns SSE stream |
| `POST` | `/review/generate` | Generate weekly review — SSE stream |
| `POST` | `/review/save` | Persist a generated review |
| `GET`  | `/review/list` | List all past reviews |
| `GET`  | `/timeline` | Entries in chronological order |
| `POST` | `/seed` | Load 2 weeks of demo data |

Interactive API docs: `http://localhost:8000/docs`
