"""
main.py — FastAPI application: all routes + startup.

Run with:
    python main.py
or
    uvicorn main:app --reload
"""

import json
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()

import database
import gmail as gmail_module
import llm
import memory

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Second Brain Life OS",
    description="A local, private life OS powered by LangChain + Claude.",
    version="1.0.0",
)

FRONTEND_DIR = Path(__file__).parent / "frontend"
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.on_event("startup")
def startup() -> None:
    database.init_db()
    logger.info("Database initialised at %s", database.DB_PATH.resolve())
    logger.info(
        "LLM: %s / %s",
        os.getenv("LLM_PROVIDER", "anthropic"),
        os.getenv("LLM_MODEL", "claude-sonnet-4-6"),
    )


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class EntryCreate(BaseModel):
    content:     str
    source_type: str       = "note"
    tags:        list[str] = []


class ChatRequest(BaseModel):
    message: str


# ---------------------------------------------------------------------------
# Frontend
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "index.html"))


# ---------------------------------------------------------------------------
# Entries
# ---------------------------------------------------------------------------

@app.post("/entries", summary="Add a new entry (auto-embeds + summarises)")
async def create_entry(body: EntryCreate) -> dict:
    if not body.content.strip():
        raise HTTPException(status_code=400, detail="Entry content cannot be empty.")

    # Generate one-sentence summary via LangChain
    try:
        summary = await llm.summarize_entry(body.content, body.source_type)
    except Exception as exc:
        logger.warning("Summary generation failed: %s", exc)
        summary = body.content[:120].rstrip() + ("…" if len(body.content) > 120 else "")

    # Persist in SQLite
    entry = database.create_entry(
        content=body.content,
        source_type=body.source_type,
        tags=body.tags,
        summary=summary,
    )

    # Embed into ChromaDB (non-fatal)
    try:
        memory.add_entry(
            entry_id=entry["id"],
            content=body.content,
            source_type=body.source_type,
            tags=body.tags,
            created_at=entry["created_at"],
        )
    except Exception as exc:
        logger.warning("ChromaDB upsert failed for entry %d: %s", entry["id"], exc)

    return entry


@app.get("/entries", summary="List entries with optional filters")
def list_entries(
    tags:        Optional[str] = Query(None, description="Comma-separated tag names"),
    source_type: Optional[str] = None,
    start_date:  Optional[str] = None,
    end_date:    Optional[str] = None,
    limit:       int           = Query(100, le=500),
) -> list[dict]:
    tag_list = [t.strip() for t in tags.split(",")] if tags else None
    return database.get_entries(
        tags=tag_list,
        source_type=source_type,
        start_date=start_date,
        end_date=end_date,
        limit=limit,
    )


# ---------------------------------------------------------------------------
# Chat  (SSE stream)
# ---------------------------------------------------------------------------

@app.post("/chat", summary="RAG chat over stored memories — SSE stream")
async def chat(body: ChatRequest) -> StreamingResponse:
    """
    SSE event types:
      {"type": "sources",  "sources": [...]}
      {"type": "text",     "text": "..."}
      {"type": "done"}
      {"type": "error",    "text": "..."}
    """
    if not body.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    memories = memory.query_memories(body.message, n_results=8)

    if not memories:
        async def _no_mem():
            yield f"data: {json.dumps({'type': 'error', 'text': 'No memories yet — add some entries first.'})}\n\n"
        return StreamingResponse(_no_mem(), media_type="text/event-stream")

    return StreamingResponse(
        llm.stream_chat(body.message, memories),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Weekly review  (SSE stream)
# ---------------------------------------------------------------------------

@app.post("/review/generate", summary="Generate weekly life review — SSE stream")
def generate_review() -> StreamingResponse:
    entries = database.get_entries_for_week(days=7)
    return StreamingResponse(
        llm.stream_review(entries),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/review/save", summary="Persist a completed review")
def save_review(body: dict) -> dict:
    content    = body.get("content", "").strip()
    week_start = body.get("week_start", "")
    week_end   = body.get("week_end", "")
    if not content:
        raise HTTPException(status_code=400, detail="Review content is empty.")
    return database.save_review(week_start, week_end, content)


@app.get("/review/list", summary="List all past weekly reviews")
def list_reviews() -> list[dict]:
    return database.get_reviews()


# ---------------------------------------------------------------------------
# Timeline
# ---------------------------------------------------------------------------

@app.get("/timeline", summary="Entries in chronological order for timeline view")
def timeline(
    tags:        Optional[str] = Query(None),
    source_type: Optional[str] = None,
    start_date:  Optional[str] = None,
    end_date:    Optional[str] = None,
) -> list[dict]:
    tag_list = [t.strip() for t in tags.split(",")] if tags else None
    entries  = database.get_entries(
        tags=tag_list,
        source_type=source_type,
        start_date=start_date,
        end_date=end_date,
        limit=300,
    )
    return list(reversed(entries))   # oldest first for timeline


# ---------------------------------------------------------------------------
# Seed demo data
# ---------------------------------------------------------------------------

_SEED_ENTRIES = [
    {
        "content": (
            "Had a really tough call with Sarah today. She mentioned the Q3 projections again "
            "and I just… froze. I don't know why I keep avoiding this conversation about the "
            "budget reallocation. Every time it comes up I change the subject. I need to just "
            "have the uncomfortable talk but I keep telling myself 'next week'."
        ),
        "source_type": "journal",
        "tags":        ["work", "relationships"],
        "days_ago":    13,
        "summary":     "Froze again when budget reallocation came up — avoiding the conversation by promising 'next week'",
    },
    {
        "content": (
            "Gym session: 45 min cardio + upper body. Felt good. Also remembered I wanted to "
            "look into that online nutrition course. Added it to my list (again). Third time "
            "I've 'added it to my list'. Maybe I don't actually want to do it?"
        ),
        "source_type": "note",
        "tags":        ["health"],
        "days_ago":    12,
        "summary":     "Good workout; added the nutrition course to my list for the third time without acting on it",
    },
    {
        "content": (
            "Meeting with the product team went sideways. Alex keeps dismissing my input on "
            "the UX feedback. I said I'd 'circle back' on the mobile flow but honestly I'm "
            "not sure anyone actually cares what I think on this one. Maybe I should just "
            "stop volunteering ideas until I feel more established."
        ),
        "source_type": "meeting",
        "tags":        ["work"],
        "days_ago":    11,
        "summary":     "Felt dismissed in product meeting; considering pulling back from sharing ideas altogether",
    },
    {
        "content": (
            "Mum called. Forgot to call her back last Sunday. She didn't say anything but I "
            "could tell she was hurt. I keep meaning to set a weekly reminder but I never do. "
            "Also — I've been snapping at people at home more than usual. Stress probably."
        ),
        "source_type": "journal",
        "tags":        ["relationships", "health"],
        "days_ago":    10,
        "summary":     "Forgot to call mum again; noticed I've been short-tempered at home from stress",
    },
    {
        "content": (
            "Finished reading 'Range' by David Epstein. The whole thesis — that breadth beats "
            "early specialisation — hit me hard. I've been feeling guilty about not 'niching down' "
            "but maybe that's not actually the right move for me. Lots to think about. "
            "Want to reread chapter 6."
        ),
        "source_type": "note",
        "tags":        ["personal"],
        "days_ago":    10,
        "summary":     "Finished 'Range'; its argument against over-specialisation challenged my guilt about not niching down",
    },
    {
        "content": (
            "Anxiety was high today. Couldn't figure out why. Lay in bed for an extra 30 "
            "minutes just dreading the workday. Eventually got up and it was fine. But that "
            "dread feeling in the morning has been happening more often — maybe 3× this week. "
            "What's that about?"
        ),
        "source_type": "journal",
        "tags":        ["health", "personal"],
        "days_ago":    9,
        "summary":     "Morning dread for the third time this week — anxious before the day starts with no clear cause",
    },
    {
        "content": (
            "Invoice still unpaid from the Miller project — going on 6 weeks now. I've sent "
            "two follow-ups. Need to send a firmer message but I keep softening the language. "
            "Why do I make myself so easy to ignore with money stuff? Need to just be direct."
        ),
        "source_type": "note",
        "tags":        ["finance", "work"],
        "days_ago":    8,
        "summary":     "Miller invoice six weeks overdue — keep softening the follow-up instead of being direct",
    },
    {
        "content": (
            "The budget conversation with Sarah happened. Kind of. I brought it up but then "
            "let her steer us toward talking about the new client instead. So… I technically "
            "initiated but nothing got resolved. Same pattern. The real issue is I don't want "
            "to hear that my department might be cut."
        ),
        "source_type": "journal",
        "tags":        ["work"],
        "days_ago":    6,
        "summary":     "Raised the budget topic with Sarah but let her redirect it — technically initiated, nothing resolved",
    },
    {
        "content": (
            "Amazing run this morning. 8 km, personal best. Felt completely different — clear "
            "head, no anxiety, genuine joy. Why don't I do this more? Every time I run I feel "
            "better. Every time I skip I feel worse. This is not complicated and yet I keep "
            "choosing the harder option."
        ),
        "source_type": "journal",
        "tags":        ["health", "personal"],
        "days_ago":    5,
        "summary":     "Personal-best 8 km run — clear head, no anxiety; frustrated I don't do this consistently",
    },
    {
        "content": (
            "Email from old mentor James offering to connect me with someone at a company "
            "I've been interested in. I drafted a reply, then didn't send it. What am I "
            "waiting for? It's been sitting in my drafts for 3 days. The opportunity "
            "window is probably closing."
        ),
        "source_type": "email",
        "tags":        ["work", "personal"],
        "days_ago":    4,
        "summary":     "Mentor James offered an introduction — reply drafted but sitting unsent in drafts for three days",
    },
    {
        "content": (
            "Therapy session today. We talked about the pattern of 'pre-rejecting' myself — "
            "deciding something won't work before trying, so I don't have to face the rejection. "
            "Dr K said it's a protection mechanism. It clicked. The budget talk, the email to "
            "James, the nutrition course. I decide they're pointless before they start."
        ),
        "source_type": "journal",
        "tags":        ["health", "personal"],
        "days_ago":    3,
        "summary":     "Therapy insight: 'pre-rejection' pattern explains the budget avoidance, unsent email, and nutrition course",
    },
    {
        "content": (
            "Morning anxiety again. But this time I noticed it instead of just suffering "
            "through it. Got up, made coffee, wrote for 20 minutes. It actually helped. "
            "Want to try this more. Also: still haven't sent the email to James. "
            "Still haven't called mum. Still haven't followed up on the invoice."
        ),
        "source_type": "journal",
        "tags":        ["health", "personal"],
        "days_ago":    2,
        "summary":     "Managed morning anxiety by writing — but the email, mum's call, and invoice still undone",
    },
    {
        "content": (
            "Long video call with old uni friends tonight. Laughed properly for the first "
            "time in weeks. Realised I've been in my own head too much lately. Need more of "
            "this. Also realised I haven't made plans with anyone in about a month — I've "
            "been turning down invitations without noticing I was doing it."
        ),
        "source_type": "journal",
        "tags":        ["relationships", "personal"],
        "days_ago":    1,
        "summary":     "First genuine laugh in weeks with old friends — realised I've quietly declined all invitations for a month",
    },
    {
        "content": (
            "Sent the email to James this morning. Took 4 minutes. Felt terrifying and then "
            "immediately fine. He replied within an hour — we have a call Thursday. Also sent "
            "the firm invoice follow-up. And I called mum. All the things I'd been avoiding "
            "for weeks — done in one morning. Why is starting always the hardest part?"
        ),
        "source_type": "journal",
        "tags":        ["work", "finance", "relationships", "personal"],
        "days_ago":    0,
        "summary":     "Sent the email, chased the invoice, and called mum — all avoided for weeks, done in one morning",
    },
]


@app.post("/seed", summary="Seed 2 weeks of realistic demo entries")
def seed_sample_data() -> dict:
    now     = datetime.now()
    created = []

    for sample in _SEED_ENTRIES:
        days     = sample.get("days_ago", 0)
        entry_ts = (now - timedelta(days=days, hours=9)).strftime("%Y-%m-%d %H:%M:%S")

        entry = database.create_entry(
            content=sample["content"],
            source_type=sample["source_type"],
            tags=sample["tags"],
            summary=sample["summary"],
            created_at=entry_ts,
        )

        try:
            memory.add_entry(
                entry_id=entry["id"],
                content=entry["content"],
                source_type=entry["source_type"],
                tags=entry["tags"],
                created_at=entry["created_at"],
            )
        except Exception as exc:
            logger.warning("Seed embed failed for entry %d: %s", entry["id"], exc)

        created.append(entry)

    logger.info("Seeded %d entries", len(created))
    return {"seeded": len(created), "message": "Sample data loaded successfully."}


# ---------------------------------------------------------------------------
# Gmail routes
# ---------------------------------------------------------------------------

@app.get("/gmail/status", summary="Check Gmail connection status")
def gmail_status() -> dict:
    if not (os.environ.get("GOOGLE_CLIENT_ID") and os.environ.get("GOOGLE_CLIENT_SECRET")):
        return {"connected": False, "email": None, "credentials_configured": False}
    connected = gmail_module.is_connected()
    email     = gmail_module.get_connected_email() if connected else None
    return {"connected": connected, "email": email, "credentials_configured": True}


@app.get("/gmail/auth", summary="Start Gmail OAuth2 flow")
def gmail_auth() -> RedirectResponse:
    try:
        url = gmail_module.get_auth_url()
    except EnvironmentError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return RedirectResponse(url)


@app.get("/gmail/callback", summary="OAuth2 callback — exchanges code for token")
def gmail_callback(code: str, state: str) -> RedirectResponse:
    try:
        gmail_module.exchange_code(code, state)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return RedirectResponse("/?tab=import&gmail=connected")


@app.get("/gmail/emails", summary="Fetch recent emails from Gmail")
def gmail_emails(
    max_results: int  = Query(20, ge=1, le=50),
    label:       str  = Query("INBOX"),
    q:           str  = Query(""),
) -> list[dict]:
    try:
        emails = gmail_module.fetch_emails(max_results=max_results, label=label, query=q)
    except ValueError as e:
        raise HTTPException(status_code=401, detail=str(e))
    except Exception as e:
        msg = str(e)
        if "accessNotConfigured" in msg or "not been used" in msg:
            raise HTTPException(
                status_code=403,
                detail="Gmail API is not enabled in your Google Cloud project. "
                       "Go to console.developers.google.com → select your project → "
                       "search 'Gmail API' → Enable, then wait 1 minute and retry.",
            )
        raise HTTPException(status_code=500, detail=msg)
    # Return lightweight preview (no full body to keep response small)
    return [
        {
            "id":       e["id"],
            "subject":  e["subject"],
            "sender":   e["sender"],
            "date":     e["date"],
            "iso_date": e["iso_date"],
            "snippet":  e["snippet"],
        }
        for e in emails
    ]


class GmailImportRequest(BaseModel):
    email_ids: list[str]
    tags:      list[str] = []


@app.post("/gmail/import", summary="Import selected Gmail emails as entries")
async def gmail_import(body: GmailImportRequest) -> dict:
    if not body.email_ids:
        raise HTTPException(status_code=400, detail="No email IDs provided.")

    imported = []
    errors   = []

    for msg_id in body.email_ids:
        try:
            # Fetch full email
            email   = gmail_module.fetch_email_by_id(msg_id)
            content = gmail_module.email_to_entry_content(email)

            # Generate summary
            try:
                summary = await llm.summarize_entry(content, "email")
            except Exception:
                summary = email["subject"][:120]

            # Persist to SQLite (use the email's actual send date)
            entry = database.create_entry(
                content=content,
                source_type="email",
                tags=body.tags,
                summary=summary,
                created_at=email["iso_date"],
            )

            # Embed into ChromaDB
            try:
                memory.add_entry(
                    entry_id=entry["id"],
                    content=content,
                    source_type="email",
                    tags=body.tags,
                    created_at=entry["created_at"],
                )
            except Exception as e:
                logger.warning("Embed failed for Gmail entry %d: %s", entry["id"], e)

            imported.append({"entry_id": entry["id"], "subject": email["subject"]})

        except Exception as e:
            logger.error("Failed to import message %s: %s", msg_id, e)
            errors.append({"email_id": msg_id, "error": str(e)})

    return {"imported": len(imported), "entries": imported, "errors": errors}


@app.delete("/gmail/disconnect", summary="Remove stored Gmail token")
def gmail_disconnect() -> dict:
    gmail_module.disconnect()
    return {"disconnected": True}


# ---------------------------------------------------------------------------
# Dev server
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
