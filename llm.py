"""
llm.py — All LLM calls routed through LangChain's unified interface.

Provider and model are read from environment variables so you can swap
backends (Anthropic → OpenAI → Ollama, etc.) without touching this file:

    LLM_PROVIDER=anthropic   LLM_MODEL=claude-sonnet-4-6   (default)
    LLM_PROVIDER=openai      LLM_MODEL=gpt-4o
    LLM_PROVIDER=ollama      LLM_MODEL=llama3

Just install the matching langchain-<provider> package and set the
relevant API key in .env.

Three public coroutines / async generators:
  • summarize_entry  — one-sentence summary, returns str
  • stream_chat      — RAG chat, async-yields SSE strings
  • stream_review    — weekly life review, async-yields SSE strings
"""

import json
import logging
import os
from typing import AsyncGenerator

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Provider config (all overridable via .env)
# ---------------------------------------------------------------------------

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic")
LLM_MODEL    = os.getenv("LLM_MODEL",    "claude-sonnet-4-6")


def _llm(**kwargs):
    """
    Return a LangChain ChatModel for the configured provider.
    Extra kwargs (e.g. max_tokens, temperature) are forwarded.
    """
    return init_chat_model(LLM_MODEL, model_provider=LLM_PROVIDER, **kwargs)


# ---------------------------------------------------------------------------
# System prompt — injected into every conversation
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are the user's Second Brain — you have read everything they've shared \
with you. You speak directly, warmly, and with genuine insight.

Never give generic life advice. Every observation must be grounded in \
something specific from their entries.

When you notice a pattern the user may not have seen, point it out gently \
but clearly.

Always reference the date and context of entries you're drawing from.

You are not a productivity coach or a self-help guru. You are a thoughtful, \
honest friend who has been paying close attention to this person's life.\
"""


# ---------------------------------------------------------------------------
# SSE helper
# ---------------------------------------------------------------------------

def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def summarize_entry(content: str, source_type: str) -> str:
    """
    Generate a one-sentence (≤ 20 word) summary of an entry.
    Called on every save to populate the timeline / recent-list preview.
    """
    model = _llm(max_tokens=60)
    response = await model.ainvoke([
        HumanMessage(content=(
            f"Summarise this {source_type} entry in exactly one sentence "
            f"of at most 20 words. Be specific, not generic:\n\n{content}"
        )),
    ])
    return response.content.strip().rstrip(".")


async def stream_chat(
    user_message: str,
    memories: list,
) -> AsyncGenerator[str, None]:
    """
    RAG chat: build context from retrieved memory chunks, then stream the
    Claude response as SSE events.

    Event types:
      {"type": "sources",  "sources": [...]}   — emitted once, before text
      {"type": "text",     "text": "..."}       — streamed token by token
      {"type": "done"}
      {"type": "error",    "text": "..."}
    """
    # ── Build context block from retrieved chunks ─────────────────────────
    context_parts: list[str] = []
    seen_ids:      set[str]  = set()
    sources_out:   list[dict] = []

    for m in memories:
        meta     = m["metadata"]
        entry_id = meta.get("entry_id", "?")
        date     = meta.get("created_at", "")[:10]
        src      = meta.get("source_type", "note")

        context_parts.append(f"[{date} | {src}]\n{m['content']}")

        if entry_id not in seen_ids:
            seen_ids.add(entry_id)
            sources_out.append({
                "entry_id":    entry_id,
                "date":        date,
                "source_type": src,
                "relevance":   m.get("relevance", 0.0),
            })

    context    = "\n\n---\n\n".join(context_parts)
    augmented  = (
        f"Here are the most relevant entries from my Second Brain:\n\n"
        f"---\n{context}\n---\n\n"
        f"My question: {user_message}"
    )

    # ── Emit sources before the text stream ───────────────────────────────
    yield _sse({"type": "sources", "sources": sources_out})

    # ── Stream LangChain response ─────────────────────────────────────────
    try:
        model = _llm(max_tokens=1200)
        async for chunk in model.astream([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=augmented),
        ]):
            if chunk.content:
                yield _sse({"type": "text", "text": chunk.content})

        yield _sse({"type": "done"})

    except Exception as exc:
        logger.exception("stream_chat error")
        yield _sse({"type": "error", "text": str(exc)})


async def stream_review(entries: list) -> AsyncGenerator[str, None]:
    """
    Generate a structured weekly life review and stream it as SSE events.
    Same event types as stream_chat (minus "sources").
    """
    if not entries:
        yield _sse({"type": "error", "text": "No entries found for the past 7 days."})
        return

    # ── Format entries for the prompt ─────────────────────────────────────
    formatted = []
    for e in entries:
        date    = e["created_at"][:10]
        src     = e["source_type"]
        tags    = ", ".join(e.get("tags", []))
        tag_str = f" | {tags}" if tags else ""
        formatted.append(f"[{date} | {src}{tag_str}]\n{e['content']}")

    entries_block = "\n\n---\n\n".join(formatted)

    prompt = f"""\
Here are all of my entries from the past week:

{entries_block}

Please generate my Weekly Life Review with exactly these sections, in order:

## 🔁 Recurring Themes
What kept coming up? Name the specific entries and dates that show each theme.

## ⚠️ Blind Spots
Things I mentioned once and seem to have dropped. What might I be avoiding or letting slip away?

## 🎯 Unfinished Loops
Tasks, decisions, or intentions I mentioned but left unresolved. Be specific — name them.

## 💡 Patterns Worth Noticing
Emotional or behavioural patterns you see across these entries. What story do they tell about me right now?

## 📌 One Honest Reflection
One direct, slightly uncomfortable observation that I genuinely need to hear. Do not soften it.

Rules: Be specific. Reference actual dates and entry content. Absolutely no generic life advice.\
"""

    # ── Stream LangChain response ─────────────────────────────────────────
    try:
        model = _llm(max_tokens=2000)
        async for chunk in model.astream([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]):
            if chunk.content:
                yield _sse({"type": "text", "text": chunk.content})

        yield _sse({"type": "done"})

    except Exception as exc:
        logger.exception("stream_review error")
        yield _sse({"type": "error", "text": str(exc)})
