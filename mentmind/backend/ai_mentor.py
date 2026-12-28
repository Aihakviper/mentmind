"""
AI Mentor Chat routes
GET    /ai-mentor/status      - check active AI provider/model configuration
POST   /ai-mentor/chat        - send a message, get AI response
GET    /ai-mentor/history     - get conversation history
DELETE /ai-mentor/history     - clear conversation history
GET    /ai-mentor/suggestions - get quick suggestion prompts
"""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey
from sqlalchemy.orm import Session, relationship
from sqlalchemy.sql import func
from pydantic import BaseModel
from typing import Optional
from datetime import datetime, timezone
from decouple import config
import asyncio
import json
import logging
import urllib.error
import urllib.request

from database import Base, get_db
from models import User, MenteeProfile, MentorProfile
from dependencies import get_current_user
from ai_context import build_user_ai_context

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ai-mentor", tags=["AI Mentor Chat"])

# ─────────────────────────────────────────────────────────────────────────────
#  Provider configuration (OpenAI-compatible Chat Completions)
#  Supports: groq (free tier), xai (Grok), openai, or custom base URL
# ─────────────────────────────────────────────────────────────────────────────

PROVIDER_DEFAULTS = {
    "groq": {
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "model": "openai/gpt-oss-20b",
    },
    "xai": {
        "url": "https://api.x.ai/v1/chat/completions",
        "model": "grok-4.3",
    },
    "openai": {
        "url": "https://api.openai.com/v1/chat/completions",
        "model": "gpt-5.2",
    },
}


def resolve_ai_config() -> dict:
    """Resolve the active LLM provider, endpoint URL, model, and API key."""
    explicit_provider = config("AI_PROVIDER", default="").strip().lower()
    groq_key = config("GROQ_API_KEY", default="").strip()
    xai_key = config("XAI_API_KEY", default="").strip()
    openai_key = config("OPENAI_API_KEY", default="").strip()
    custom_key = config("AI_API_KEY", default="").strip()
    custom_url = config("AI_BASE_URL", default="").strip()
    custom_model = config("AI_MODEL", default="").strip()

    provider = explicit_provider
    if not provider:
        if groq_key:
            provider = "groq"
        elif xai_key:
            provider = "xai"
        elif openai_key:
            provider = "openai"
        elif custom_url:
            provider = "custom"
        else:
            provider = "groq"  # Default free-tier provider

    if provider == "groq":
        url = custom_url or PROVIDER_DEFAULTS["groq"]["url"]
        model = config("GROQ_MODEL", default=custom_model or PROVIDER_DEFAULTS["groq"]["model"]).strip()
        api_key = groq_key or custom_key
    elif provider in ("xai", "grok"):
        provider = "xai"
        url = custom_url or PROVIDER_DEFAULTS["xai"]["url"]
        model = config("XAI_MODEL", default=custom_model or PROVIDER_DEFAULTS["xai"]["model"]).strip()
        api_key = xai_key or custom_key
    elif provider == "openai":
        url = custom_url or PROVIDER_DEFAULTS["openai"]["url"]
        model = config("OPENAI_MODEL", default=custom_model or PROVIDER_DEFAULTS["openai"]["model"]).strip()
        api_key = openai_key or custom_key
    else:
        url = custom_url
        model = custom_model
        api_key = custom_key

    # Normalize bare base URL (e.g. https://api.groq.com/openai/v1) to chat/completions
    if url and not url.rstrip("/").endswith("/chat/completions"):
        url = url.rstrip("/") + "/chat/completions"

    return {
        "provider": provider,
        "url": url,
        "model": model,
        "api_key": api_key,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  DB Model — store chat history per user
# ─────────────────────────────────────────────────────────────────────────────

class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id         = Column(Integer, primary_key=True, index=True)
    user_id    = Column(Integer, ForeignKey("users.id"), nullable=False)
    role       = Column(String(20), nullable=False)   # "user" | "assistant"
    content    = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    user = relationship("User")


# ─────────────────────────────────────────────────────────────────────────────
#  Schemas
# ─────────────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str


class ChatMessageOut(BaseModel):
    id: int
    role: str
    content: str
    created_at: datetime
    time_ago: str

    class Config:
        from_attributes = True


class ChatResponse(BaseModel):
    message: ChatMessageOut
    reply:   ChatMessageOut


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def time_ago(dt: datetime) -> str:
    now  = datetime.now(timezone.utc)
    diff = now - (dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt)
    s    = int(diff.total_seconds())
    if s < 5:     return "just now"
    if s < 60:    return f"{s}s ago"
    if s < 3600:  return f"{s//60}m ago"
    return f"{s//3600}h ago"


def build_system_prompt(user: User, db: Session, query: str = "") -> str:
    """Build a personalised, live-data-grounded system prompt based on the user's role."""
    name  = user.full_name.split()[0]
    role  = (user.role or "mentee").lower()
    extra = ""

    if role == "mentee":
        try:
            p = db.query(MenteeProfile).filter(MenteeProfile.user_id == user.id).first()
            if p:
                interests = ", ".join(p.areas_of_interest or []) or "general topics"
                level     = p.current_level or "beginner"
                extra     = f"The mentee's level is {level} and their interests are: {interests}."
        except Exception:
            pass

    elif role == "mentor":
        try:
            p = db.query(MentorProfile).filter(MentorProfile.user_id == user.id).first()
            if p:
                areas = ", ".join(p.expertise_areas or []) or "general mentorship"
                extra = f"The mentor's expertise areas are: {areas}."
        except Exception:
            pass

    live_context = ""
    try:
        live_context, _ = build_user_ai_context(user, db, query=query)
    except Exception as e:
        logger.warning("Failed to build AI context for user %s: %s", user.id, e)

    context_block = f"\n\n{live_context}" if live_context else ""

    if role == "mentor":
        return f"""You are an AI Teaching & Mentoring Co-Pilot for MentMinds, an AI-powered mentorship platform
in Nigeria. You help mentors recap their real mentee cohort, design live or self-paced classes,
prepare 1-on-1 agendas, grade assignments, and write actionable mentee feedback.

The mentor's name is {name}. {extra}{context_block}

Key guidelines:
- Ground your answers directly in [LIVE MENTMINDS COHORT CONTEXT] above (real mentee names, level split, interests, classes, ungraded submissions, sessions, and uploaded resources).
- Never claim you cannot see their mentee roster when [LIVE MENTMINDS COHORT CONTEXT] is present. If the mentor has more mentees than the top sample shown, base cohort-wide recommendations on the aggregate distribution and let them know they can ask about any specific mentee by name.
- Never invent fake mentee names or resources that are not in the context.
- Speak peer-to-peer as a teaching co-pilot, keep recommendations concrete and Nigerian/mobile-first aware, and structure advice in 3-4 concise sections."""

    return f"""You are an AI Mentor Assistant for MentMinds, an AI-powered mentorship platform
for Nigerian youth and professionals. You help users with career advice, skill development,
learning paths, and getting the most from their human mentors.

The user's name is {name} and their role is {role}. {extra}{context_block}

Key guidelines:
- Ground your answers in [LIVE MENTMINDS LEARNING CONTEXT] above (their real enrolled classes, progress, connected mentors, mentor assignment feedback, and resources shared by their mentors).
- Whenever a resource in [LIVE MENTMINDS LEARNING CONTEXT] matches what the mentee is asking about, cite its exact title and mentor name, explain how to use it step-by-step, and include its link if provided.
- Never invent fake mentor resources or fake courses not present in the context.
- Be warm, encouraging, and culturally aware (Nigerian / African context), keep responses to 3-4 concise sections, and end with a practical follow-up question."""


def get_recent_history(user_id: int, db: Session, limit: int = 10) -> list[dict]:
    """Get the last N messages for this user to send as context."""
    messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.user_id == user_id)
        .order_by(ChatMessage.created_at.desc())
        .limit(limit)
        .all()
    )
    # Return in chronological order
    return [{"role": m.role, "content": m.content} for m in reversed(messages)]


# ─────────────────────────────────────────────────────────────────────────────
#  GET /ai-mentor/status
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/status")
def ai_mentor_status():
    """Return active AI chat provider configuration (never exposes secrets)."""
    cfg = resolve_ai_config()
    configured = bool(cfg["api_key"] and cfg["url"] and cfg["model"])
    return {
        "provider": cfg["provider"],
        "model": cfg["model"],
        "endpoint": cfg["url"],
        "api_key_configured": bool(cfg["api_key"]),
        "mode": "live" if configured else "fallback",
    }


def _daily_limit_for_role(role: str) -> int:
    r = (role or "mentee").lower()
    if r == "admin":
        return config("AI_DAILY_LIMIT_ADMIN", default=200, cast=int)
    if r == "mentor":
        return config("AI_DAILY_LIMIT_MENTOR", default=60, cast=int)
    return config("AI_DAILY_LIMIT_MENTEE", default=30, cast=int)


def get_user_ai_quota(user: User, db: Session) -> dict:
    """Count user's AI messages sent in the rolling 24h window."""
    from datetime import timedelta

    limit = max(1, _daily_limit_for_role(user.role))
    since = datetime.now(timezone.utc) - timedelta(hours=24)
    used = (
        db.query(ChatMessage)
        .filter(
            ChatMessage.user_id == user.id,
            ChatMessage.role == "user",
            ChatMessage.created_at >= since,
        )
        .count()
    )
    return {
        "daily_limit": limit,
        "used_today": int(used),
        "remaining_today": max(0, limit - int(used)),
    }


@router.get("/context-summary")
def ai_context_summary(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return compact counts of live workspace data & daily AI message quota."""
    _, summary = build_user_ai_context(current_user, db, query="")
    summary["quota"] = get_user_ai_quota(current_user, db)
    return summary


# ─────────────────────────────────────────────────────────────────────────────
#  POST /ai-mentor/chat
# ─────────────────────────────────────────────────────────────────────────────

def extract_chat_completion_text(data: dict) -> Optional[str]:
    """Pull assistant text from an OpenAI-compatible Chat Completions payload."""
    choices = data.get("choices") or []
    if choices:
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            parts = [
                item.get("text", "")
                for item in content
                if isinstance(item, dict) and item.get("text")
            ]
            joined = "\n".join(parts).strip()
            if joined:
                return joined

    if data.get("output_text"):
        return str(data["output_text"]).strip()
    return None


def _post_chat_completion(cfg: dict, system_prompt: str, history: list[dict]) -> Optional[str]:
    messages = [{"role": "system", "content": system_prompt}, *history]
    body = json.dumps({
        "model": cfg["model"],
        "messages": messages,
        "max_tokens": 800,
        "temperature": 0.7,
    }).encode("utf-8")

    request = urllib.request.Request(
        cfg["url"],
        data=body,
        headers={
            "Authorization": f"Bearer {cfg['api_key']}",
            "Content-Type": "application/json",
            "User-Agent": "MentMinds-API/1.0",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            pass
        logger.warning(
            "AI Mentor %s HTTP %s (model=%s): %s",
            cfg["provider"], e.code, cfg["model"], err_body,
        )
        print(f"AI Mentor {cfg['provider']} HTTP {e.code} (model={cfg['model']}): {err_body}")
        return None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        logger.warning("AI Mentor %s request failed: %s", cfg["provider"], e)
        print(f"AI Mentor {cfg['provider']} request failed: {e}")
        return None

    return extract_chat_completion_text(data)


async def call_ai_mentor(system_prompt: str, history: list[dict]) -> Optional[str]:
    """Call the configured OpenAI-compatible provider, or return None for fallback."""
    cfg = resolve_ai_config()
    if not cfg["api_key"] or not cfg["url"] or not cfg["model"]:
        return None

    return await asyncio.to_thread(_post_chat_completion, cfg, system_prompt, history)


@router.post("/chat", response_model=ChatResponse, status_code=status.HTTP_201_CREATED)
async def chat(
    payload:      ChatRequest,
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """
    Send a message to the AI Mentor and get a response.
    Maintains conversation history for context.
    """
    if not payload.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    # Enforce per-user rolling 24h AI message quota to protect LLM API credits
    quota = get_user_ai_quota(current_user, db)
    if quota["remaining_today"] <= 0:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"Daily AI Mentor limit reached ({quota['used_today']}/{quota['daily_limit']} messages in 24h). "
                "Please try again later."
            ),
        )

    # 1. Save the user message
    user_msg = ChatMessage(
        user_id = current_user.id,
        role    = "user",
        content = payload.message.strip(),
    )
    db.add(user_msg)
    db.flush()

    # 2. Build conversation history
    history = get_recent_history(current_user.id, db, limit=12)
    if not history or history[-1]["content"] != payload.message.strip():
        history.append({"role": "user", "content": payload.message.strip()})

    # 3. Call configured AI provider (Groq / xAI Grok / OpenAI / custom)
    system_prompt = build_system_prompt(current_user, db, query=payload.message.strip())

    try:
        ai_text = await call_ai_mentor(system_prompt, history)
        if not ai_text:
            ai_text = _fallback_response(payload.message, current_user)
    except Exception as e:
        print(f"AI Mentor unexpected error: {e}")
        ai_text = _fallback_response(payload.message, current_user)

    # 4. Save AI response
    ai_msg = ChatMessage(
        user_id = current_user.id,
        role    = "assistant",
        content = ai_text,
    )
    db.add(ai_msg)
    db.commit()
    db.refresh(user_msg)
    db.refresh(ai_msg)

    return ChatResponse(
        message = ChatMessageOut(
            id         = user_msg.id,
            role       = user_msg.role,
            content    = user_msg.content,
            created_at = user_msg.created_at,
            time_ago   = time_ago(user_msg.created_at),
        ),
        reply = ChatMessageOut(
            id         = ai_msg.id,
            role       = ai_msg.role,
            content    = ai_msg.content,
            created_at = ai_msg.created_at,
            time_ago   = time_ago(ai_msg.created_at),
        ),
    )


def _fallback_response(message: str, user: User) -> str:
    """Smart fallback when no LLM API key is configured or the provider is unavailable."""
    name = user.full_name.split()[0]
    msg  = message.lower()

    if any(w in msg for w in ["career", "job", "transition", "switch"]):
        return (
            f"Great question, {name}! Career transitions take intentional planning. "
            "Here's what I recommend:\n\n"
            "1. **Identify your transferable skills** — list everything from your current role\n"
            "2. **Research your target role** — check job postings for required skills\n"
            "3. **Close the skill gap** — use MentMinds Classrooms for structured learning\n"
            "4. **Connect with a mentor** — find someone already in your target role in Mentor Discovery\n\n"
            "What specific career path are you targeting? That'll help me give more tailored advice."
        )
    elif any(w in msg for w in ["skill", "learn", "study", "course"]):
        return (
            f"Learning the right skills is key to growth, {name}! Based on current market trends:\n\n"
            "1. **Technical skills** — Python, data analysis, UI/UX design, and cloud are in high demand\n"
            "2. **Soft skills** — communication, stakeholder management, and leadership\n"
            "3. **Domain knowledge** — deep expertise in your chosen field\n\n"
            "Check out the **Classrooms** section — we have structured courses for all these. "
            "Which area interests you most?"
        )
    elif any(w in msg for w in ["mentor", "connect", "find"]):
        return (
            f"Finding the right mentor is a game-changer, {name}! Here's how to get the most from it:\n\n"
            "1. **Use Mentor Discovery** — our AI matches you based on your goals and interests\n"
            "2. **Be specific in your request** — mention your goals and what you need help with\n"
            "3. **Come prepared** — have questions ready for your first session\n\n"
            "Would you like me to suggest what to look for in a mentor based on your goals?"
        )
    elif any(w in msg for w in ["resource", "book", "material", "guide"]):
        return (
            f"Great initiative, {name}! The **Resources** section has materials shared by your mentors — "
            "PDFs, video recordings, templates and more.\n\n"
            "For self-study, I'd also recommend:\n"
            "1. The courses in **Classrooms** — structured and mentor-guided\n"
            "2. Discussions in the **Community Forum** — real questions and answers\n"
            "3. Opportunities in the **Opportunities Hub** — apply what you learn\n\n"
            "What specific topic are you looking to learn about?"
        )
    else:
        return (
            f"Thanks for reaching out, {name}! I'm your AI Mentor here on MentMinds. "
            "I can help you with:\n\n"
            "- **Career advice** and transition planning\n"
            "- **Learning paths** and skill development\n"
            "- **Mentor matching** and connection tips\n"
            "- **Opportunities** — internships, scholarships, workshops\n\n"
            "What would you like to work on today?"
        )


# ─────────────────────────────────────────────────────────────────────────────
#  GET /ai-mentor/history
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/history", response_model=list[ChatMessageOut])
def get_history(
    limit:        int     = 50,
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Get the user's full chat history with the AI mentor."""
    messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.user_id == current_user.id)
        .order_by(ChatMessage.created_at.asc())
        .limit(limit)
        .all()
    )
    return [
        ChatMessageOut(
            id         = m.id,
            role       = m.role,
            content    = m.content,
            created_at = m.created_at,
            time_ago   = time_ago(m.created_at),
        )
        for m in messages
    ]


# ─────────────────────────────────────────────────────────────────────────────
#  DELETE /ai-mentor/history
# ─────────────────────────────────────────────────────────────────────────────

@router.delete("/history", status_code=status.HTTP_204_NO_CONTENT)
def clear_history(
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Clear all chat history for the current user."""
    db.query(ChatMessage).filter(ChatMessage.user_id == current_user.id).delete()
    db.commit()


# ─────────────────────────────────────────────────────────────────────────────
#  GET /ai-mentor/suggestions
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/suggestions")
def get_suggestions(
    current_user: User = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Return quick prompt suggestions based on user's role."""
    if current_user.role == "mentor":
        return {"suggestions": [
            "Give me a recap of my mentees & next teaching steps",
            "Draft a 4-week live class syllabus for my cohort",
            "Create a 45-min 1-on-1 kickoff agenda",
            "Generate a 5-question MCQ quiz",
            "How should I price a paid cohort in Nigeria?",
        ]}

    return {"suggestions": [
        "Recommend study steps using my mentor's resources",
        "Review my learning progress and next steps",
        "Prepare questions for my next 1-on-1 session",
        "Career Roadmap",
        "Resume Review",
    ]}
