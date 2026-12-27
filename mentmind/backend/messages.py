"""
Direct Mentor-Mentee Messaging (scoped to accepted mentorship connections)
GET  /messages/threads                 - list accepted connection threads with unread counts
GET  /messages/threads/{connection_id} - fetch messages in a thread & mark incoming as read
POST /messages/threads/{connection_id} - send a message in an accepted connection thread
GET  /messages/unread-count            - total unread direct messages for current user
"""
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Integer, Text, func
from sqlalchemy.orm import Session, relationship

from database import Base, get_db
from dependencies import get_current_user
from mentors import MentorshipRequest
from models import MentorProfile, User

router = APIRouter(prefix="/messages", tags=["Direct Messages"])


# ─────────────────────────────────────────────────────────────────────────────
#  DB Model
# ─────────────────────────────────────────────────────────────────────────────

class DirectMessage(Base):
    __tablename__ = "direct_messages"

    id            = Column(Integer, primary_key=True, index=True)
    connection_id = Column(Integer, ForeignKey("mentorship_requests.id"), nullable=False, index=True)
    sender_id     = Column(Integer, ForeignKey("users.id"), nullable=False)
    recipient_id  = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    content       = Column(Text, nullable=False)
    is_read       = Column(Boolean, nullable=False, default=False)
    created_at    = Column(DateTime(timezone=True), server_default=func.now())

    sender    = relationship("User", foreign_keys=[sender_id])
    recipient = relationship("User", foreign_keys=[recipient_id])


# ─────────────────────────────────────────────────────────────────────────────
#  Schemas
# ─────────────────────────────────────────────────────────────────────────────

class DirectMessageOut(BaseModel):
    id: int
    connection_id: int
    sender_id: int
    sender_name: str
    recipient_id: int
    content: str
    is_read: bool
    is_mine: bool
    created_at: Optional[datetime]


class ThreadSummaryOut(BaseModel):
    connection_id: int
    mentor_id: int
    counterpart_user_id: int
    counterpart_name: str
    counterpart_role: str
    last_message: Optional[str] = None
    last_message_at: Optional[datetime] = None
    unread_count: int = 0


class SendMessageRequest(BaseModel):
    content: str = Field(min_length=1, max_length=2000)


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_authorized_connection(
    db: Session,
    connection_id: int,
    current_user: User,
) -> tuple[MentorshipRequest, int]:
    """Return (connection, counterpart_user_id) or raise 404/403."""
    conn = db.query(MentorshipRequest).filter(MentorshipRequest.id == connection_id).first()
    if not conn:
        raise HTTPException(status_code=404, detail="Mentorship connection not found")

    if conn.status != "accepted":
        raise HTTPException(
            status_code=403,
            detail="Messaging is only available after the mentorship request is accepted",
        )

    mentor_user_id = conn.mentor.user_id if conn.mentor else None
    if current_user.id == conn.mentee_user_id and mentor_user_id is not None:
        return conn, mentor_user_id
    if mentor_user_id is not None and current_user.id == mentor_user_id:
        return conn, conn.mentee_user_id

    raise HTTPException(status_code=403, detail="Not authorized to access this conversation")


def _serialize_message(m: DirectMessage, viewer_id: int) -> DirectMessageOut:
    return DirectMessageOut(
        id=m.id,
        connection_id=m.connection_id,
        sender_id=m.sender_id,
        sender_name=m.sender.full_name if m.sender else "User",
        recipient_id=m.recipient_id,
        content=m.content,
        is_read=bool(m.is_read),
        is_mine=m.sender_id == viewer_id,
        created_at=m.created_at,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/unread-count")
def unread_count(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    count = db.query(func.count(DirectMessage.id)).filter(
        DirectMessage.recipient_id == current_user.id,
        DirectMessage.is_read == False,
    ).scalar() or 0
    return {"unread_count": int(count)}


@router.get("/threads", response_model=list[ThreadSummaryOut])
def list_threads(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List all accepted mentor-mentee threads for the current user."""
    mentor_profile = db.query(MentorProfile).filter(
        MentorProfile.user_id == current_user.id
    ).first()

    q = db.query(MentorshipRequest).filter(MentorshipRequest.status == "accepted")
    if mentor_profile:
        q = q.filter(
            (MentorshipRequest.mentee_user_id == current_user.id)
            | (MentorshipRequest.mentor_id == mentor_profile.id)
        )
    else:
        q = q.filter(MentorshipRequest.mentee_user_id == current_user.id)

    connections = q.all()
    threads: list[ThreadSummaryOut] = []

    for conn in connections:
        mentor_user = conn.mentor.user if conn.mentor else None
        mentee_user = conn.mentee_user
        if not mentor_user or not mentee_user:
            continue

        if current_user.id == conn.mentee_user_id:
            counterpart = mentor_user
            counterpart_role = "Mentor"
        else:
            counterpart = mentee_user
            counterpart_role = "Mentee"

        last_msg = (
            db.query(DirectMessage)
            .filter(DirectMessage.connection_id == conn.id)
            .order_by(DirectMessage.created_at.desc(), DirectMessage.id.desc())
            .first()
        )
        unread = db.query(func.count(DirectMessage.id)).filter(
            DirectMessage.connection_id == conn.id,
            DirectMessage.recipient_id == current_user.id,
            DirectMessage.is_read == False,
        ).scalar() or 0

        threads.append(
            ThreadSummaryOut(
                connection_id=conn.id,
                mentor_id=conn.mentor_id,
                counterpart_user_id=counterpart.id,
                counterpart_name=counterpart.full_name,
                counterpart_role=counterpart_role,
                last_message=last_msg.content if last_msg else None,
                last_message_at=last_msg.created_at if last_msg else (conn.updated_at or conn.created_at),
                unread_count=int(unread),
            )
        )

    threads.sort(
        key=lambda t: t.last_message_at.timestamp() if t.last_message_at else 0.0,
        reverse=True,
    )
    return threads


@router.get("/threads/{connection_id}", response_model=list[DirectMessageOut])
def get_thread_messages(
    connection_id: int,
    limit: int = Query(100, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Fetch messages in an accepted mentorship thread and mark incoming messages read."""
    _get_authorized_connection(db, connection_id, current_user)

    db.query(DirectMessage).filter(
        DirectMessage.connection_id == connection_id,
        DirectMessage.recipient_id == current_user.id,
        DirectMessage.is_read == False,
    ).update({"is_read": True}, synchronize_session=False)
    db.commit()

    rows = (
        db.query(DirectMessage)
        .filter(DirectMessage.connection_id == connection_id)
        .order_by(DirectMessage.created_at.asc(), DirectMessage.id.asc())
        .limit(limit)
        .all()
    )
    return [_serialize_message(m, current_user.id) for m in rows]


@router.post("/threads/{connection_id}", response_model=DirectMessageOut, status_code=status.HTTP_201_CREATED)
def send_message(
    connection_id: int,
    payload: SendMessageRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Send a direct message inside an accepted mentorship thread."""
    _, recipient_id = _get_authorized_connection(db, connection_id, current_user)
    text = payload.content.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    msg = DirectMessage(
        connection_id=connection_id,
        sender_id=current_user.id,
        recipient_id=recipient_id,
        content=text,
        is_read=False,
    )
    db.add(msg)
    db.commit()
    db.refresh(msg)
    return _serialize_message(msg, current_user.id)
