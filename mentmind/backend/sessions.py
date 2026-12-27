"""
1-on-1 Mentorship Sessions & Post-Session Reviews
POST  /sessions                        - mentee books a session with an accepted mentor
GET   /sessions/me                     - list my sessions (as mentee or mentor)
PATCH /sessions/{session_id}           - confirm, complete, cancel, or attach meeting link
POST  /sessions/{session_id}/review    - mentee rates a completed session (1-5)
GET   /sessions/mentor/{mentor_id}/reviews - list reviews for a mentor
"""
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Session, relationship

from database import Base, get_db
from dependencies import get_current_user
from mentors import MentorshipRequest
from models import MenteeProfile, MentorProfile, User

router = APIRouter(prefix="/sessions", tags=["Mentorship Sessions"])

VALID_CHANNELS = {"google_meet", "jitsi", "zoom", "whatsapp", "other"}
VALID_SESSION_STATUSES = {"requested", "confirmed", "completed", "cancelled"}


# ─────────────────────────────────────────────────────────────────────────────
#  DB Models
# ─────────────────────────────────────────────────────────────────────────────

class MentorshipSession(Base):
    __tablename__ = "mentorship_sessions"

    id               = Column(Integer, primary_key=True, index=True)
    request_id       = Column(Integer, ForeignKey("mentorship_requests.id"), nullable=True)
    mentee_user_id   = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    mentor_id        = Column(Integer, ForeignKey("mentor_profiles.id"), nullable=False, index=True)
    topic            = Column(String(255), nullable=False)
    notes            = Column(Text, nullable=True)
    scheduled_at     = Column(DateTime(timezone=True), nullable=False)
    duration_minutes = Column(Integer, nullable=False, default=45)
    meeting_channel  = Column(String(50), nullable=False, default="google_meet")
    meeting_link     = Column(String(500), nullable=True)
    status           = Column(String(20), nullable=False, default="requested", index=True)
    mentor_notes     = Column(Text, nullable=True)
    created_at       = Column(DateTime(timezone=True), server_default=func.now())
    updated_at       = Column(DateTime(timezone=True), onupdate=func.now())

    mentee_user = relationship("User", foreign_keys=[mentee_user_id])
    mentor      = relationship("MentorProfile", foreign_keys=[mentor_id])
    review      = relationship("MentorReview", back_populates="session", uselist=False)


class MentorReview(Base):
    __tablename__ = "mentor_reviews"

    id             = Column(Integer, primary_key=True, index=True)
    session_id     = Column(Integer, ForeignKey("mentorship_sessions.id"), unique=True, nullable=False)
    mentor_id      = Column(Integer, ForeignKey("mentor_profiles.id"), nullable=False, index=True)
    mentee_user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    rating         = Column(Integer, nullable=False)
    feedback       = Column(Text, nullable=True)
    created_at     = Column(DateTime(timezone=True), server_default=func.now())

    session     = relationship("MentorshipSession", back_populates="review")
    mentee_user = relationship("User", foreign_keys=[mentee_user_id])
    mentor      = relationship("MentorProfile", foreign_keys=[mentor_id])


# ─────────────────────────────────────────────────────────────────────────────
#  Schemas
# ─────────────────────────────────────────────────────────────────────────────

class ReviewOut(BaseModel):
    id: int
    session_id: int
    mentor_id: int
    mentee_user_id: int
    mentee_name: str
    rating: int
    feedback: Optional[str]
    created_at: Optional[datetime]


class SessionOut(BaseModel):
    id: int
    request_id: Optional[int]
    mentee_user_id: int
    mentee_name: str
    mentor_id: int
    mentor_name: str
    topic: str
    notes: Optional[str]
    scheduled_at: datetime
    duration_minutes: int
    meeting_channel: str
    meeting_link: Optional[str]
    status: str
    mentor_notes: Optional[str]
    viewer_role: str
    has_review: bool
    review: Optional[ReviewOut] = None
    created_at: Optional[datetime]


class CreateSessionRequest(BaseModel):
    mentor_id: int
    topic: str = Field(min_length=3, max_length=255)
    notes: Optional[str] = Field(default=None, max_length=2000)
    scheduled_at: datetime
    duration_minutes: int = Field(default=45, ge=15, le=180)
    meeting_channel: str = "google_meet"

    @field_validator("meeting_channel")
    @classmethod
    def validate_channel(cls, v: str) -> str:
        val = (v or "google_meet").strip().lower()
        if val not in VALID_CHANNELS:
            raise ValueError(f"meeting_channel must be one of: {', '.join(sorted(VALID_CHANNELS))}")
        return val


class UpdateSessionRequest(BaseModel):
    status: Optional[str] = None
    meeting_channel: Optional[str] = None
    meeting_link: Optional[str] = Field(default=None, max_length=500)
    mentor_notes: Optional[str] = Field(default=None, max_length=2000)
    notes: Optional[str] = Field(default=None, max_length=2000)
    scheduled_at: Optional[datetime] = None

    @field_validator("status")
    @classmethod
    def validate_status(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        val = v.strip().lower()
        if val not in VALID_SESSION_STATUSES:
            raise ValueError(f"status must be one of: {', '.join(sorted(VALID_SESSION_STATUSES))}")
        return val

    @field_validator("meeting_channel")
    @classmethod
    def validate_channel(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        val = v.strip().lower()
        if val not in VALID_CHANNELS:
            raise ValueError(f"meeting_channel must be one of: {', '.join(sorted(VALID_CHANNELS))}")
        return val


class CreateReviewRequest(BaseModel):
    rating: int = Field(ge=1, le=5)
    feedback: Optional[str] = Field(default=None, max_length=1500)


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _serialize_review(r: MentorReview) -> ReviewOut:
    return ReviewOut(
        id=r.id,
        session_id=r.session_id,
        mentor_id=r.mentor_id,
        mentee_user_id=r.mentee_user_id,
        mentee_name=r.mentee_user.full_name if r.mentee_user else "Mentee",
        rating=r.rating,
        feedback=r.feedback,
        created_at=r.created_at,
    )


def _serialize_session(s: MentorshipSession, viewer_user_id: int) -> SessionOut:
    mentor_user_id = s.mentor.user_id if s.mentor else None
    viewer_role = "mentor" if mentor_user_id == viewer_user_id else "mentee"
    review_out = _serialize_review(s.review) if s.review else None
    return SessionOut(
        id=s.id,
        request_id=s.request_id,
        mentee_user_id=s.mentee_user_id,
        mentee_name=s.mentee_user.full_name if s.mentee_user else "Mentee",
        mentor_id=s.mentor_id,
        mentor_name=s.mentor.user.full_name if s.mentor and s.mentor.user else "Mentor",
        topic=s.topic,
        notes=s.notes,
        scheduled_at=s.scheduled_at,
        duration_minutes=s.duration_minutes,
        meeting_channel=s.meeting_channel,
        meeting_link=s.meeting_link,
        status=s.status,
        mentor_notes=s.mentor_notes,
        viewer_role=viewer_role,
        has_review=review_out is not None,
        review=review_out,
        created_at=s.created_at,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  POST /sessions
# ─────────────────────────────────────────────────────────────────────────────

@router.post("", response_model=SessionOut, status_code=status.HTTP_201_CREATED)
def book_session(
    payload: CreateSessionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Book a 1-on-1 session with a mentor you have an accepted mentorship connection with."""
    connection = db.query(MentorshipRequest).filter(
        MentorshipRequest.mentee_user_id == current_user.id,
        MentorshipRequest.mentor_id == payload.mentor_id,
        MentorshipRequest.status == "accepted",
    ).first()
    if not connection:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You can only book sessions with a mentor who has accepted your connection request",
        )

    scheduled = payload.scheduled_at
    if scheduled.tzinfo is None:
        scheduled = scheduled.replace(tzinfo=timezone.utc)

    session_row = MentorshipSession(
        request_id=connection.id,
        mentee_user_id=current_user.id,
        mentor_id=payload.mentor_id,
        topic=payload.topic.strip(),
        notes=(payload.notes or "").strip() or None,
        scheduled_at=scheduled,
        duration_minutes=payload.duration_minutes,
        meeting_channel=payload.meeting_channel,
        status="requested",
    )
    db.add(session_row)
    db.commit()
    db.refresh(session_row)
    return _serialize_session(session_row, current_user.id)


# ─────────────────────────────────────────────────────────────────────────────
#  GET /sessions/me
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/me", response_model=list[SessionOut])
def my_sessions(
    status_filter: Optional[str] = Query(None, alias="status"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List all sessions where the current user is the mentee or mentor."""
    mentor_profile = db.query(MentorProfile).filter(
        MentorProfile.user_id == current_user.id
    ).first()

    q = db.query(MentorshipSession)
    if mentor_profile:
        q = q.filter(
            (MentorshipSession.mentee_user_id == current_user.id)
            | (MentorshipSession.mentor_id == mentor_profile.id)
        )
    else:
        q = q.filter(MentorshipSession.mentee_user_id == current_user.id)

    if status_filter and status_filter.strip().lower() != "all":
        norm = status_filter.strip().lower()
        if norm not in VALID_SESSION_STATUSES:
            raise HTTPException(status_code=400, detail="Invalid session status filter")
        q = q.filter(MentorshipSession.status == norm)

    rows = q.order_by(MentorshipSession.scheduled_at.desc()).all()
    return [_serialize_session(s, current_user.id) for s in rows]


# ─────────────────────────────────────────────────────────────────────────────
#  PATCH /sessions/{session_id}
# ─────────────────────────────────────────────────────────────────────────────

@router.patch("/{session_id}", response_model=SessionOut)
def update_session(
    session_id: int,
    payload: UpdateSessionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Confirm, complete, cancel, or add meeting link/notes to a session."""
    session_row = db.query(MentorshipSession).filter(
        MentorshipSession.id == session_id
    ).first()
    if not session_row:
        raise HTTPException(status_code=404, detail="Session not found")

    is_mentee = session_row.mentee_user_id == current_user.id
    is_mentor = session_row.mentor is not None and session_row.mentor.user_id == current_user.id
    is_admin = (current_user.role or "").lower() == "admin"

    if not (is_mentee or is_mentor or is_admin):
        raise HTTPException(status_code=403, detail="Not authorized to update this session")

    was_completed = session_row.status == "completed"

    if payload.status is not None:
        next_status = payload.status
        if is_mentee and not (is_mentor or is_admin):
            if next_status != "cancelled":
                raise HTTPException(
                    status_code=403,
                    detail="Only the mentor can confirm or mark a session completed",
                )
            if was_completed:
                raise HTTPException(
                    status_code=400,
                    detail="Completed sessions cannot be cancelled",
                )
        session_row.status = next_status

    if is_mentor or is_admin:
        if payload.meeting_link is not None:
            session_row.meeting_link = payload.meeting_link.strip() or None
        if payload.meeting_channel is not None:
            session_row.meeting_channel = payload.meeting_channel
        if payload.mentor_notes is not None:
            session_row.mentor_notes = payload.mentor_notes.strip() or None
        if payload.scheduled_at is not None:
            sched = payload.scheduled_at
            session_row.scheduled_at = sched.replace(tzinfo=timezone.utc) if sched.tzinfo is None else sched

    if is_mentee and payload.notes is not None:
        session_row.notes = payload.notes.strip() or None

    # Award real stats once when transitioning into completed
    if session_row.status == "completed" and not was_completed:
        if session_row.mentor is not None:
            session_row.mentor.total_sessions = (session_row.mentor.total_sessions or 0) + 1
        mentee_profile = db.query(MenteeProfile).filter(
            MenteeProfile.user_id == session_row.mentee_user_id
        ).first()
        if mentee_profile is not None:
            added_hours = round((session_row.duration_minutes or 45) / 60.0, 2)
            mentee_profile.learning_hours = round(float(mentee_profile.learning_hours or 0) + added_hours, 2)
            mentee_profile.completed_tasks = (mentee_profile.completed_tasks or 0) + 1
            mentee_profile.total_points = (mentee_profile.total_points or 0) + 50

    db.commit()
    db.refresh(session_row)
    return _serialize_session(session_row, current_user.id)


# ─────────────────────────────────────────────────────────────────────────────
#  POST /sessions/{session_id}/review
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/{session_id}/review", response_model=ReviewOut, status_code=status.HTTP_201_CREATED)
def review_session(
    session_id: int,
    payload: CreateReviewRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Submit a 1-5 rating and feedback for a completed session; updates mentor average rating."""
    session_row = db.query(MentorshipSession).filter(
        MentorshipSession.id == session_id
    ).first()
    if not session_row:
        raise HTTPException(status_code=404, detail="Session not found")

    if session_row.mentee_user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Only the mentee who attended this session can review it")

    if session_row.status != "completed":
        raise HTTPException(status_code=400, detail="You can only review a completed session")

    existing = db.query(MentorReview).filter(MentorReview.session_id == session_id).first()
    if existing:
        raise HTTPException(status_code=400, detail="You have already reviewed this session")

    review = MentorReview(
        session_id=session_row.id,
        mentor_id=session_row.mentor_id,
        mentee_user_id=current_user.id,
        rating=payload.rating,
        feedback=(payload.feedback or "").strip() or None,
    )
    db.add(review)
    db.flush()

    # Recompute mentor's real average rating
    avg_rating = db.query(func.avg(MentorReview.rating)).filter(
        MentorReview.mentor_id == session_row.mentor_id
    ).scalar()
    if session_row.mentor is not None and avg_rating is not None:
        session_row.mentor.rating = round(float(avg_rating), 2)

    db.commit()
    db.refresh(review)
    return _serialize_review(review)


# ─────────────────────────────────────────────────────────────────────────────
#  GET /sessions/mentor/{mentor_id}/reviews
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/mentor/{mentor_id}/reviews")
def mentor_reviews(
    mentor_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return reviews and summary rating for a mentor."""
    mentor = db.query(MentorProfile).filter(MentorProfile.id == mentor_id).first()
    if not mentor:
        raise HTTPException(status_code=404, detail="Mentor not found")

    rows = (
        db.query(MentorReview)
        .filter(MentorReview.mentor_id == mentor_id)
        .order_by(MentorReview.created_at.desc())
        .all()
    )
    return {
        "mentor_id": mentor_id,
        "average_rating": float(mentor.rating or 0),
        "total_reviews": len(rows),
        "reviews": [_serialize_review(r) for r in rows],
    }
