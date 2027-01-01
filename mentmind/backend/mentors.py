"""
Mentor Discovery routes
GET   /mentors                          - browse & search with filters
GET   /mentors/recommended              - top AI matches for current mentee
GET   /mentors/connections/me           - list my sent/received mentorship requests
PATCH /mentors/connections/{request_id} - mentor accepts or declines a request
POST  /mentors/{mentor_id}/connect      - send a connection request to a mentor
GET   /mentors/{mentor_id}              - single mentor detail
"""
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, Query, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Session, relationship
from sqlalchemy.sql import func

from database import Base, get_db
from models import User, MentorProfile, MenteeProfile
from dependencies import get_current_user
from ai_matching import get_match_score

router = APIRouter(prefix="/mentors", tags=["Mentor Discovery"])


# ─────────────────────────────────────────────────────────────────────────────
#  DB Model — mentorship connection requests
# ─────────────────────────────────────────────────────────────────────────────

class MentorshipRequest(Base):
    __tablename__ = "mentorship_requests"
    __table_args__ = (
        UniqueConstraint("mentee_user_id", "mentor_id", name="uq_mentee_mentor_request"),
    )

    id             = Column(Integer, primary_key=True, index=True)
    mentee_user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    mentor_id      = Column(Integer, ForeignKey("mentor_profiles.id"), nullable=False, index=True)
    message        = Column(Text, nullable=True)
    status         = Column(String(20), nullable=False, default="pending")  # pending | accepted | declined
    created_at     = Column(DateTime(timezone=True), server_default=func.now())
    updated_at     = Column(DateTime(timezone=True), onupdate=func.now())

    mentee_user = relationship("User", foreign_keys=[mentee_user_id])
    mentor      = relationship("MentorProfile", foreign_keys=[mentor_id])


class MentorRating(Base):
    """Direct 1-5 star rating from a connected or enrolled mentee to a mentor."""
    __tablename__ = "mentor_ratings"
    __table_args__ = (
        UniqueConstraint("mentor_id", "mentee_user_id", name="uq_mentor_mentee_rating"),
    )

    id             = Column(Integer, primary_key=True, index=True)
    mentor_id      = Column(Integer, ForeignKey("mentor_profiles.id"), nullable=False, index=True)
    mentee_user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    rating         = Column(Integer, nullable=False)  # 1-5
    feedback       = Column(Text, nullable=True)
    created_at     = Column(DateTime(timezone=True), server_default=func.now())
    updated_at     = Column(DateTime(timezone=True), onupdate=func.now(), server_default=func.now())

    mentor      = relationship("MentorProfile", foreign_keys=[mentor_id])
    mentee_user = relationship("User", foreign_keys=[mentee_user_id])


class MenteeRating(Base):
    """1-5 star coaching rating/feedback from a mentor to a mentee."""
    __tablename__ = "mentee_ratings"
    __table_args__ = (
        UniqueConstraint("mentor_user_id", "mentee_user_id", name="uq_mentor_rates_mentee"),
    )

    id             = Column(Integer, primary_key=True, index=True)
    mentor_user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    mentee_user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    rating         = Column(Integer, nullable=False)  # 1-5
    feedback       = Column(Text, nullable=True)
    created_at     = Column(DateTime(timezone=True), server_default=func.now())
    updated_at     = Column(DateTime(timezone=True), onupdate=func.now(), server_default=func.now())

    mentor_user = relationship("User", foreign_keys=[mentor_user_id])
    mentee_user = relationship("User", foreign_keys=[mentee_user_id])


# ─────────────────────────────────────────────────────────────────────────────
#  Schemas
# ─────────────────────────────────────────────────────────────────────────────

class MentorCard(BaseModel):
    id: int
    name: str
    position: Optional[str]
    company: Optional[str]
    bio: Optional[str]
    expertise_areas: list[str]
    years_of_experience: int
    rating: float
    total_mentees: int
    total_sessions: int
    availability: Optional[str]
    session_fee_ngn: int = 0
    match_score: int
    avatar_url: Optional[str]
    linkedin_url: Optional[str]
    verification_status: str
    connection_status: Optional[str] = None


class MentorListResponse(BaseModel):
    mentors: list[MentorCard]
    total: int


class RecommendedResponse(BaseModel):
    recommendations: list[MentorCard]
    total: int
    based_on: dict


class ConnectRequestBody(BaseModel):
    message: Optional[str] = ""


class RatingRequestBody(BaseModel):
    rating: int = Field(ge=1, le=5)
    feedback: Optional[str] = Field(default=None, max_length=2000)


class ConnectionUpdateBody(BaseModel):
    status: str  # accepted | declined


class ConnectionRequestOut(BaseModel):
    id: int
    mentee_user_id: int
    mentee_name: str
    mentor_id: int
    mentor_name: str
    message: Optional[str]
    status: str
    created_at: Optional[datetime]
    already_requested: bool = False


class MyConnectionsResponse(BaseModel):
    sent: list[ConnectionRequestOut]
    received: list[ConnectionRequestOut]


# ─────────────────────────────────────────────────────────────────────────────
#  Helper - match score
# ─────────────────────────────────────────────────────────────────────────────

def calc_score(mentee: Optional[MenteeProfile], mentor: MentorProfile) -> int:
    if mentee is not None:
        return int(round(get_match_score(mentor, mentee)))
    # Neutral fallback when a mentor/non-mentee browses mentors without a mentee profile
    rating_score = min(float(mentor.rating or 0) / 5.0, 1.0) * 60.0
    exp_score = min(float(mentor.years_of_experience or 0) / 15.0, 1.0) * 25.0
    rate = float(mentor.acceptance_rate or 0)
    if rate > 1.0:
        rate /= 100.0
    accept_score = max(0.0, min(1.0, rate)) * 15.0
    return int(round(rating_score + exp_score + accept_score))


def mentor_to_card(
    mentor: MentorProfile,
    score: int,
    connection_status: Optional[str] = None,
) -> MentorCard:
    return MentorCard(
        id                  = mentor.id,
        name                = mentor.user.full_name,
        position            = mentor.current_position,
        company             = mentor.company,
        bio                 = mentor.user.bio,
        expertise_areas     = mentor.expertise_areas or [],
        years_of_experience = mentor.years_of_experience or 0,
        rating              = float(mentor.rating or 0),
        total_mentees       = mentor.total_mentees or 0,
        total_sessions      = mentor.total_sessions or 0,
        availability        = mentor.availability,
        session_fee_ngn     = int(mentor.session_fee_ngn or 0),
        match_score         = score,
        avatar_url          = mentor.user.profile_image,
        linkedin_url        = mentor.user.linkedin_url,
        verification_status = mentor.verification_status,
        connection_status   = connection_status,
    )


def get_connection_status_map(db: Session, user_id: int) -> dict[int, str]:
    rows = db.query(MentorshipRequest).filter(
        MentorshipRequest.mentee_user_id == user_id
    ).all()
    return {r.mentor_id: r.status for r in rows}


def serialize_connection(req: MentorshipRequest, already_requested: bool = False) -> ConnectionRequestOut:
    return ConnectionRequestOut(
        id                = req.id,
        mentee_user_id    = req.mentee_user_id,
        mentee_name       = req.mentee_user.full_name if req.mentee_user else "Mentee",
        mentor_id         = req.mentor_id,
        mentor_name       = req.mentor.user.full_name if req.mentor and req.mentor.user else "Mentor",
        message           = req.message,
        status            = req.status,
        created_at        = req.created_at,
        already_requested = already_requested,
    )


def get_mentee_profile(user: User, db: Session) -> Optional[MenteeProfile]:
    if user.role == "mentee":
        return db.query(MenteeProfile).filter(MenteeProfile.user_id == user.id).first()
    return None


# ─────────────────────────────────────────────────────────────────────────────
#  GET /mentors   — browse, search, filter, sort
# ─────────────────────────────────────────────────────────────────────────────

@router.get("", response_model=MentorListResponse)
def list_mentors(
    # Search & filters
    search:     Optional[str] = Query(None, description="Search by name, company or expertise"),
    category:   Optional[str] = Query(None, description="Comma-separated expertise areas e.g. Design,Engineering"),
    experience: Optional[str] = Query(None, description="junior | mid | senior"),
    min_rating: Optional[float] = Query(None, ge=0, le=5),
    min_match:  Optional[int]   = Query(None, ge=0, le=100),
    # Sort
    sort_by: str = Query("match", description="match | rating | experience | name"),
    # Pagination
    limit:  int = Query(20, ge=1, le=100),
    offset: int = Query(0,  ge=0),
    # Auth + DB
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Browse all verified mentors with optional search, filtering and sorting."""

    # Base query — verified & active mentors only (exclude admin/non-mentor accounts)
    q = db.query(MentorProfile).join(MentorProfile.user).filter(
        MentorProfile.verification_status == "verified",
        User.is_active == True,
        User.role == "mentor",
    )

    # ── Search ────────────────────────────────────────────────────────────────
    if search:
        term = f"%{search.lower()}%"
        q = q.filter(
            User.full_name.ilike(term)
            | MentorProfile.current_position.ilike(term)
            | MentorProfile.company.ilike(term)
        )

    # ── Experience filter ─────────────────────────────────────────────────────
    if experience:
        ranges = {
            "junior": (1, 3),
            "mid":    (4, 7),
            "senior": (8, 99),
        }
        lo, hi = ranges.get(experience, (0, 99))
        q = q.filter(
            MentorProfile.years_of_experience >= lo,
            MentorProfile.years_of_experience <= hi,
        )

    # ── Rating filter ─────────────────────────────────────────────────────────
    if min_rating:
        q = q.filter(MentorProfile.rating >= min_rating)

    mentors = q.all()

    # ── Category filter (array field — easier in Python than SQL) ─────────────
    if category:
        cats = [c.strip().lower() for c in category.split(",")]
        mentors = [
            m for m in mentors
            if any(
                cat in (exp.lower() for exp in (m.expertise_areas or []))
                for cat in cats
            )
        ]

    # ── Compute match scores ──────────────────────────────────────────────────
    mentee_profile = get_mentee_profile(current_user, db)
    status_map = get_connection_status_map(db, current_user.id)
    cards = [
        mentor_to_card(m, calc_score(mentee_profile, m), status_map.get(m.id))
        for m in mentors
    ]

    # ── Match score filter ────────────────────────────────────────────────────
    if min_match:
        cards = [c for c in cards if c.match_score >= min_match]

    # ── Sort ──────────────────────────────────────────────────────────────────
    sort_key = {
        "match":      lambda c: c.match_score,
        "rating":     lambda c: c.rating,
        "experience": lambda c: c.years_of_experience,
        "name":       lambda c: c.name.lower(),
    }.get(sort_by, lambda c: c.match_score)

    cards.sort(key=sort_key, reverse=(sort_by != "name"))

    total = len(cards)
    return MentorListResponse(mentors=cards[offset: offset + limit], total=total)


# ─────────────────────────────────────────────────────────────────────────────
#  GET /mentors/recommended  — must be BEFORE /{mentor_id} to avoid collision
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/recommended", response_model=RecommendedResponse)
def recommended_mentors(
    limit:        int     = Query(5, ge=1, le=20),
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Return top AI-matched mentors for the logged-in mentee."""
    mentee_profile = get_mentee_profile(current_user, db)

    mentors = db.query(MentorProfile).join(MentorProfile.user).filter(
        MentorProfile.verification_status == "verified",
        User.is_active == True,
        User.role == "mentor",
    ).all()

    status_map = get_connection_status_map(db, current_user.id)
    cards = sorted(
        [
            mentor_to_card(m, calc_score(mentee_profile, m), status_map.get(m.id))
            for m in mentors
        ],
        key=lambda c: c.match_score,
        reverse=True,
    )

    return RecommendedResponse(
        recommendations = cards[:limit],
        total           = len(cards),
        based_on        = {
            "interests": mentee_profile.areas_of_interest if mentee_profile else [],
            "level":     mentee_profile.current_level if mentee_profile else "beginner",
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Connections — send, list, accept/decline (must be BEFORE /{mentor_id})
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/connections/me", response_model=MyConnectionsResponse)
def my_connections(
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """List mentorship connection requests sent by or addressed to the current user."""
    sent_rows = (
        db.query(MentorshipRequest)
        .filter(MentorshipRequest.mentee_user_id == current_user.id)
        .order_by(MentorshipRequest.created_at.desc())
        .all()
    )

    received_rows: list[MentorshipRequest] = []
    if (current_user.role or "").lower() == "mentor":
        mentor_profile = db.query(MentorProfile).filter(MentorProfile.user_id == current_user.id).first()
        if mentor_profile:
            received_rows = (
                db.query(MentorshipRequest)
                .filter(MentorshipRequest.mentor_id == mentor_profile.id)
                .order_by(MentorshipRequest.created_at.desc())
                .all()
            )

    return MyConnectionsResponse(
        sent=[serialize_connection(r) for r in sent_rows],
        received=[serialize_connection(r) for r in received_rows],
    )


@router.patch("/connections/{request_id}", response_model=ConnectionRequestOut)
def update_connection_status(
    request_id:   int,
    payload:      ConnectionUpdateBody,
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Accept or decline an incoming mentorship request (target mentor or admin only)."""
    new_status = payload.status.strip().lower()
    if new_status not in {"accepted", "declined"}:
        raise HTTPException(status_code=400, detail="Status must be 'accepted' or 'declined'")

    req = db.query(MentorshipRequest).filter(MentorshipRequest.id == request_id).first()
    if not req:
        raise HTTPException(status_code=404, detail="Connection request not found")

    mentor = req.mentor
    is_owner = mentor is not None and mentor.user_id == current_user.id
    if not is_owner and current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Not authorized to update this request")

    was_accepted = req.status == "accepted"
    req.status = new_status
    if new_status == "accepted" and not was_accepted and mentor is not None:
        mentor.total_mentees = (mentor.total_mentees or 0) + 1

    db.flush()

    if mentor is not None:
        decided = db.query(MentorshipRequest).filter(
            MentorshipRequest.mentor_id == mentor.id,
            MentorshipRequest.status.in_(["accepted", "declined"]),
        ).all()
        if decided:
            accepted_count = sum(1 for r in decided if r.status == "accepted")
            mentor.acceptance_rate = round((accepted_count / len(decided)) * 100.0, 2)

    db.commit()
    db.refresh(req)

    # Notify mentee when their request is accepted or declined
    from notifications import create_notification
    mentor_name = mentor.user.full_name if mentor and mentor.user else "Your mentor"
    if new_status == "accepted":
        create_notification(
            db,
            req.mentee_user_id,
            "connection",
            f"{mentor_name} accepted your mentorship request",
            f"You are now connected with {mentor_name}. You can now message them or book a 1-on-1 session.",
            link=f"sessions.html?mentor={req.mentor_id}",
            send_email_alert=True,
            cta_label="Book a Session",
            commit=True,
        )
    else:
        create_notification(
            db,
            req.mentee_user_id,
            "connection",
            f"Mentorship request update from {mentor_name}",
            f"{mentor_name} is unable to take on new mentees right now. Explore other top-matched mentors on MentMinds.",
            link="discovery.html",
            send_email_alert=True,
            cta_label="Browse Mentors",
            commit=True,
        )

    return serialize_connection(req)


@router.post("/{mentor_id}/connect", response_model=ConnectionRequestOut, status_code=status.HTTP_201_CREATED)
def connect_with_mentor(
    mentor_id:    int,
    payload:      Optional[ConnectRequestBody] = None,
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Send a mentorship connection request to a verified active mentor."""
    mentor = db.query(MentorProfile).join(MentorProfile.user).filter(
        MentorProfile.id == mentor_id,
        MentorProfile.verification_status == "verified",
        User.is_active == True,
        User.role == "mentor",
    ).first()
    if not mentor:
        raise HTTPException(status_code=404, detail="Mentor not found")

    if mentor.user_id == current_user.id:
        raise HTTPException(status_code=400, detail="You cannot connect with yourself")

    existing = db.query(MentorshipRequest).filter(
        MentorshipRequest.mentee_user_id == current_user.id,
        MentorshipRequest.mentor_id == mentor.id,
    ).first()
    if existing:
        if payload and payload.message and payload.message.strip():
            existing.message = payload.message.strip()
            db.commit()
            db.refresh(existing)
        return serialize_connection(existing, already_requested=True)

    intro = (payload.message or "").strip() if payload else ""
    req = MentorshipRequest(
        mentee_user_id = current_user.id,
        mentor_id      = mentor.id,
        message        = intro or None,
        status         = "pending",
    )
    db.add(req)
    db.commit()
    db.refresh(req)

    from notifications import create_notification
    create_notification(
        db,
        mentor.user_id,
        "connection",
        f"New mentorship request from {current_user.full_name}",
        (intro or f"{current_user.full_name} wants to connect with you for mentorship on MentMinds."),
        link="mentor_dashboard.html#incomingRequestsCard",
        send_email_alert=True,
        cta_label="Review Request",
        commit=True,
    )

    return serialize_connection(req, already_requested=False)


def recalculate_mentor_rating(db: Session, mentor_id: int) -> tuple[float, int]:
    """Compute unified mentor rating across both direct MentorRating and session MentorReview rows."""
    from sessions import MentorReview

    direct_scores = [
        r[0] for r in db.query(MentorRating.rating).filter(MentorRating.mentor_id == mentor_id).all()
    ]
    session_scores = [
        r[0] for r in db.query(MentorReview.rating).filter(MentorReview.mentor_id == mentor_id).all()
    ]
    all_scores = direct_scores + session_scores
    mentor = db.query(MentorProfile).filter(MentorProfile.id == mentor_id).first()
    if not all_scores:
        return float(mentor.rating or 0) if mentor else 0.0, 0
    avg = round(sum(all_scores) / len(all_scores), 2)
    if mentor:
        mentor.rating = avg
    return avg, len(all_scores)


def _mentee_can_rate_mentor(db: Session, mentee_user_id: int, mentor: MentorProfile) -> bool:
    """Mentee can rate a mentor if connected (accepted), enrolled in their course, or had a session."""
    accepted = db.query(MentorshipRequest).filter(
        MentorshipRequest.mentee_user_id == mentee_user_id,
        MentorshipRequest.mentor_id == mentor.id,
        MentorshipRequest.status == "accepted",
    ).first()
    if accepted:
        return True

    from classrooms import Course, Enrollment
    enrolled = (
        db.query(Enrollment)
        .join(Course, Enrollment.course_id == Course.id)
        .filter(Enrollment.user_id == mentee_user_id, Course.created_by == mentor.user_id)
        .first()
    )
    if enrolled:
        return True

    from sessions import MentorshipSession
    sess = db.query(MentorshipSession).filter(
        MentorshipSession.mentee_user_id == mentee_user_id,
        MentorshipSession.mentor_id == mentor.id,
        MentorshipSession.status.in_(["confirmed", "completed"]),
    ).first()
    return sess is not None


def _mentor_can_rate_mentee(db: Session, mentor_user: User, mentee_user_id: int) -> bool:
    mentor_prof = db.query(MentorProfile).filter(MentorProfile.user_id == mentor_user.id).first()
    if mentor_prof:
        accepted = db.query(MentorshipRequest).filter(
            MentorshipRequest.mentor_id == mentor_prof.id,
            MentorshipRequest.mentee_user_id == mentee_user_id,
            MentorshipRequest.status == "accepted",
        ).first()
        if accepted:
            return True
    from classrooms import Course, Enrollment
    enrolled = (
        db.query(Enrollment)
        .join(Course, Enrollment.course_id == Course.id)
        .filter(Enrollment.user_id == mentee_user_id, Course.created_by == mentor_user.id)
        .first()
    )
    return enrolled is not None


@router.post("/mentees/{mentee_user_id}/rate", status_code=status.HTTP_201_CREATED)
def rate_mentee(
    mentee_user_id: int,
    payload: RatingRequestBody,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Mentor submits or updates a 1-5 rating and coaching feedback for a connected/enrolled mentee."""
    role = (current_user.role or "").lower()
    if role not in ("mentor", "admin"):
        raise HTTPException(status_code=403, detail="Only mentors can rate mentees")
    if mentee_user_id == current_user.id:
        raise HTTPException(status_code=400, detail="You cannot rate yourself")

    mentee = db.query(User).filter(User.id == mentee_user_id, User.role == "mentee").first()
    if not mentee:
        raise HTTPException(status_code=404, detail="Mentee not found")

    if role != "admin" and not _mentor_can_rate_mentee(db, current_user, mentee_user_id):
        raise HTTPException(
            status_code=403,
            detail="You can only rate mentees connected with you or enrolled in your classes",
        )

    existing = db.query(MenteeRating).filter(
        MenteeRating.mentor_user_id == current_user.id,
        MenteeRating.mentee_user_id == mentee_user_id,
    ).first()
    fb = (payload.feedback or "").strip() or None
    if existing:
        existing.rating = payload.rating
        existing.feedback = fb
        row = existing
    else:
        row = MenteeRating(
            mentor_user_id=current_user.id,
            mentee_user_id=mentee_user_id,
            rating=payload.rating,
            feedback=fb,
        )
        db.add(row)
    db.commit()
    db.refresh(row)

    all_scores = [r[0] for r in db.query(MenteeRating.rating).filter(MenteeRating.mentee_user_id == mentee_user_id).all()]
    avg = round(sum(all_scores) / len(all_scores), 2) if all_scores else float(payload.rating)
    return {
        "id": row.id,
        "mentor_user_id": row.mentor_user_id,
        "mentor_name": current_user.full_name,
        "mentee_user_id": row.mentee_user_id,
        "mentee_name": mentee.full_name,
        "rating": row.rating,
        "feedback": row.feedback,
        "average_rating": avg,
        "total_ratings": len(all_scores),
        "updated_at": row.updated_at or row.created_at,
    }


@router.get("/mentees/{mentee_user_id}/ratings")
def list_mentee_ratings(
    mentee_user_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List mentor ratings & coaching feedback received by a mentee."""
    rows = (
        db.query(MenteeRating)
        .filter(MenteeRating.mentee_user_id == mentee_user_id)
        .order_by(MenteeRating.updated_at.desc(), MenteeRating.created_at.desc())
        .all()
    )
    avg = round(sum(r.rating for r in rows) / len(rows), 2) if rows else 0.0
    return {
        "mentee_user_id": mentee_user_id,
        "average_rating": avg,
        "total_ratings": len(rows),
        "ratings": [
            {
                "id": r.id,
                "mentor_user_id": r.mentor_user_id,
                "mentor_name": r.mentor_user.full_name if r.mentor_user else "Mentor",
                "rating": r.rating,
                "feedback": r.feedback,
                "created_at": r.updated_at or r.created_at,
            }
            for r in rows
        ],
    }


@router.post("/{mentor_id}/rate", status_code=status.HTTP_201_CREATED)
def rate_mentor_directly(
    mentor_id: int,
    payload: RatingRequestBody,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Mentee submits or updates a 1-5 rating & review for a connected or course mentor."""
    if (current_user.role or "").lower() != "mentee":
        raise HTTPException(status_code=403, detail="Only mentees can rate mentors")

    mentor = db.query(MentorProfile).join(MentorProfile.user).filter(
        MentorProfile.id == mentor_id,
        MentorProfile.verification_status == "verified",
        User.is_active == True,
        User.role == "mentor",
    ).first()
    if not mentor:
        raise HTTPException(status_code=404, detail="Mentor not found")

    if not _mentee_can_rate_mentor(db, current_user.id, mentor):
        raise HTTPException(
            status_code=403,
            detail="Connect with this mentor or enroll in one of their classes before rating them",
        )

    existing = db.query(MentorRating).filter(
        MentorRating.mentor_id == mentor.id,
        MentorRating.mentee_user_id == current_user.id,
    ).first()
    fb = (payload.feedback or "").strip() or None
    if existing:
        existing.rating = payload.rating
        existing.feedback = fb
        row = existing
    else:
        row = MentorRating(
            mentor_id=mentor.id,
            mentee_user_id=current_user.id,
            rating=payload.rating,
            feedback=fb,
        )
        db.add(row)
    db.flush()
    avg, total = recalculate_mentor_rating(db, mentor.id)
    db.commit()
    db.refresh(row)
    return {
        "id": row.id,
        "mentor_id": mentor.id,
        "mentee_user_id": current_user.id,
        "mentee_name": current_user.full_name,
        "rating": row.rating,
        "feedback": row.feedback,
        "average_rating": avg,
        "total_reviews": total,
        "created_at": row.updated_at or row.created_at,
    }


@router.get("/{mentor_id}/reviews")
def get_mentor_all_reviews(
    mentor_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return combined direct & session reviews for a mentor plus whether current mentee can rate."""
    from sessions import MentorReview

    mentor = db.query(MentorProfile).filter(MentorProfile.id == mentor_id).first()
    if not mentor:
        raise HTTPException(status_code=404, detail="Mentor not found")

    direct_rows = (
        db.query(MentorRating)
        .filter(MentorRating.mentor_id == mentor_id)
        .order_by(MentorRating.updated_at.desc(), MentorRating.created_at.desc())
        .all()
    )
    session_rows = (
        db.query(MentorReview)
        .filter(MentorReview.mentor_id == mentor_id)
        .order_by(MentorReview.created_at.desc())
        .all()
    )

    combined = [
        {
            "id": f"direct-{r.id}",
            "source": "mentorship",
            "mentee_user_id": r.mentee_user_id,
            "mentee_name": r.mentee_user.full_name if r.mentee_user else "Mentee",
            "rating": r.rating,
            "feedback": r.feedback,
            "created_at": r.updated_at or r.created_at,
        }
        for r in direct_rows
    ] + [
        {
            "id": f"session-{r.id}",
            "source": "session",
            "mentee_user_id": r.mentee_user_id,
            "mentee_name": r.mentee.full_name if r.mentee else "Mentee",
            "rating": r.rating,
            "feedback": r.feedback,
            "created_at": r.created_at,
        }
        for r in session_rows
    ]
    combined.sort(key=lambda item: item["created_at"].timestamp() if item["created_at"] else 0, reverse=True)

    my_direct = next((r for r in direct_rows if r.mentee_user_id == current_user.id), None)
    can_rate = (
        (current_user.role or "").lower() == "mentee"
        and _mentee_can_rate_mentor(db, current_user.id, mentor)
    )
    avg = round(sum(c["rating"] for c in combined) / len(combined), 2) if combined else float(mentor.rating or 0)

    return {
        "mentor_id": mentor.id,
        "average_rating": avg,
        "total_reviews": len(combined),
        "can_rate": can_rate,
        "my_rating": {
            "rating": my_direct.rating,
            "feedback": my_direct.feedback,
        } if my_direct else None,
        "reviews": combined,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  GET /mentors/{mentor_id}  — single mentor detail
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/{mentor_id}", response_model=MentorCard)
def get_mentor(
    mentor_id:    int,
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Get full details for a single verified active mentor."""
    mentor = db.query(MentorProfile).join(MentorProfile.user).filter(
        MentorProfile.id == mentor_id,
        MentorProfile.verification_status == "verified",
        User.is_active == True,
        User.role == "mentor",
    ).first()

    if not mentor:
        raise HTTPException(status_code=404, detail="Mentor not found")

    mentee_profile = get_mentee_profile(current_user, db)
    existing = db.query(MentorshipRequest).filter(
        MentorshipRequest.mentee_user_id == current_user.id,
        MentorshipRequest.mentor_id == mentor.id,
    ).first()
    return mentor_to_card(
        mentor,
        calc_score(mentee_profile, mentor),
        existing.status if existing else None,
    )
