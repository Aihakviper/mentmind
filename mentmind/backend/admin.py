"""
Admin Verification & User Moderation routes
GET   /admin/overview                     - platform counts & verification queues
GET   /admin/mentors                      - list mentors by verification_status
PATCH /admin/mentors/{mentor_id}/verify   - approve, reject, or reset mentor status
GET   /admin/partners                     - list partners by verification_status
PATCH /admin/partners/{partner_id}/verify - approve, reject, or reset partner status
GET   /admin/users                        - list mentors, mentees, and partners with active/blocked filters
PATCH /admin/users/{user_id}/status       - block (deactivate) or unblock (reactivate) a user
"""
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from database import get_db
from dependencies import require_role
from models import MentorProfile, PartnerProfile, User

router = APIRouter(prefix="/admin", tags=["Admin"])

VALID_STATUSES = {"pending", "verified", "rejected"}
VALID_ROLES = {"mentee", "mentor", "partner", "admin"}


class VerificationUpdateBody(BaseModel):
    status: str  # verified | rejected | pending


class UserStatusUpdateBody(BaseModel):
    is_active: bool


class AdminMentorOut(BaseModel):
    id: int
    user_id: int
    full_name: str
    email: str
    current_position: Optional[str]
    company: Optional[str]
    years_of_experience: int
    expertise_areas: list[str]
    verification_status: str
    is_email_verified: bool
    is_active: bool = True
    created_at: Optional[datetime]


class AdminPartnerOut(BaseModel):
    id: int
    user_id: int
    full_name: str
    email: str
    organization_name: str
    partner_type: str
    industry: Optional[str]
    website: Optional[str]
    verification_status: str
    is_email_verified: bool
    is_active: bool = True
    created_at: Optional[datetime]


class AdminUserOut(BaseModel):
    id: int
    full_name: str
    email: str
    role: str
    is_active: bool
    is_verified: bool
    verification_status: Optional[str] = None
    created_at: Optional[datetime]


def _serialize_mentor(m: MentorProfile) -> AdminMentorOut:
    return AdminMentorOut(
        id=m.id,
        user_id=m.user_id,
        full_name=m.user.full_name if m.user else "Unknown",
        email=m.user.email if m.user else "",
        current_position=m.current_position,
        company=m.company,
        years_of_experience=m.years_of_experience or 0,
        expertise_areas=m.expertise_areas or [],
        verification_status=m.verification_status or "pending",
        is_email_verified=bool(m.user.is_verified) if m.user else False,
        is_active=bool(m.user.is_active) if m.user else False,
        created_at=m.created_at,
    )


def _serialize_partner(p: PartnerProfile) -> AdminPartnerOut:
    return AdminPartnerOut(
        id=p.id,
        user_id=p.user_id,
        full_name=p.user.full_name if p.user else "Unknown",
        email=p.user.email if p.user else "",
        organization_name=p.organization_name,
        partner_type=p.partner_type or "company",
        industry=p.industry,
        website=p.website,
        verification_status=p.verification_status or "pending",
        is_email_verified=bool(p.user.is_verified) if p.user else False,
        is_active=bool(p.user.is_active) if p.user else False,
        created_at=p.created_at,
    )


def _serialize_admin_user(u: User) -> AdminUserOut:
    v_status = None
    if u.role == "mentor" and u.mentor_profile:
        v_status = u.mentor_profile.verification_status
    elif u.role == "partner" and u.partner_profile:
        v_status = u.partner_profile.verification_status
    return AdminUserOut(
        id=u.id,
        full_name=u.full_name or "Unknown",
        email=u.email or "",
        role=u.role or "mentee",
        is_active=bool(u.is_active),
        is_verified=bool(u.is_verified),
        verification_status=v_status,
        created_at=u.created_at,
    )


@router.get("/overview")
def admin_overview(
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    """Return high-level platform counts for admin oversight."""
    total_users = db.query(func.count(User.id)).scalar() or 0
    total_mentees = db.query(func.count(User.id)).filter(User.role == "mentee").scalar() or 0
    blocked_users = db.query(func.count(User.id)).filter(User.is_active == False).scalar() or 0
    pending_mentors = db.query(func.count(MentorProfile.id)).filter(
        MentorProfile.verification_status == "pending"
    ).scalar() or 0
    verified_mentors = db.query(func.count(MentorProfile.id)).filter(
        MentorProfile.verification_status == "verified"
    ).scalar() or 0
    pending_partners = db.query(func.count(PartnerProfile.id)).filter(
        PartnerProfile.verification_status == "pending"
    ).scalar() or 0
    verified_partners = db.query(func.count(PartnerProfile.id)).filter(
        PartnerProfile.verification_status == "verified"
    ).scalar() or 0

    return {
        "total_users": int(total_users),
        "total_mentees": int(total_mentees),
        "blocked_users": int(blocked_users),
        "pending_mentors": int(pending_mentors),
        "verified_mentors": int(verified_mentors),
        "pending_partners": int(pending_partners),
        "verified_partners": int(verified_partners),
    }


@router.get("/mentors", response_model=list[AdminMentorOut])
def list_mentors_for_admin(
    status: str = Query("pending", description="pending | verified | rejected | all"),
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    """List mentor profiles for verification review."""
    q = db.query(MentorProfile)
    normalized = status.strip().lower()
    if normalized != "all":
        if normalized not in VALID_STATUSES:
            raise HTTPException(
                status_code=400,
                detail="Status filter must be pending, verified, rejected, or all",
            )
        q = q.filter(MentorProfile.verification_status == normalized)

    rows = q.order_by(MentorProfile.created_at.desc()).all()
    return [_serialize_mentor(m) for m in rows]


@router.patch("/mentors/{mentor_id}/verify", response_model=AdminMentorOut)
def update_mentor_verification(
    mentor_id: int,
    payload: VerificationUpdateBody,
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    """Approve, reject, or reset a mentor's verification status."""
    new_status = payload.status.strip().lower()
    if new_status not in VALID_STATUSES:
        raise HTTPException(
            status_code=400,
            detail="Status must be 'verified', 'rejected', or 'pending'",
        )

    mentor = db.query(MentorProfile).filter(MentorProfile.id == mentor_id).first()
    if not mentor:
        raise HTTPException(status_code=404, detail="Mentor profile not found")

    mentor.verification_status = new_status
    db.commit()
    db.refresh(mentor)
    return _serialize_mentor(mentor)


@router.get("/partners", response_model=list[AdminPartnerOut])
def list_partners_for_admin(
    status: str = Query("pending", description="pending | verified | rejected | all"),
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    """List partner profiles for verification review."""
    q = db.query(PartnerProfile)
    normalized = status.strip().lower()
    if normalized != "all":
        if normalized not in VALID_STATUSES:
            raise HTTPException(
                status_code=400,
                detail="Status filter must be pending, verified, rejected, or all",
            )
        q = q.filter(PartnerProfile.verification_status == normalized)

    rows = q.order_by(PartnerProfile.created_at.desc()).all()
    return [_serialize_partner(p) for p in rows]


@router.patch("/partners/{partner_id}/verify", response_model=AdminPartnerOut)
def update_partner_verification(
    partner_id: int,
    payload: VerificationUpdateBody,
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    """Approve, reject, or reset a partner's verification status."""
    new_status = payload.status.strip().lower()
    if new_status not in VALID_STATUSES:
        raise HTTPException(
            status_code=400,
            detail="Status must be 'verified', 'rejected', or 'pending'",
        )

    partner = db.query(PartnerProfile).filter(PartnerProfile.id == partner_id).first()
    if not partner:
        raise HTTPException(status_code=404, detail="Partner profile not found")

    partner.verification_status = new_status
    db.commit()
    db.refresh(partner)
    return _serialize_partner(partner)


@router.get("/users", response_model=list[AdminUserOut])
def list_users_for_admin(
    role: str = Query("all", description="all | mentee | mentor | partner | admin"),
    status: str = Query("all", description="all | active | blocked"),
    search: Optional[str] = Query(None, description="Search by name or email"),
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    """List platform users (mentors, mentees, partners) for account moderation."""
    q = db.query(User)

    role_norm = role.strip().lower()
    if role_norm != "all":
        if role_norm not in VALID_ROLES:
            raise HTTPException(
                status_code=400,
                detail="Role filter must be all, mentee, mentor, partner, or admin",
            )
        q = q.filter(User.role == role_norm)

    status_norm = status.strip().lower()
    if status_norm == "active":
        q = q.filter(User.is_active == True)
    elif status_norm == "blocked":
        q = q.filter(User.is_active == False)
    elif status_norm != "all":
        raise HTTPException(
            status_code=400,
            detail="Status filter must be all, active, or blocked",
        )

    if search and search.strip():
        term = f"%{search.strip().lower()}%"
        q = q.filter(User.full_name.ilike(term) | User.email.ilike(term))

    rows = q.order_by(User.created_at.desc()).limit(200).all()
    return [_serialize_admin_user(u) for u in rows]


@router.patch("/users/{user_id}/status", response_model=AdminUserOut)
def update_user_active_status(
    user_id: int,
    payload: UserStatusUpdateBody,
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    """Block (is_active=False) or unblock (is_active=True) a mentor, mentee, or partner."""
    target = db.query(User).filter(User.id == user_id).first()
    if not target:
        raise HTTPException(status_code=404, detail="User not found")

    if target.id == current_user.id and not payload.is_active:
        raise HTTPException(status_code=400, detail="You cannot block your own admin account")

    if (target.role or "").lower() == "admin" and not payload.is_active:
        raise HTTPException(status_code=400, detail="Admin accounts cannot be blocked here")

    target.is_active = bool(payload.is_active)
    db.commit()
    db.refresh(target)
    return _serialize_admin_user(target)
