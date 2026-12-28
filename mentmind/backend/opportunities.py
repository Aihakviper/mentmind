"""
Opportunities Hub routes
GET  /opportunities              - list all opportunities
GET  /opportunities/{id}         - opportunity detail
POST /opportunities/{id}/apply   - apply to opportunity
GET  /opportunities/my           - my applications
POST /opportunities              - post opportunity (partners only)
"""
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import Column, Integer, String, Text, Boolean, ForeignKey, DateTime, Date
from sqlalchemy.orm import Session, relationship
from sqlalchemy.sql import func
from pydantic import BaseModel
from typing import Optional
from datetime import datetime, date, timedelta, timezone
from decouple import config

from database import Base, get_db
from models import User
from dependencies import get_current_user

router = APIRouter(prefix="/opportunities", tags=["Opportunities Hub"])


# ─────────────────────────────────────────────────────────────────────────────
#  DB Models
# ─────────────────────────────────────────────────────────────────────────────

class Opportunity(Base):
    __tablename__ = "opportunities"
    id              = Column(Integer, primary_key=True, index=True)
    posted_by       = Column(Integer, ForeignKey("users.id"), nullable=True)
    title           = Column(String(255), nullable=False)
    organization    = Column(String(255), nullable=False)
    type            = Column(String(50))   # Internship | Scholarship | Workshop | Volunteering
    location        = Column(String(255))
    description     = Column(Text)
    requirements    = Column(Text)
    deadline        = Column(Date, nullable=True)
    apply_url       = Column(String)
    thumbnail       = Column(String)
    is_active       = Column(Boolean, default=True)
    created_at      = Column(DateTime(timezone=True), server_default=func.now())

    poster       = relationship("User")
    applications = relationship("Application", back_populates="opportunity")


class Application(Base):
    __tablename__ = "applications"
    id              = Column(Integer, primary_key=True, index=True)
    user_id         = Column(Integer, ForeignKey("users.id"), nullable=False)
    opportunity_id  = Column(Integer, ForeignKey("opportunities.id"), nullable=False)
    cover_note      = Column(Text)
    status          = Column(String(20), default="pending")  # pending | reviewed | accepted | rejected
    applied_at      = Column(DateTime(timezone=True), server_default=func.now())

    applicant    = relationship("User")
    opportunity  = relationship("Opportunity", back_populates="applications")


# ─────────────────────────────────────────────────────────────────────────────
#  Schemas
# ─────────────────────────────────────────────────────────────────────────────

class OpportunityCard(BaseModel):
    id: int
    title: str
    organization: str
    type: Optional[str]
    location: Optional[str]
    description: Optional[str]
    deadline: Optional[date]
    apply_url: Optional[str]
    thumbnail: Optional[str]
    applicant_count: int
    has_applied: bool
    days_left: Optional[int]
    created_at: datetime

    class Config:
        from_attributes = True


class OpportunityDetail(OpportunityCard):
    requirements: Optional[str]
    posted_by_name: Optional[str]


class CreateOpportunityRequest(BaseModel):
    title: str
    organization: str
    type: str = "Internship"
    location: Optional[str] = None
    description: Optional[str] = None
    requirements: Optional[str] = None
    deadline: Optional[date] = None
    apply_url: Optional[str] = None


class ApplyRequest(BaseModel):
    cover_note: Optional[str] = None


class ApplicationOut(BaseModel):
    id: int
    status: str
    applied_at: datetime
    opportunity: OpportunityCard


class ApplicantRowOut(BaseModel):
    id: int
    user_id: int
    applicant_name: str
    applicant_email: str
    applicant_location: Optional[str] = None
    cover_note: Optional[str] = None
    status: str
    applied_at: Optional[datetime] = None


class UpdateApplicationStatusRequest(BaseModel):
    status: str  # pending | reviewed | accepted | rejected


class UpdateOpportunityRequest(BaseModel):
    title: Optional[str] = None
    location: Optional[str] = None
    description: Optional[str] = None
    requirements: Optional[str] = None
    deadline: Optional[date] = None
    apply_url: Optional[str] = None
    is_active: Optional[bool] = None


class PartnerOpportunitySummary(BaseModel):
    id: int
    title: str
    organization: str
    type: Optional[str]
    location: Optional[str]
    deadline: Optional[date]
    is_active: bool
    applicant_count: int
    pending_count: int
    accepted_count: int
    created_at: Optional[datetime]


# ─────────────────────────────────────────────────────────────────────────────
#  Seed helper
# ─────────────────────────────────────────────────────────────────────────────

def seed_opportunities_if_empty(db: Session):
    if not config("SEED_SAMPLE_DATA", default=False, cast=bool):
        return
    if db.query(Opportunity).count() > 0:
        return

    today = date.today()
    samples = [
        {
            "title": "UI/UX Design Summer Fellowship",
            "organization": "FinTech Startup",
            "type": "Internship",
            "location": "Remote / Global",
            "description": "Join our product team to build the next generation of fintech tools for African markets. Work alongside senior designers.",
            "requirements": "Portfolio required. Figma experience preferred.",
            "deadline": today + timedelta(days=30),
        },
        {
            "title": "STEM Excellence Grant",
            "organization": "Global Education Fund",
            "type": "Scholarship",
            "location": "Academic",
            "description": "Full tuition coverage for undergraduate students pursuing degrees in STEM fields. Monthly stipend included.",
            "requirements": "Min GPA 3.5. Open to African students.",
            "deadline": today + timedelta(days=45),
        },
        {
            "title": "Leadership Bootcamp",
            "organization": "AfriLeaders Initiative",
            "type": "Workshop",
            "location": "Lagos / Virtual",
            "description": "A 3-day intensive workshop focused on community organizing and public speaking for young African leaders.",
            "requirements": "18-30 years old. Letter of motivation required.",
            "deadline": today + timedelta(days=20),
        },
        {
            "title": "Green Earth Initiative",
            "organization": "EcoNigeria",
            "type": "Volunteering",
            "location": "Hybrid",
            "description": "Collaborate with local partners to implement sustainable waste management solutions in Lagos communities.",
            "requirements": "Passion for sustainability. 5 hours/week commitment.",
            "deadline": today + timedelta(days=60),
        },
        {
            "title": "Backend Engineering Internship",
            "organization": "TechCorp Lagos",
            "type": "Internship",
            "location": "Lagos, Nigeria",
            "description": "Work with Python and Go to scale our community-driven API services. Mentorship provided.",
            "requirements": "Python knowledge required. Django/FastAPI preferred.",
            "deadline": today + timedelta(days=25),
        },
        {
            "title": "Startup Mentorship Circle",
            "organization": "Venture Lagos",
            "type": "Workshop",
            "location": "Virtual",
            "description": "Exclusive access to venture capitalists and serial entrepreneurs. Build your network and learn to pitch.",
            "requirements": "Must have a startup idea or early-stage business.",
            "deadline": today + timedelta(days=50),
        },
    ]

    for s in samples:
        db.add(Opportunity(**s))

    db.commit()


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def days_until(d: date) -> Optional[int]:
    if not d:
        return None
    delta = d - date.today()
    return max(0, delta.days)


def opp_to_card(opp: Opportunity, user_id: int) -> OpportunityCard:
    applied = any(a.user_id == user_id for a in opp.applications)
    return OpportunityCard(
        id              = opp.id,
        title           = opp.title,
        organization    = opp.organization,
        type            = opp.type,
        location        = opp.location,
        description     = opp.description,
        deadline        = opp.deadline,
        apply_url       = opp.apply_url,
        thumbnail       = opp.thumbnail,
        applicant_count = len(opp.applications),
        has_applied     = applied,
        days_left       = days_until(opp.deadline),
        created_at      = opp.created_at,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  GET /opportunities/my  (before /{id})
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/my", response_model=list[ApplicationOut])
def my_applications(
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Return all opportunities the current user has applied to."""
    apps = db.query(Application).filter(Application.user_id == current_user.id).all()
    return [
        ApplicationOut(
            id          = a.id,
            status      = a.status,
            applied_at  = a.applied_at,
            opportunity = opp_to_card(a.opportunity, current_user.id),
        )
        for a in apps
    ]


# ─────────────────────────────────────────────────────────────────────────────
#  GET /opportunities
# ─────────────────────────────────────────────────────────────────────────────

@router.get("", response_model=list[OpportunityCard])
def list_opportunities(
    search:   Optional[str] = Query(None),
    type:     Optional[str] = Query(None, description="Internship | Scholarship | Workshop | Volunteering"),
    sort_by:  str           = Query("latest", description="latest | deadline"),
    limit:    int           = Query(20, ge=1, le=100),
    offset:   int           = Query(0, ge=0),
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """List all active opportunities."""
    seed_opportunities_if_empty(db)

    q = db.query(Opportunity).filter(Opportunity.is_active == True)

    if search:
        q = q.filter(
            Opportunity.title.ilike(f"%{search}%") |
            Opportunity.organization.ilike(f"%{search}%") |
            Opportunity.description.ilike(f"%{search}%")
        )

    if type and type.lower() != "all programs":
        q = q.filter(Opportunity.type.ilike(f"%{type}%"))

    opps = q.all()

    if sort_by == "deadline":
        opps.sort(key=lambda o: o.deadline or date.max)
    else:
        opps.sort(key=lambda o: o.created_at, reverse=True)

    return [opp_to_card(o, current_user.id) for o in opps[offset: offset + limit]]


# ─────────────────────────────────────────────────────────────────────────────
#  Partner ATS-Lite routes (must be BEFORE /{opp_id})
# ─────────────────────────────────────────────────────────────────────────────

VALID_APP_STATUSES = {"pending", "reviewed", "accepted", "rejected"}


def _require_partner_or_admin(current_user: User):
    if (current_user.role or "").lower() not in {"partner", "admin"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only partners and admins can manage opportunities and applicants",
        )


def _owned_opp_or_404(db: Session, opp_id: int, current_user: User) -> Opportunity:
    q = db.query(Opportunity).filter(Opportunity.id == opp_id)
    if (current_user.role or "").lower() != "admin":
        q = q.filter(Opportunity.posted_by == current_user.id)
    opp = q.first()
    if not opp:
        raise HTTPException(status_code=404, detail="Opportunity not found or not owned by you")
    return opp


@router.get("/partner/mine", response_model=list[PartnerOpportunitySummary])
def partner_my_opportunities(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List opportunities posted by the current partner (or all for admin) with applicant counts."""
    _require_partner_or_admin(current_user)
    q = db.query(Opportunity)
    if (current_user.role or "").lower() != "admin":
        q = q.filter(Opportunity.posted_by == current_user.id)

    rows = q.order_by(Opportunity.created_at.desc()).all()
    summaries: list[PartnerOpportunitySummary] = []
    for opp in rows:
        apps = opp.applications or []
        summaries.append(
            PartnerOpportunitySummary(
                id=opp.id,
                title=opp.title,
                organization=opp.organization,
                type=opp.type,
                location=opp.location,
                deadline=opp.deadline,
                is_active=bool(opp.is_active),
                applicant_count=len(apps),
                pending_count=sum(1 for a in apps if a.status == "pending"),
                accepted_count=sum(1 for a in apps if a.status == "accepted"),
                created_at=opp.created_at,
            )
        )
    return summaries


@router.patch("/applications/{application_id}", response_model=ApplicantRowOut)
def update_application_status(
    application_id: int,
    payload: UpdateApplicationStatusRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Partner (owner of opportunity) or admin updates an applicant's status."""
    _require_partner_or_admin(current_user)
    new_status = (payload.status or "").strip().lower()
    if new_status not in VALID_APP_STATUSES:
        raise HTTPException(
            status_code=400,
            detail="Status must be pending, reviewed, accepted, or rejected",
        )

    app_row = db.query(Application).filter(Application.id == application_id).first()
    if not app_row:
        raise HTTPException(status_code=404, detail="Application not found")

    _owned_opp_or_404(db, app_row.opportunity_id, current_user)
    app_row.status = new_status
    db.commit()
    db.refresh(app_row)

    return ApplicantRowOut(
        id=app_row.id,
        user_id=app_row.user_id,
        applicant_name=app_row.applicant.full_name if app_row.applicant else "Applicant",
        applicant_email=app_row.applicant.email if app_row.applicant else "",
        applicant_location=app_row.applicant.location if app_row.applicant else None,
        cover_note=app_row.cover_note,
        status=app_row.status,
        applied_at=app_row.applied_at,
    )


@router.get("/{opp_id}/applicants", response_model=list[ApplicantRowOut])
def list_opportunity_applicants(
    opp_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Partner (owner) or admin views all applicants for an opportunity."""
    _require_partner_or_admin(current_user)
    _owned_opp_or_404(db, opp_id, current_user)

    apps = (
        db.query(Application)
        .filter(Application.opportunity_id == opp_id)
        .order_by(Application.applied_at.desc())
        .all()
    )
    return [
        ApplicantRowOut(
            id=a.id,
            user_id=a.user_id,
            applicant_name=a.applicant.full_name if a.applicant else "Applicant",
            applicant_email=a.applicant.email if a.applicant else "",
            applicant_location=a.applicant.location if a.applicant else None,
            cover_note=a.cover_note,
            status=a.status,
            applied_at=a.applied_at,
        )
        for a in apps
    ]


@router.patch("/{opp_id}", response_model=OpportunityCard)
def update_opportunity(
    opp_id: int,
    payload: UpdateOpportunityRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Partner (owner) or admin updates opportunity details or closes/reopens it."""
    _require_partner_or_admin(current_user)
    opp = _owned_opp_or_404(db, opp_id, current_user)
    for field, val in payload.model_dump(exclude_unset=True).items():
        setattr(opp, field, val)
    db.commit()
    db.refresh(opp)
    return opp_to_card(opp, current_user.id)


# ─────────────────────────────────────────────────────────────────────────────
#  GET /opportunities/{id}
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/{opp_id}", response_model=OpportunityDetail)
def get_opportunity(
    opp_id:       int,
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    opp = db.query(Opportunity).filter(
        Opportunity.id == opp_id,
        Opportunity.is_active == True,
    ).first()

    if not opp:
        raise HTTPException(status_code=404, detail="Opportunity not found")

    card = opp_to_card(opp, current_user.id)
    return OpportunityDetail(
        **card.model_dump(),
        requirements    = opp.requirements,
        posted_by_name  = opp.poster.full_name if opp.poster else "MentMinds Team",
    )


# ─────────────────────────────────────────────────────────────────────────────
#  POST /opportunities/{id}/apply
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/{opp_id}/apply", status_code=status.HTTP_201_CREATED)
def apply(
    opp_id:       int,
    payload:      ApplyRequest,
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    opp = db.query(Opportunity).filter(Opportunity.id == opp_id).first()
    if not opp:
        raise HTTPException(status_code=404, detail="Opportunity not found")

    existing = db.query(Application).filter(
        Application.user_id        == current_user.id,
        Application.opportunity_id == opp_id,
    ).first()

    if existing:
        raise HTTPException(status_code=400, detail="Already applied to this opportunity")

    app = Application(
        user_id        = current_user.id,
        opportunity_id = opp_id,
        cover_note     = payload.cover_note,
    )
    db.add(app)
    db.commit()

    return {"message": f"Successfully applied to '{opp.title}'!", "status": "pending"}


# ─────────────────────────────────────────────────────────────────────────────
#  POST /opportunities  (partners only)
# ─────────────────────────────────────────────────────────────────────────────

@router.post("", response_model=OpportunityCard, status_code=status.HTTP_201_CREATED)
def post_opportunity(
    payload:      CreateOpportunityRequest,
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Post a new opportunity. Mentors, partners, and admins only."""
    if current_user.role.lower() not in ["mentor", "partner", "admin"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only mentors, partners, and admins can post opportunities",
        )

    opp = Opportunity(
        posted_by    = current_user.id,
        title        = payload.title,
        organization = payload.organization,
        type         = payload.type,
        location     = payload.location,
        description  = payload.description,
        requirements = payload.requirements,
        deadline     = payload.deadline,
        apply_url    = payload.apply_url,
    )
    db.add(opp)
    db.commit()
    db.refresh(opp)

    return opp_to_card(opp, current_user.id)
