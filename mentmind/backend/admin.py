"""
Admin Verification, Operations, Moderation, Reporting & Audit Log routes
GET    /admin/overview                      - rich platform KPIs, revenue, payouts & queues
GET    /admin/mentors                       - list real mentors (User.role == 'mentor') by verification_status
PATCH  /admin/mentors/{mentor_id}/verify    - approve, reject, or reset mentor status + notify
GET    /admin/partners                      - list real partners (User.role == 'partner') by verification_status
PATCH  /admin/partners/{partner_id}/verify  - approve, reject, or reset partner status + notify
GET    /admin/users                         - list/search platform users by role & status
PATCH  /admin/users/{user_id}/status        - block or unblock a user
PATCH  /admin/users/{user_id}/role          - change user role (cleans stale mentor requests when promoted to admin)
PATCH  /admin/users/{user_id}/verify-email  - manually verify a user's email
GET    /admin/courses                       - list classrooms across mentors
PATCH  /admin/courses/{course_id}/publish   - publish or unpublish a classroom
DELETE /admin/courses/{course_id}           - delete a classroom & dependent rows
GET    /admin/opportunities                 - list partner opportunities
PATCH  /admin/opportunities/{opp_id}/status - activate or close an opportunity
GET    /admin/forum                         - list recent forum topics
DELETE /admin/forum/{topic_id}              - delete a forum topic & its replies/likes
POST   /admin/announcements                 - broadcast platform announcement to role cohort
GET    /admin/audit-logs                    - recent admin audit trail
GET    /admin/export/{kind}                 - download CSV report (users | payments | payouts | courses)
"""
import csv
import io
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Session, relationship

from database import Base, get_db
from dependencies import require_role
from models import MenteeProfile, MentorProfile, PartnerProfile, User

router = APIRouter(prefix="/admin", tags=["Admin"])

VALID_STATUSES = {"pending", "verified", "rejected"}
VALID_ROLES = {"mentee", "mentor", "partner", "admin"}


# ─────────────────────────────────────────────────────────────────────────────
#  DB Model — Admin Audit Log
# ─────────────────────────────────────────────────────────────────────────────

class AdminAuditLog(Base):
    __tablename__ = "admin_audit_logs"

    id          = Column(Integer, primary_key=True, index=True)
    admin_id    = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    action      = Column(String(60), nullable=False, index=True)
    target_type = Column(String(40), nullable=False)
    target_id   = Column(Integer, nullable=True)
    summary     = Column(Text, nullable=False)
    created_at  = Column(DateTime(timezone=True), server_default=func.now())

    admin = relationship("User", foreign_keys=[admin_id])


def record_admin_action(
    db: Session,
    admin_user_id: int,
    action: str,
    target_type: str,
    target_id: Optional[int],
    summary: str,
    *,
    commit: bool = False,
) -> AdminAuditLog:
    row = AdminAuditLog(
        admin_id=admin_user_id,
        action=action[:60],
        target_type=target_type[:40],
        target_id=target_id,
        summary=summary[:1000],
    )
    db.add(row)
    if commit:
        db.commit()
    return row


# ─────────────────────────────────────────────────────────────────────────────
#  Schemas
# ─────────────────────────────────────────────────────────────────────────────

class VerificationUpdateBody(BaseModel):
    status: str  # verified | rejected | pending


class UserStatusUpdateBody(BaseModel):
    is_active: bool


class UserRoleUpdateBody(BaseModel):
    role: str  # mentee | mentor | partner | admin


class PublishUpdateBody(BaseModel):
    is_published: bool


class OpportunityStatusBody(BaseModel):
    is_active: bool


class BroadcastAnnouncementBody(BaseModel):
    audience: str = Field(default="all", pattern="^(all|mentee|mentor|partner)$")
    title: str = Field(min_length=3, max_length=200)
    message: str = Field(min_length=5, max_length=2000)
    link: Optional[str] = Field(default=None, max_length=500)
    send_email: bool = False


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


class AuditLogOut(BaseModel):
    id: int
    admin_id: int
    admin_name: str
    action: str
    target_type: str
    target_id: Optional[int]
    summary: str
    created_at: Optional[datetime]


# ─────────────────────────────────────────────────────────────────────────────
#  Serializers
# ─────────────────────────────────────────────────────────────────────────────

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


# ─────────────────────────────────────────────────────────────────────────────
#  GET /admin/overview
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/overview")
def admin_overview(
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    """Return rich platform counts, revenue, payouts, and verification queues for admin oversight."""
    from certificates import CourseCertificate
    from classrooms import Course, Enrollment
    from mentors import MentorshipRequest
    from payments import Payment, PayoutRequest
    from sessions import MentorshipSession

    total_users = db.query(func.count(User.id)).scalar() or 0
    total_mentees = db.query(func.count(User.id)).filter(User.role == "mentee").scalar() or 0
    total_admins = db.query(func.count(User.id)).filter(User.role == "admin").scalar() or 0
    blocked_users = db.query(func.count(User.id)).filter(User.is_active == False).scalar() or 0

    pending_mentors = (
        db.query(func.count(MentorProfile.id))
        .join(MentorProfile.user)
        .filter(User.role == "mentor", MentorProfile.verification_status == "pending")
        .scalar() or 0
    )
    verified_mentors = (
        db.query(func.count(MentorProfile.id))
        .join(MentorProfile.user)
        .filter(User.role == "mentor", MentorProfile.verification_status == "verified")
        .scalar() or 0
    )
    pending_partners = (
        db.query(func.count(PartnerProfile.id))
        .join(PartnerProfile.user)
        .filter(User.role == "partner", PartnerProfile.verification_status == "pending")
        .scalar() or 0
    )
    verified_partners = (
        db.query(func.count(PartnerProfile.id))
        .join(PartnerProfile.user)
        .filter(User.role == "partner", PartnerProfile.verification_status == "verified")
        .scalar() or 0
    )

    total_courses = db.query(func.count(Course.id)).scalar() or 0
    total_enrollments = db.query(func.count(Enrollment.id)).scalar() or 0
    total_sessions = db.query(func.count(MentorshipSession.id)).scalar() or 0
    total_certificates = db.query(func.count(CourseCertificate.id)).scalar() or 0
    pending_connections = (
        db.query(func.count(MentorshipRequest.id))
        .filter(MentorshipRequest.status == "pending")
        .scalar() or 0
    )

    gross_rev = db.query(func.coalesce(func.sum(Payment.amount_ngn), 0)).filter(Payment.status == "paid").scalar() or 0
    platform_fee = db.query(func.coalesce(func.sum(Payment.platform_fee_ngn), 0)).filter(Payment.status == "paid").scalar() or 0
    pending_payouts_count = db.query(func.count(PayoutRequest.id)).filter(PayoutRequest.status.in_(["pending", "approved"])).scalar() or 0
    pending_payouts_ngn = db.query(func.coalesce(func.sum(PayoutRequest.amount_ngn), 0)).filter(PayoutRequest.status.in_(["pending", "approved"])).scalar() or 0

    return {
        "total_users": int(total_users),
        "total_mentees": int(total_mentees),
        "total_admins": int(total_admins),
        "blocked_users": int(blocked_users),
        "pending_mentors": int(pending_mentors),
        "verified_mentors": int(verified_mentors),
        "pending_partners": int(pending_partners),
        "verified_partners": int(verified_partners),
        "total_courses": int(total_courses),
        "total_enrollments": int(total_enrollments),
        "total_sessions": int(total_sessions),
        "total_certificates": int(total_certificates),
        "pending_connections": int(pending_connections),
        "gross_revenue_ngn": int(gross_rev),
        "platform_fee_ngn": int(platform_fee),
        "pending_payouts_count": int(pending_payouts_count),
        "pending_payouts_ngn": int(pending_payouts_ngn),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Mentor & Partner Verification Queues (strictly role-scoped)
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/mentors", response_model=list[AdminMentorOut])
def list_mentors_for_admin(
    status: str = Query("pending", description="pending | verified | rejected | all"),
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    """List mentor profiles for verification review (excludes admin accounts)."""
    q = db.query(MentorProfile).join(MentorProfile.user).filter(User.role == "mentor")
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

    mentor = (
        db.query(MentorProfile)
        .join(MentorProfile.user)
        .filter(MentorProfile.id == mentor_id, User.role == "mentor")
        .first()
    )
    if not mentor:
        raise HTTPException(status_code=404, detail="Mentor profile not found")

    mentor.verification_status = new_status
    record_admin_action(
        db,
        current_user.id,
        "verify_mentor",
        "mentor",
        mentor.id,
        f"Set mentor {mentor.user.full_name} ({mentor.user.email}) verification status to '{new_status}'.",
    )
    db.commit()
    db.refresh(mentor)

    if new_status in ("verified", "rejected") and mentor.user_id:
        from notifications import create_notification
        if new_status == "verified":
            create_notification(
                db,
                mentor.user_id,
                "verification",
                "Your MentMinds mentor profile is verified",
                "Congratulations! Your mentor profile has been approved. Mentees can now discover you and send mentorship requests.",
                link="mentor_dashboard.html",
                send_email_alert=True,
                cta_label="Open Mentor Dashboard",
                commit=True,
            )
        else:
            create_notification(
                db,
                mentor.user_id,
                "verification",
                "Mentor profile verification update",
                "Your mentor verification was not approved yet. Update your bio, experience, and LinkedIn URL in Profile for re-review.",
                link="profile.html",
                send_email_alert=True,
                cta_label="Update Profile",
                commit=True,
            )

    return _serialize_mentor(mentor)


@router.get("/partners", response_model=list[AdminPartnerOut])
def list_partners_for_admin(
    status: str = Query("pending", description="pending | verified | rejected | all"),
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    """List partner profiles for verification review."""
    q = db.query(PartnerProfile).join(PartnerProfile.user).filter(User.role == "partner")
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

    partner = (
        db.query(PartnerProfile)
        .join(PartnerProfile.user)
        .filter(PartnerProfile.id == partner_id, User.role == "partner")
        .first()
    )
    if not partner:
        raise HTTPException(status_code=404, detail="Partner profile not found")

    partner.verification_status = new_status
    record_admin_action(
        db,
        current_user.id,
        "verify_partner",
        "partner",
        partner.id,
        f"Set partner {partner.organization_name} verification status to '{new_status}'.",
    )
    db.commit()
    db.refresh(partner)

    if new_status in ("verified", "rejected") and partner.user_id:
        from notifications import create_notification
        create_notification(
            db,
            partner.user_id,
            "verification",
            f"Partner verification {new_status}: {partner.organization_name}",
            (
                "Your partner organization is now verified on MentMinds. You can publish opportunities and review applicants."
                if new_status == "verified"
                else "Your partner verification was not approved yet. Please review your organization details."
            ),
            link="partner_dashboard.html",
            send_email_alert=True,
            cta_label="Open Partner Hub",
            commit=True,
        )

    return _serialize_partner(partner)


# ─────────────────────────────────────────────────────────────────────────────
#  User Moderation, Role Management & Manual Email Verification
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/users", response_model=list[AdminUserOut])
def list_users_for_admin(
    role: str = Query("all", description="all | mentee | mentor | partner | admin"),
    status: str = Query("all", description="all | active | blocked"),
    search: Optional[str] = Query(None, description="Search by name or email"),
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    """List platform users (mentors, mentees, partners, admins) for account moderation."""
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

    rows = q.order_by(User.created_at.desc()).limit(250).all()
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
    record_admin_action(
        db,
        current_user.id,
        "unblock_user" if target.is_active else "block_user",
        "user",
        target.id,
        f"{'Unblocked' if target.is_active else 'Blocked'} {target.full_name} ({target.email}, role={target.role}).",
    )
    db.commit()
    db.refresh(target)
    return _serialize_admin_user(target)


@router.patch("/users/{user_id}/role", response_model=AdminUserOut)
def update_user_role(
    user_id: int,
    payload: UserRoleUpdateBody,
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    """Change a user's role safely; cleans up pending mentor requests if promoted to admin."""
    new_role = payload.role.strip().lower()
    if new_role not in VALID_ROLES:
        raise HTTPException(status_code=400, detail="Role must be mentee, mentor, partner, or admin")

    target = db.query(User).filter(User.id == user_id).first()
    if not target:
        raise HTTPException(status_code=404, detail="User not found")

    if target.id == current_user.id and new_role != "admin":
        raise HTTPException(status_code=400, detail="You cannot remove your own admin role")

    prev_role = target.role
    target.role = new_role

    if new_role == "mentee" and not target.mentee_profile:
        db.add(MenteeProfile(user_id=target.id))
    elif new_role == "mentor" and not target.mentor_profile:
        db.add(MentorProfile(user_id=target.id, verification_status="verified"))
    elif new_role == "partner" and not target.partner_profile:
        db.add(PartnerProfile(user_id=target.id, organization_name=target.full_name or "Partner Org", verification_status="verified"))
    elif new_role == "admin":
        # Decline any stale pending mentorship requests so mentees aren't stuck waiting on an admin
        if target.mentor_profile:
            from mentors import MentorshipRequest
            db.query(MentorshipRequest).filter(
                MentorshipRequest.mentor_id == target.mentor_profile.id,
                MentorshipRequest.status == "pending",
            ).update({"status": "declined"}, synchronize_session=False)

    record_admin_action(
        db,
        current_user.id,
        "change_role",
        "user",
        target.id,
        f"Changed {target.full_name} ({target.email}) role from '{prev_role}' to '{new_role}'.",
    )
    db.commit()
    db.refresh(target)
    return _serialize_admin_user(target)


@router.patch("/users/{user_id}/verify-email", response_model=AdminUserOut)
def admin_verify_user_email(
    user_id: int,
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    """Manually mark a user's email address as verified (helpful if institutional email blocked verification mail)."""
    target = db.query(User).filter(User.id == user_id).first()
    if not target:
        raise HTTPException(status_code=404, detail="User not found")

    target.is_verified = True
    target.verification_token = None
    target.verification_token_expires = None
    record_admin_action(
        db,
        current_user.id,
        "verify_email",
        "user",
        target.id,
        f"Manually verified email for {target.full_name} ({target.email}).",
    )
    db.commit()
    db.refresh(target)
    return _serialize_admin_user(target)


# ─────────────────────────────────────────────────────────────────────────────
#  Content Moderation (Courses, Opportunities & Community Forum)
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/courses")
def admin_list_courses(
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    from classrooms import Course
    rows = db.query(Course).order_by(Course.created_at.desc()).limit(200).all()
    return [
        {
            "id": c.id,
            "title": c.title,
            "instructor_name": c.instructor_name or (c.creator.full_name if c.creator else "Unknown"),
            "category": c.category,
            "class_format": c.class_format or "self_paced",
            "is_paid": bool(c.is_paid),
            "price_ngn": int(c.price_ngn or 0),
            "enrolled_count": len(c.enrollments or []),
            "is_published": bool(c.is_published),
            "created_at": c.created_at,
        }
        for c in rows
    ]


@router.patch("/courses/{course_id}/publish")
def admin_toggle_course_publish(
    course_id: int,
    payload: PublishUpdateBody,
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    from classrooms import Course
    course = db.query(Course).filter(Course.id == course_id).first()
    if not course:
        raise HTTPException(status_code=404, detail="Course not found")
    course.is_published = bool(payload.is_published)
    record_admin_action(
        db,
        current_user.id,
        "moderate_course",
        "course",
        course.id,
        f"{'Published' if course.is_published else 'Unpublished'} course '{course.title}'.",
    )
    db.commit()
    return {"id": course.id, "title": course.title, "is_published": bool(course.is_published)}


@router.delete("/courses/{course_id}")
def admin_delete_course(
    course_id: int,
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    from certificates import CourseCertificate
    from classrooms import (
        Assignment,
        AssignmentSubmission,
        Course,
        CoursePost,
        CourseReview,
        Enrollment,
        LessonProgress,
        Module,
        Quiz,
        QuizAttempt,
    )
    course = db.query(Course).filter(Course.id == course_id).first()
    if not course:
        raise HTTPException(status_code=404, detail="Course not found")

    title = course.title
    mod_ids = [m.id for m in db.query(Module.id).filter(Module.course_id == course_id).all()]
    if mod_ids:
        db.query(LessonProgress).filter(LessonProgress.module_id.in_(mod_ids)).delete(synchronize_session=False)
    assign_ids = [a.id for a in db.query(Assignment.id).filter(Assignment.course_id == course_id).all()]
    if assign_ids:
        db.query(AssignmentSubmission).filter(AssignmentSubmission.assignment_id.in_(assign_ids)).delete(synchronize_session=False)
    quiz_ids = [q.id for q in db.query(Quiz.id).filter(Quiz.course_id == course_id).all()]
    if quiz_ids:
        db.query(QuizAttempt).filter(QuizAttempt.quiz_id.in_(quiz_ids)).delete(synchronize_session=False)

    db.query(Assignment).filter(Assignment.course_id == course_id).delete(synchronize_session=False)
    db.query(Quiz).filter(Quiz.course_id == course_id).delete(synchronize_session=False)
    db.query(CoursePost).filter(CoursePost.course_id == course_id).delete(synchronize_session=False)
    db.query(CourseReview).filter(CourseReview.course_id == course_id).delete(synchronize_session=False)
    db.query(CourseCertificate).filter(CourseCertificate.course_id == course_id).delete(synchronize_session=False)
    db.query(Enrollment).filter(Enrollment.course_id == course_id).delete(synchronize_session=False)
    db.query(Module).filter(Module.course_id == course_id).delete(synchronize_session=False)
    db.delete(course)
    record_admin_action(
        db,
        current_user.id,
        "delete_course",
        "course",
        course_id,
        f"Deleted course '{title}'.",
    )
    db.commit()
    return {"message": f"Course '{title}' deleted"}


@router.get("/opportunities")
def admin_list_opportunities(
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    from opportunities import Opportunity
    rows = db.query(Opportunity).order_by(Opportunity.created_at.desc()).limit(200).all()
    return [
        {
            "id": o.id,
            "title": o.title,
            "organization": o.organization,
            "type": o.type,
            "location": o.location,
            "is_active": bool(o.is_active),
            "applications_count": len(o.applications or []),
            "created_at": o.created_at,
        }
        for o in rows
    ]


@router.patch("/opportunities/{opp_id}/status")
def admin_toggle_opportunity_status(
    opp_id: int,
    payload: OpportunityStatusBody,
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    from opportunities import Opportunity
    opp = db.query(Opportunity).filter(Opportunity.id == opp_id).first()
    if not opp:
        raise HTTPException(status_code=404, detail="Opportunity not found")
    opp.is_active = bool(payload.is_active)
    record_admin_action(
        db,
        current_user.id,
        "moderate_opportunity",
        "opportunity",
        opp.id,
        f"{'Reopened' if opp.is_active else 'Closed'} opportunity '{opp.title}' ({opp.organization}).",
    )
    db.commit()
    return {"id": opp.id, "title": opp.title, "is_active": bool(opp.is_active)}


@router.get("/forum")
def admin_list_forum_topics(
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    from forum import ForumTopic
    rows = db.query(ForumTopic).order_by(ForumTopic.created_at.desc()).limit(150).all()
    return [
        {
            "id": t.id,
            "title": t.title,
            "category": t.category,
            "author_name": t.author.full_name if t.author else "Unknown",
            "author_email": t.author.email if t.author else "",
            "replies_count": len(t.replies or []),
            "is_pinned": bool(t.is_pinned),
            "created_at": t.created_at,
        }
        for t in rows
    ]


@router.delete("/forum/{topic_id}")
def admin_delete_forum_topic(
    topic_id: int,
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    from forum import ForumLike, ForumReply, ForumTopic
    topic = db.query(ForumTopic).filter(ForumTopic.id == topic_id).first()
    if not topic:
        raise HTTPException(status_code=404, detail="Forum topic not found")
    title = topic.title
    db.query(ForumReply).filter(ForumReply.topic_id == topic_id).delete(synchronize_session=False)
    db.query(ForumLike).filter(ForumLike.topic_id == topic_id).delete(synchronize_session=False)
    db.delete(topic)
    record_admin_action(
        db,
        current_user.id,
        "delete_forum_topic",
        "forum_topic",
        topic_id,
        f"Deleted forum topic '{title}'.",
    )
    db.commit()
    return {"message": f"Topic '{title}' deleted"}


# ─────────────────────────────────────────────────────────────────────────────
#  Platform Broadcast Announcements & Audit Logs
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/announcements")
def broadcast_announcement(
    payload: BroadcastAnnouncementBody,
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    """Send an in-app (and optional email) announcement to active users by role."""
    from notifications import create_notification

    q = db.query(User).filter(User.is_active == True)
    if payload.audience != "all":
        q = q.filter(User.role == payload.audience)
    recipients = q.limit(1000).all()

    sent = 0
    for u in recipients:
        if u.id == current_user.id:
            continue
        create_notification(
            db,
            u.id,
            "announcement",
            payload.title.strip(),
            payload.message.strip(),
            link=(payload.link or "").strip() or None,
            send_email_alert=bool(payload.send_email),
            cta_label="Open MentMinds",
            commit=False,
        )
        sent += 1

    record_admin_action(
        db,
        current_user.id,
        "broadcast_announcement",
        "announcement",
        None,
        f"Broadcast '{payload.title.strip()}' to {sent} user(s) (audience={payload.audience}, email={payload.send_email}).",
    )
    db.commit()
    return {"message": f"Announcement sent to {sent} user(s).", "recipients": sent}


@router.get("/audit-logs", response_model=list[AuditLogOut])
def list_audit_logs(
    limit: int = Query(60, ge=1, le=200),
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(AdminAuditLog)
        .order_by(AdminAuditLog.created_at.desc(), AdminAuditLog.id.desc())
        .limit(limit)
        .all()
    )
    return [
        AuditLogOut(
            id=r.id,
            admin_id=r.admin_id,
            admin_name=r.admin.full_name if r.admin else "Admin",
            action=r.action,
            target_type=r.target_type,
            target_id=r.target_id,
            summary=r.summary,
            created_at=r.created_at,
        )
        for r in rows
    ]


# ─────────────────────────────────────────────────────────────────────────────
#  CSV Exports (Users, Payments, Payouts, Courses)
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/export/{kind}")
def export_admin_csv(
    kind: str,
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    kind_norm = kind.strip().lower()
    buf = io.StringIO()
    writer = csv.writer(buf)

    if kind_norm == "users":
        writer.writerow(["ID", "Full Name", "Email", "Role", "Email Verified", "Active", "Created At"])
        for u in db.query(User).order_by(User.created_at.desc()).all():
            writer.writerow([u.id, u.full_name, u.email, u.role, u.is_verified, u.is_active, u.created_at])
    elif kind_norm == "payments":
        from payments import Payment
        writer.writerow(["ID", "Reference", "Item Type", "Item Title", "Amount NGN", "Platform Fee NGN", "Mentor Share NGN", "Status", "Paid At"])
        for p in db.query(Payment).order_by(Payment.created_at.desc()).all():
            writer.writerow([p.id, p.reference, p.item_type, p.item_title, p.amount_ngn, p.platform_fee_ngn, p.mentor_payout_ngn, p.status, p.paid_at])
    elif kind_norm == "payouts":
        from payments import PayoutRequest
        writer.writerow(["ID", "Mentor", "Email", "Amount NGN", "Bank", "Account Number", "Account Name", "Status", "Reference", "Created At"])
        for pr in db.query(PayoutRequest).order_by(PayoutRequest.created_at.desc()).all():
            writer.writerow([
                pr.id,
                pr.mentor.full_name if pr.mentor else "",
                pr.mentor.email if pr.mentor else "",
                pr.amount_ngn,
                pr.bank_name,
                pr.account_number,
                pr.account_name,
                pr.status,
                pr.reference or "",
                pr.created_at,
            ])
    elif kind_norm == "courses":
        from classrooms import Course
        writer.writerow(["ID", "Title", "Instructor", "Category", "Format", "Paid", "Price NGN", "Enrolled", "Published", "Created At"])
        for c in db.query(Course).order_by(Course.created_at.desc()).all():
            writer.writerow([c.id, c.title, c.instructor_name, c.category, c.class_format, c.is_paid, c.price_ngn, len(c.enrollments or []), c.is_published, c.created_at])
    else:
        raise HTTPException(status_code=400, detail="Export kind must be users, payments, payouts, or courses")

    buf.seek(0)
    filename = f"mentminds-{kind_norm}.csv"
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
