"""
Verifiable Course Completion Certificates (Phase 5)
POST /certificates/course/{course_id}/claim - claim or retrieve certificate once eligible
GET  /certificates/me                       - list my earned certificates
GET  /certificates/verify/{code}            - PUBLIC endpoint to verify a certificate code
"""
from datetime import datetime, timezone
from typing import Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Session, relationship
from sqlalchemy.sql import func

from classrooms import Course, Enrollment, Module, Quiz, QuizAttempt
from database import Base, get_db
from dependencies import get_current_user
from models import User

router = APIRouter(prefix="/certificates", tags=["Certificates"])


class CourseCertificate(Base):
    __tablename__ = "course_certificates"
    __table_args__ = (
        UniqueConstraint("user_id", "course_id", name="uq_user_course_certificate"),
    )

    id               = Column(Integer, primary_key=True, index=True)
    user_id          = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    course_id        = Column(Integer, ForeignKey("courses.id"), nullable=False, index=True)
    certificate_code = Column(String(40), unique=True, nullable=False, index=True)
    student_name     = Column(String(255), nullable=False)
    course_title     = Column(String(255), nullable=False)
    instructor_name  = Column(String(255), nullable=True)
    issued_at        = Column(DateTime(timezone=True), server_default=func.now())

    student = relationship("User", foreign_keys=[user_id])
    course  = relationship("Course", foreign_keys=[course_id])


class CertificateOut(BaseModel):
    id: int
    certificate_code: str
    course_id: int
    course_title: str
    student_name: str
    instructor_name: Optional[str] = None
    issued_at: Optional[datetime] = None


def _serialize(c: CourseCertificate) -> CertificateOut:
    return CertificateOut(
        id=c.id,
        certificate_code=c.certificate_code,
        course_id=c.course_id,
        course_title=c.course_title,
        student_name=c.student_name,
        instructor_name=c.instructor_name,
        issued_at=c.issued_at,
    )


def evaluate_certificate_eligibility(db: Session, user_id: int, course_id: int) -> tuple[bool, str]:
    """Check whether an enrolled mentee has completed all modules and passed published course quizzes."""
    enrollment = db.query(Enrollment).filter(
        Enrollment.user_id == user_id,
        Enrollment.course_id == course_id,
    ).first()
    if not enrollment:
        return False, "You must be enrolled in this course to earn a certificate."

    module_count = db.query(Module).filter(Module.course_id == course_id).count()
    published_quizzes = db.query(Quiz).filter(
        Quiz.course_id == course_id,
        Quiz.is_published == True,
    ).all()

    if module_count > 0 and (enrollment.progress or 0) < 100:
        return False, f"Complete all course modules first ({enrollment.progress or 0}% completed)."

    if published_quizzes:
        missing_titles = []
        for q in published_quizzes:
            passed = db.query(QuizAttempt).filter(
                QuizAttempt.quiz_id == q.id,
                QuizAttempt.user_id == user_id,
                QuizAttempt.passed == True,
            ).first()
            if not passed:
                missing_titles.append(q.title)
        if missing_titles:
            return False, f"Pass all course quizzes to unlock your certificate (remaining: {', '.join(missing_titles[:3])})."

    if module_count == 0 and not published_quizzes and (enrollment.progress or 0) < 100 and enrollment.completed_at is None:
        return False, "Complete the course requirements to unlock your certificate."

    return True, "Eligible"


def issue_certificate_if_eligible(
    db: Session,
    user: User,
    course: Course,
    *,
    notify: bool = True,
) -> Optional[CourseCertificate]:
    """Idempotently issue a verifiable course certificate if the mentee meets requirements."""
    existing = db.query(CourseCertificate).filter(
        CourseCertificate.user_id == user.id,
        CourseCertificate.course_id == course.id,
    ).first()
    if existing:
        return existing

    eligible, _ = evaluate_certificate_eligibility(db, user.id, course.id)
    if not eligible:
        return None

    year = datetime.now(timezone.utc).year
    code = f"MM-CERT-{year}-{uuid4().hex[:8].upper()}"
    cert = CourseCertificate(
        user_id=user.id,
        course_id=course.id,
        certificate_code=code,
        student_name=user.full_name or "MentMinds Learner",
        course_title=course.title,
        instructor_name=course.instructor_name or "MentMinds Mentor",
    )
    db.add(cert)
    db.commit()
    db.refresh(cert)

    if notify:
        from notifications import create_notification
        create_notification(
            db,
            user.id,
            "certificate",
            f"Certificate earned: {course.title}",
            f"Congratulations! Your verifiable certificate ({cert.certificate_code}) is ready to download or share on LinkedIn.",
            link=f"verify.html?code={cert.certificate_code}",
            send_email_alert=True,
            cta_label="View Certificate",
            commit=True,
        )

    return cert


@router.get("/me", response_model=list[CertificateOut])
def my_certificates(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(CourseCertificate)
        .filter(CourseCertificate.user_id == current_user.id)
        .order_by(CourseCertificate.issued_at.desc())
        .all()
    )
    return [_serialize(r) for r in rows]


@router.get("/course/{course_id}")
def course_certificate_status(
    course_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return current user's certificate or eligibility status for a course."""
    existing = db.query(CourseCertificate).filter(
        CourseCertificate.user_id == current_user.id,
        CourseCertificate.course_id == course_id,
    ).first()
    if existing:
        return {
            "earned": True,
            "eligible": True,
            "reason": "Certificate issued",
            "certificate": _serialize(existing),
        }

    eligible, reason = evaluate_certificate_eligibility(db, current_user.id, course_id)
    return {
        "earned": False,
        "eligible": eligible,
        "reason": reason,
        "certificate": None,
    }


@router.post("/course/{course_id}/claim", response_model=CertificateOut, status_code=status.HTTP_201_CREATED)
def claim_course_certificate(
    course_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    course = db.query(Course).filter(Course.id == course_id).first()
    if not course:
        raise HTTPException(status_code=404, detail="Course not found")

    existing = db.query(CourseCertificate).filter(
        CourseCertificate.user_id == current_user.id,
        CourseCertificate.course_id == course_id,
    ).first()
    if existing:
        return _serialize(existing)

    eligible, reason = evaluate_certificate_eligibility(db, current_user.id, course_id)
    if not eligible:
        raise HTTPException(status_code=400, detail=reason)

    cert = issue_certificate_if_eligible(db, current_user, course, notify=True)
    if not cert:
        raise HTTPException(status_code=400, detail="Certificate could not be issued yet")
    return _serialize(cert)


@router.get("/verify/{certificate_code}")
def verify_certificate_public(
    certificate_code: str,
    db: Session = Depends(get_db),
):
    """Public unauthenticated endpoint so employers or peers can verify a MentMinds certificate."""
    code = (certificate_code or "").strip().upper()
    cert = db.query(CourseCertificate).filter(CourseCertificate.certificate_code == code).first()
    if not cert:
        raise HTTPException(status_code=404, detail="Certificate code not found")

    return {
        "valid": True,
        "certificate": _serialize(cert),
    }
