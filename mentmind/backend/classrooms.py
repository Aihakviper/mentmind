"""
Learning Classrooms routes
GET  /classrooms                  - list all courses
GET  /classrooms/{id}             - course detail + modules
POST /classrooms/{id}/enroll      - enroll in a course
POST /classrooms/{id}/progress    - update lesson progress
GET  /classrooms/my               - my enrolled courses
POST /classrooms                  - create a course (mentors/admins)
GET  /classrooms/assignments      - list assignments
POST /classrooms/assignments      - create assignment (mentors/admins)
GET  /classrooms/quizzes          - list quizzes
POST /classrooms/quizzes          - create quiz (mentors/admins)
"""
from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile, status
from sqlalchemy import Column, Integer, String, Text, Boolean, ForeignKey, DateTime, Numeric, JSON, UniqueConstraint
from sqlalchemy.orm import Session, relationship
from sqlalchemy.sql import func
from pydantic import BaseModel, Field
from typing import Any, Optional
from datetime import datetime, timezone
from decouple import config

from database import Base, get_db
from models import MenteeProfile, User
from dependencies import get_current_user
from storage import save_upload

router = APIRouter(prefix="/classrooms", tags=["Learning Classrooms"])

ALLOWED_VIDEO_TYPES = {
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/ogg": ".ogv",
    "video/quicktime": ".mov",
}
MAX_VIDEO_BYTES = 200 * 1024 * 1024


# ─────────────────────────────────────────────────────────────────────────────
#  DB Models (defined here to keep things simple)
# ─────────────────────────────────────────────────────────────────────────────

class Course(Base):
    __tablename__ = "courses"
    id              = Column(Integer, primary_key=True, index=True)
    created_by      = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    title           = Column(String(255), nullable=False)
    description     = Column(Text)
    category        = Column(String(100))           # Design | Engineering | Marketing …
    level           = Column(String(20))            # beginner | intermediate | advanced
    thumbnail       = Column(String)
    duration_hours  = Column(Numeric(4, 1), default=0)
    total_modules   = Column(Integer, default=0)
    instructor_name = Column(String(255))
    instructor_bio  = Column(Text)
    class_format    = Column(String(20), nullable=False, default="self_paced")  # self_paced | live
    is_paid         = Column(Boolean, nullable=False, default=False)
    price_ngn       = Column(Integer, nullable=False, default=0)
    scheduled_at    = Column(DateTime(timezone=True), nullable=True)
    meeting_link    = Column(String(500), nullable=True)
    max_seats       = Column(Integer, nullable=True)
    is_published    = Column(Boolean, default=True)
    created_at      = Column(DateTime(timezone=True), server_default=func.now())

    modules     = relationship("Module", back_populates="course", order_by="Module.order")
    enrollments = relationship("Enrollment", back_populates="course")
    creator     = relationship("User")


class Module(Base):
    __tablename__ = "modules"
    id          = Column(Integer, primary_key=True, index=True)
    course_id   = Column(Integer, ForeignKey("courses.id"), nullable=False)
    title       = Column(String(255), nullable=False)
    description = Column(Text)
    video_url   = Column(String)
    duration_minutes = Column(Integer, default=0)
    order       = Column(Integer, default=0)

    course      = relationship("Course", back_populates="modules")
    progress    = relationship("LessonProgress", back_populates="module")


class Enrollment(Base):
    __tablename__ = "enrollments"
    id          = Column(Integer, primary_key=True, index=True)
    user_id     = Column(Integer, ForeignKey("users.id"), nullable=False)
    course_id   = Column(Integer, ForeignKey("courses.id"), nullable=False)
    progress    = Column(Integer, default=0)        # 0-100 %
    enrolled_at = Column(DateTime(timezone=True), server_default=func.now())
    completed_at = Column(DateTime(timezone=True), nullable=True)

    course      = relationship("Course", back_populates="enrollments")
    user        = relationship("User")


class LessonProgress(Base):
    __tablename__ = "lesson_progress"
    id          = Column(Integer, primary_key=True, index=True)
    user_id     = Column(Integer, ForeignKey("users.id"), nullable=False)
    module_id   = Column(Integer, ForeignKey("modules.id"), nullable=False)
    completed   = Column(Boolean, default=False)
    watch_time  = Column(Integer, default=0)        # seconds watched
    updated_at  = Column(DateTime(timezone=True), onupdate=func.now(), server_default=func.now())

    module      = relationship("Module", back_populates="progress")


class Assignment(Base):
    __tablename__ = "assignments"

    id          = Column(Integer, primary_key=True, index=True)
    created_by  = Column(Integer, ForeignKey("users.id"), nullable=False)
    course_id   = Column(Integer, ForeignKey("courses.id"), nullable=True)
    title       = Column(String(255), nullable=False)
    instructions = Column(Text, nullable=True)
    due_at      = Column(DateTime(timezone=True), nullable=True)
    points      = Column(Integer, default=100)
    is_published = Column(Boolean, default=True)
    created_at  = Column(DateTime(timezone=True), server_default=func.now())

    creator = relationship("User")
    course  = relationship("Course")


class Quiz(Base):
    __tablename__ = "quizzes"

    id          = Column(Integer, primary_key=True, index=True)
    created_by  = Column(Integer, ForeignKey("users.id"), nullable=False)
    course_id   = Column(Integer, ForeignKey("courses.id"), nullable=True)
    title       = Column(String(255), nullable=False)
    description = Column(Text, nullable=True)
    questions   = Column(JSON, default=list)
    time_limit_minutes = Column(Integer, default=10)
    max_attempts = Column(Integer, nullable=False, default=1)
    show_answers = Column(Boolean, nullable=False, default=False)
    extra_attempts_by_user = Column(JSON, nullable=False, default=dict)
    is_published = Column(Boolean, default=True)
    created_at  = Column(DateTime(timezone=True), server_default=func.now())

    creator = relationship("User")
    course  = relationship("Course")


class AssignmentSubmission(Base):
    __tablename__ = "assignment_submissions"
    __table_args__ = (
        UniqueConstraint("assignment_id", "user_id", name="uq_assignment_user_submission"),
    )

    id              = Column(Integer, primary_key=True, index=True)
    assignment_id   = Column(Integer, ForeignKey("assignments.id"), nullable=False, index=True)
    user_id         = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    submission_text = Column(Text, nullable=True)
    submission_url  = Column(String(500), nullable=True)
    status          = Column(String(20), nullable=False, default="submitted")  # submitted | graded | needs_revision
    score           = Column(Integer, nullable=True)
    feedback        = Column(Text, nullable=True)
    graded_by       = Column(Integer, ForeignKey("users.id"), nullable=True)
    submitted_at    = Column(DateTime(timezone=True), server_default=func.now())
    graded_at       = Column(DateTime(timezone=True), nullable=True)

    assignment = relationship("Assignment")
    student    = relationship("User", foreign_keys=[user_id])


class QuizAttempt(Base):
    __tablename__ = "quiz_attempts"

    id              = Column(Integer, primary_key=True, index=True)
    quiz_id         = Column(Integer, ForeignKey("quizzes.id"), nullable=False, index=True)
    user_id         = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    answers         = Column(JSON, default=list)
    score           = Column(Integer, nullable=False, default=0)  # 0-100 %
    correct_count   = Column(Integer, nullable=False, default=0)
    total_questions = Column(Integer, nullable=False, default=0)
    passed          = Column(Boolean, nullable=False, default=False)
    submitted_at    = Column(DateTime(timezone=True), server_default=func.now())

    quiz    = relationship("Quiz")
    student = relationship("User", foreign_keys=[user_id])


class CoursePost(Base):
    __tablename__ = "course_posts"

    id              = Column(Integer, primary_key=True, index=True)
    course_id       = Column(Integer, ForeignKey("courses.id"), nullable=False, index=True)
    user_id         = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    module_id       = Column(Integer, ForeignKey("modules.id"), nullable=True)
    content         = Column(Text, nullable=False)
    is_announcement = Column(Boolean, nullable=False, default=False)
    created_at      = Column(DateTime(timezone=True), server_default=func.now())

    course = relationship("Course")
    author = relationship("User")


class CourseReview(Base):
    __tablename__ = "course_reviews"
    __table_args__ = (
        UniqueConstraint("course_id", "user_id", name="uq_course_user_review"),
    )

    id          = Column(Integer, primary_key=True, index=True)
    course_id   = Column(Integer, ForeignKey("courses.id"), nullable=False, index=True)
    user_id     = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    rating      = Column(Integer, nullable=False)  # 1-5
    review_text = Column(Text, nullable=True)
    created_at  = Column(DateTime(timezone=True), server_default=func.now())
    updated_at  = Column(DateTime(timezone=True), onupdate=func.now(), server_default=func.now())

    course = relationship("Course")
    user   = relationship("User")


# ─────────────────────────────────────────────────────────────────────────────
#  Pydantic schemas
# ─────────────────────────────────────────────────────────────────────────────

class ModuleOut(BaseModel):
    id: int
    title: str
    description: Optional[str]
    video_url: Optional[str]
    duration_minutes: int
    order: int
    completed: bool = False

    class Config:
        from_attributes = True


class CourseCard(BaseModel):
    id: int
    created_by: Optional[int] = None
    title: str
    description: Optional[str]
    category: Optional[str]
    level: Optional[str]
    thumbnail: Optional[str]
    duration_hours: float
    total_modules: int
    instructor_name: Optional[str]
    class_format: str = "self_paced"
    is_paid: bool = False
    price_ngn: int = 0
    scheduled_at: Optional[datetime] = None
    meeting_link: Optional[str] = None
    max_seats: Optional[int] = None
    enrolled_count: int = 0
    is_published: bool = True
    is_enrolled: bool = False
    progress: int = 0
    avg_rating: float = 0.0
    review_count: int = 0

    class Config:
        from_attributes = True


class CourseDetail(CourseCard):
    instructor_bio: Optional[str]
    modules: list[ModuleOut] = []


class EnrollResponse(BaseModel):
    message: str
    course_id: int
    enrolled_at: datetime


class ProgressUpdate(BaseModel):
    module_id: int
    completed: bool
    watch_time: int = Field(default=0, ge=0)


class ProgressResponse(BaseModel):
    message: str
    course_progress: int


class ModuleCreate(BaseModel):
    title: str = Field(min_length=1, max_length=255)
    description: Optional[str] = None
    video_url: Optional[str] = None
    duration_minutes: int = Field(default=0, ge=0)


class CoursePostCreate(BaseModel):
    content: str = Field(min_length=1, max_length=4000)
    module_id: Optional[int] = None
    is_announcement: bool = False


class CoursePostOut(BaseModel):
    id: int
    course_id: int
    user_id: int
    author_name: str
    author_role: str
    module_id: Optional[int]
    content: str
    is_announcement: bool
    created_at: Optional[datetime]


class CourseReviewCreate(BaseModel):
    rating: int = Field(ge=1, le=5)
    review_text: Optional[str] = Field(default=None, max_length=2000)


class CourseReviewOut(BaseModel):
    id: int
    course_id: int
    user_id: int
    student_name: str
    rating: int
    review_text: Optional[str]
    created_at: Optional[datetime]


class CourseCreate(BaseModel):
    title: str = Field(min_length=1, max_length=255)
    description: Optional[str] = None
    category: Optional[str] = "General"
    level: str = Field(default="beginner", pattern="^(beginner|intermediate|advanced)$")
    thumbnail: Optional[str] = None
    duration_hours: Optional[float] = None
    instructor_bio: Optional[str] = None
    class_format: str = Field(default="self_paced", pattern="^(self_paced|live)$")
    is_paid: bool = False
    price_ngn: int = Field(default=0, ge=0, le=5000000)
    scheduled_at: Optional[datetime] = None
    meeting_link: Optional[str] = Field(default=None, max_length=500)
    max_seats: Optional[int] = Field(default=None, ge=1, le=5000)
    is_published: bool = True
    modules: list[ModuleCreate] = Field(default_factory=list)


class CourseUpdate(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=255)
    description: Optional[str] = None
    category: Optional[str] = None
    level: Optional[str] = Field(default=None, pattern="^(beginner|intermediate|advanced)$")
    thumbnail: Optional[str] = None
    duration_hours: Optional[float] = Field(default=None, ge=0)
    instructor_bio: Optional[str] = None
    class_format: Optional[str] = Field(default=None, pattern="^(self_paced|live)$")
    is_paid: Optional[bool] = None
    price_ngn: Optional[int] = Field(default=None, ge=0, le=5000000)
    scheduled_at: Optional[datetime] = None
    meeting_link: Optional[str] = Field(default=None, max_length=500)
    max_seats: Optional[int] = Field(default=None, ge=1, le=5000)
    is_published: Optional[bool] = None


class AssignmentCreate(BaseModel):
    title: str = Field(min_length=1, max_length=255)
    instructions: Optional[str] = None
    course_id: Optional[int] = None
    due_at: Optional[datetime] = None
    points: int = Field(default=100, ge=1)
    is_published: bool = True


class AssignmentUpdate(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=255)
    instructions: Optional[str] = None
    course_id: Optional[int] = None
    due_at: Optional[datetime] = None
    points: Optional[int] = Field(default=None, ge=1)
    is_published: Optional[bool] = None


class AssignmentOut(BaseModel):
    id: int
    title: str
    instructions: Optional[str]
    course_id: Optional[int]
    due_at: Optional[datetime]
    points: int
    is_published: bool
    created_at: datetime

    class Config:
        from_attributes = True


class QuizCreate(BaseModel):
    title: str = Field(min_length=1, max_length=255)
    description: Optional[str] = None
    course_id: Optional[int] = None
    questions: list[dict] = Field(default_factory=list)
    time_limit_minutes: int = Field(default=10, ge=1, le=300)
    max_attempts: int = Field(default=1, ge=1, le=20)
    show_answers: bool = False
    is_published: bool = True


class QuizUpdate(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=255)
    description: Optional[str] = None
    course_id: Optional[int] = None
    questions: Optional[list[dict]] = None
    time_limit_minutes: Optional[int] = Field(default=None, ge=1, le=300)
    max_attempts: Optional[int] = Field(default=None, ge=1, le=20)
    show_answers: Optional[bool] = None
    is_published: Optional[bool] = None


class QuizOut(BaseModel):
    id: int
    title: str
    description: Optional[str]
    course_id: Optional[int]
    questions: list[dict]
    time_limit_minutes: int
    max_attempts: int = 1
    show_answers: bool = False
    attempts_used: int = 0
    effective_max_attempts: int = 1
    attempts_remaining: Optional[int] = None
    answers_unlocked: bool = False
    is_published: bool
    created_at: datetime

    class Config:
        from_attributes = True


class AssignmentSubmitRequest(BaseModel):
    submission_text: Optional[str] = Field(default=None, max_length=10000)
    submission_url: Optional[str] = Field(default=None, max_length=500)


class AssignmentGradeRequest(BaseModel):
    score: int = Field(ge=0, le=1000)
    feedback: Optional[str] = Field(default=None, max_length=3000)
    status: str = Field(default="graded", pattern="^(graded|needs_revision)$")


class AssignmentSubmissionOut(BaseModel):
    id: int
    assignment_id: int
    user_id: int
    student_name: str
    student_email: str
    submission_text: Optional[str]
    submission_url: Optional[str]
    status: str
    score: Optional[int]
    feedback: Optional[str]
    submitted_at: Optional[datetime]
    graded_at: Optional[datetime]


class QuizAttemptRequest(BaseModel):
    answers: list[Any] = Field(default_factory=list)


class QuizAttemptOut(BaseModel):
    id: int
    quiz_id: int
    user_id: int
    student_name: str
    answers: list[Any]
    score: int
    correct_count: int
    total_questions: int
    passed: bool
    submitted_at: Optional[datetime]
    breakdown: list[dict] = Field(default_factory=list)
    answers_unlocked: bool = False
    attempts_used: int = 0
    effective_max_attempts: int = 1


def require_mentor_or_admin(current_user: User):
    if current_user.role.lower() not in ["mentor", "admin"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only mentors and admins can perform this action",
        )


def require_mentee(current_user: User):
    if current_user.role.lower() != "mentee":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Classrooms are only available to mentees",
        )


def owned_course_or_404(db: Session, course_id: int, current_user: User) -> Course:
    query = db.query(Course).filter(Course.id == course_id)
    if current_user.role.lower() != "admin":
        query = query.filter(Course.created_by == current_user.id)
    course = query.first()
    if not course:
        raise HTTPException(status_code=404, detail="Course not found or not owned by you")
    return course


def owned_record_or_404(db: Session, model, record_id: int, current_user: User):
    query = db.query(model).filter(model.id == record_id)
    if current_user.role.lower() != "admin":
        query = query.filter(model.created_by == current_user.id)
    record = query.first()
    if not record:
        raise HTTPException(status_code=404, detail="Record not found or not owned by you")
    return record


@router.post("/videos")
async def upload_module_video(
    request: Request,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
):
    """Upload a module video to Supabase Storage (or local fallback) and return its URL."""
    require_mentor_or_admin(current_user)
    saved = await save_upload(
        file,
        folder="videos",
        allowed_types=ALLOWED_VIDEO_TYPES,
        max_bytes=MAX_VIDEO_BYTES,
        request=request,
        invalid_type_detail="Upload an MP4, WebM, OGG, or MOV video file",
    )
    return {
        "message": "Video uploaded",
        "video_url": saved["file_url"],
        "file_name": saved["file_name"],
        "content_type": saved["content_type"],
        "size_bytes": saved["size_bytes"],
        "storage": saved["storage"],
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Seed helper — creates sample courses if DB is empty
# ─────────────────────────────────────────────────────────────────────────────

def seed_courses_if_empty(db: Session):
    if db.query(Course).count() > 0:
        return

    sample = [
        {
            "title": "UI/UX Foundations",
            "description": "Master the fundamentals of user interface and experience design. Learn Figma, design systems, and user research.",
            "category": "Design", "level": "beginner",
            "duration_hours": 12.5, "total_modules": 8,
            "instructor_name": "Sarah Jenkins",
            "instructor_bio": "Senior Product Designer at Google with 10+ years experience.",
            "thumbnail": None,
        },
        {
            "title": "Advanced Prototyping",
            "description": "Build high-fidelity interactive prototypes using Figma and Framer. Learn animation principles and micro-interactions.",
            "category": "Design", "level": "intermediate",
            "duration_hours": 8.0, "total_modules": 6,
            "instructor_name": "Marcus Chen",
            "instructor_bio": "Engineering Manager at Google specializing in design tooling.",
            "thumbnail": None,
        },
        {
            "title": "React for Designers",
            "description": "Learn React from a designer's perspective. Build interactive components without deep JavaScript knowledge.",
            "category": "Engineering", "level": "intermediate",
            "duration_hours": 15.0, "total_modules": 10,
            "instructor_name": "David Park",
            "instructor_bio": "Full-stack developer and design systems advocate.",
            "thumbnail": None,
        },
        {
            "title": "Product Management Essentials",
            "description": "Everything you need to transition into product management. Roadmaps, PRDs, stakeholder management and more.",
            "category": "Leadership", "level": "beginner",
            "duration_hours": 10.0, "total_modules": 7,
            "instructor_name": "Elena Rodriguez",
            "instructor_bio": "Head of Marketing at Notion, former PM at Stripe.",
            "thumbnail": None,
        },
        {
            "title": "Data Analysis with Python",
            "description": "Go from zero to hero in data analysis. Pandas, NumPy, Matplotlib and real-world Nigerian business datasets.",
            "category": "Engineering", "level": "beginner",
            "duration_hours": 20.0, "total_modules": 12,
            "instructor_name": "Chidi Okafor",
            "instructor_bio": "Data Scientist at Flutterwave with 8 years experience.",
            "thumbnail": None,
        },
        {
            "title": "Digital Marketing Strategy",
            "description": "Build and execute digital marketing campaigns. SEO, social media, email marketing and analytics.",
            "category": "Marketing", "level": "beginner",
            "duration_hours": 9.0, "total_modules": 6,
            "instructor_name": "Amara Nwosu",
            "instructor_bio": "Marketing Director at a leading Lagos-based fintech.",
            "thumbnail": None,
        },
    ]

    for s in sample:
        course = Course(**s)
        db.add(course)

    db.flush()  # get course IDs

    # Add modules to first course (UI/UX Foundations) as example
    course = db.query(Course).filter(Course.title == "UI/UX Foundations").first()
    if course:
        for i, mod in enumerate([
            ("Introduction to UX Design", 25),
            ("User Research Methods", 40),
            ("Wireframing Basics", 35),
            ("Design Systems Overview", 30),
            ("Module 3: Design Systems & Components", 45),
            ("Prototyping in Figma", 50),
            ("Usability Testing", 35),
            ("Final Project", 60),
        ], start=1):
            db.add(Module(course_id=course.id, title=mod[0],
                          duration_minutes=mod[1], order=i))

    db.commit()


def seed_courses_if_enabled(db: Session):
    if config("SEED_SAMPLE_DATA", default=False, cast=bool):
        seed_courses_if_empty(db)


# ─────────────────────────────────────────────────────────────────────────────
#  GET /classrooms/my  (must be before /{id})
# ─────────────────────────────────────────────────────────────────────────────

def _course_card_kwargs(
    course: Course,
    current_user: User,
    *,
    is_enrolled: bool = False,
    progress: int = 0,
    db: Optional[Session] = None,
) -> dict:
    role = (current_user.role or "").lower()
    can_see_link = is_enrolled or role == "admin" or course.created_by == current_user.id
    avg_rating = 0.0
    review_count = 0
    if db is not None:
        agg = db.query(func.avg(CourseReview.rating), func.count(CourseReview.id)).filter(
            CourseReview.course_id == course.id
        ).first()
        if agg and agg[1]:
            avg_rating = round(float(agg[0] or 0.0), 2)
            review_count = int(agg[1] or 0)
    return {
        "id": course.id,
        "created_by": course.created_by,
        "title": course.title,
        "description": course.description,
        "category": course.category,
        "level": course.level,
        "thumbnail": course.thumbnail,
        "duration_hours": float(course.duration_hours or 0),
        "total_modules": course.total_modules or 0,
        "instructor_name": course.instructor_name,
        "class_format": course.class_format or "self_paced",
        "is_paid": bool(course.is_paid),
        "price_ngn": int(course.price_ngn or 0),
        "scheduled_at": course.scheduled_at,
        "meeting_link": course.meeting_link if can_see_link else None,
        "max_seats": course.max_seats,
        "enrolled_count": len(course.enrollments or []),
        "is_published": bool(course.is_published),
        "is_enrolled": is_enrolled,
        "progress": progress,
        "avg_rating": avg_rating,
        "review_count": review_count,
    }


@router.get("/my", response_model=list[CourseCard])
def my_courses(
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Return all courses the current user is enrolled in."""
    require_mentee(current_user)
    seed_courses_if_enabled(db)

    enrollments = db.query(Enrollment).filter(
        Enrollment.user_id == current_user.id
    ).all()

    return [
        CourseCard(**_course_card_kwargs(e.course, current_user, is_enrolled=True, progress=e.progress, db=db))
        for e in enrollments
        if e.course is not None
    ]


# ─────────────────────────────────────────────────────────────────────────────
#  GET /classrooms
# ─────────────────────────────────────────────────────────────────────────────

@router.get("", response_model=list[CourseCard])
def list_courses(
    search:   Optional[str] = Query(None),
    category: Optional[str] = Query(None),
    level:    Optional[str] = Query(None),
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """List all published courses with optional filtering."""
    seed_courses_if_enabled(db)

    q = db.query(Course)
    if current_user.role.lower() == "mentor":
        q = q.filter(Course.created_by == current_user.id)
    elif current_user.role.lower() != "admin":
        q = q.filter(Course.is_published == True)

    if search:
        q = q.filter(
            Course.title.ilike(f"%{search}%") |
            Course.description.ilike(f"%{search}%") |
            Course.instructor_name.ilike(f"%{search}%")
        )
    if category:
        q = q.filter(Course.category.ilike(f"%{category}%"))
    if level:
        q = q.filter(Course.level == level.lower())

    courses = q.order_by(Course.created_at.desc()).all()

    # Get user's enrollments to mark enrolled courses
    enrolled_ids = {
        e.course_id: e.progress
        for e in db.query(Enrollment).filter(Enrollment.user_id == current_user.id).all()
    }

    return [
        CourseCard(**_course_card_kwargs(
            c, current_user,
            is_enrolled=(c.id in enrolled_ids),
            progress=enrolled_ids.get(c.id, 0),
            db=db,
        ))
        for c in courses
    ]


# ─────────────────────────────────────────────────────────────────────────────
#  POST /classrooms
# ─────────────────────────────────────────────────────────────────────────────

@router.post("", response_model=CourseDetail, status_code=status.HTTP_201_CREATED)
def create_course(
    payload: CourseCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Create a self-paced course or scheduled live class (free or paid). Mentors and admins only."""
    require_mentor_or_admin(current_user)

    title = payload.title.strip()
    if not title:
        raise HTTPException(status_code=400, detail="Course title is required")

    if payload.class_format == "live" and payload.scheduled_at is None:
        raise HTTPException(status_code=400, detail="Scheduled date and time is required for live classes")

    price_ngn = int(payload.price_ngn or 0) if payload.is_paid else 0
    is_paid = bool(payload.is_paid and price_ngn > 0)
    if payload.is_paid and price_ngn <= 0:
        raise HTTPException(status_code=400, detail="Paid classes must have a price greater than 0 NGN")

    scheduled_at = payload.scheduled_at
    if scheduled_at is not None and scheduled_at.tzinfo is None:
        scheduled_at = scheduled_at.replace(tzinfo=timezone.utc)

    modules = [m for m in payload.modules if m.title.strip()]
    duration_hours = payload.duration_hours
    if duration_hours is None:
        duration_hours = round(sum(max(m.duration_minutes, 0) for m in modules) / 60, 1)

    course = Course(
        created_by=current_user.id,
        title=title,
        description=payload.description,
        category=payload.category or "General",
        level=(payload.level or "beginner").lower(),
        thumbnail=payload.thumbnail,
        duration_hours=duration_hours or 0,
        total_modules=len(modules),
        instructor_name=current_user.full_name,
        instructor_bio=payload.instructor_bio,
        class_format=payload.class_format,
        is_paid=is_paid,
        price_ngn=price_ngn,
        scheduled_at=scheduled_at,
        meeting_link=(payload.meeting_link or "").strip() or None,
        max_seats=payload.max_seats,
        is_published=payload.is_published,
    )
    db.add(course)
    db.flush()

    for index, module in enumerate(modules, start=1):
        db.add(Module(
            course_id=course.id,
            title=module.title.strip(),
            description=module.description,
            video_url=module.video_url,
            duration_minutes=max(module.duration_minutes, 0),
            order=index,
        ))

    db.commit()
    db.refresh(course)

    return CourseDetail(
        **_course_card_kwargs(course, current_user),
        instructor_bio=course.instructor_bio,
        modules=[
            ModuleOut(
                id=m.id,
                title=m.title,
                description=m.description,
                video_url=m.video_url,
                duration_minutes=m.duration_minutes,
                order=m.order,
                completed=False,
            )
            for m in course.modules
        ],
    )


@router.patch("/{course_id}", response_model=CourseDetail)
def update_course(
    course_id: int,
    payload: CourseUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Update course metadata, schedule, or pricing. Mentors can update only courses they created."""
    require_mentor_or_admin(current_user)
    course = owned_course_or_404(db, course_id, current_user)

    changes = payload.model_dump(exclude_unset=True)
    if "scheduled_at" in changes and changes["scheduled_at"] is not None:
        if changes["scheduled_at"].tzinfo is None:
            changes["scheduled_at"] = changes["scheduled_at"].replace(tzinfo=timezone.utc)
    if "meeting_link" in changes and changes["meeting_link"] is not None:
        changes["meeting_link"] = changes["meeting_link"].strip() or None

    for field, value in changes.items():
        if field == "title" and value is not None:
            value = value.strip()
        setattr(course, field, value)

    if course.is_paid and (course.price_ngn or 0) <= 0:
        raise HTTPException(status_code=400, detail="Paid classes must have a price greater than 0 NGN")
    if not course.is_paid:
        course.price_ngn = 0

    db.commit()
    db.refresh(course)
    return CourseDetail(
        **_course_card_kwargs(course, current_user),
        instructor_bio=course.instructor_bio,
        modules=[ModuleOut.model_validate(module) for module in course.modules],
    )


def _sync_course_module_stats(course: Course, db: Session):
    mods = db.query(Module).filter(Module.course_id == course.id).order_by(Module.order.asc(), Module.id.asc()).all()
    for idx, mod in enumerate(mods, start=1):
        mod.order = idx
    course.total_modules = len(mods)
    total_mins = sum(max(m.duration_minutes or 0, 0) for m in mods)
    course.duration_hours = round(total_mins / 60, 1)


@router.post("/{course_id}/modules", response_model=ModuleOut, status_code=status.HTTP_201_CREATED)
def add_course_module(
    course_id: int,
    payload: ModuleCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Add a new video/lesson module to an existing course. Owner mentor or admin only."""
    require_mentor_or_admin(current_user)
    course = owned_course_or_404(db, course_id, current_user)

    existing_count = db.query(Module).filter(Module.course_id == course_id).count()
    mod = Module(
        course_id=course_id,
        title=payload.title.strip(),
        description=(payload.description or "").strip() or None,
        video_url=(payload.video_url or "").strip() or None,
        duration_minutes=max(int(payload.duration_minutes or 0), 0),
        order=existing_count + 1,
    )
    db.add(mod)
    db.flush()
    _sync_course_module_stats(course, db)
    db.commit()
    db.refresh(mod)
    return ModuleOut(
        id=mod.id,
        title=mod.title,
        description=mod.description,
        video_url=mod.video_url,
        duration_minutes=mod.duration_minutes,
        order=mod.order,
        completed=False,
    )


@router.delete("/{course_id}/modules/{module_id}", status_code=status.HTTP_200_OK)
def delete_course_module(
    course_id: int,
    module_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Delete a module from a course and re-index order/totals. Owner mentor or admin only."""
    require_mentor_or_admin(current_user)
    course = owned_course_or_404(db, course_id, current_user)
    mod = db.query(Module).filter(Module.id == module_id, Module.course_id == course_id).first()
    if not mod:
        raise HTTPException(status_code=404, detail="Module not found")

    db.query(LessonProgress).filter(LessonProgress.module_id == module_id).delete(synchronize_session=False)
    db.query(CoursePost).filter(CoursePost.module_id == module_id).update({CoursePost.module_id: None}, synchronize_session=False)
    db.delete(mod)
    db.flush()
    _sync_course_module_stats(course, db)
    db.commit()
    return {"message": "Module deleted"}


def _can_participate_in_course(course: Course, user: User, db: Session) -> bool:
    role = (user.role or "").lower()
    if role == "admin" or course.created_by == user.id:
        return True
    if not course.is_published:
        return False
    return (
        db.query(Enrollment)
        .filter(Enrollment.course_id == course.id, Enrollment.user_id == user.id)
        .first()
        is not None
    )


def _serialize_post(post: CoursePost) -> CoursePostOut:
    return CoursePostOut(
        id=post.id,
        course_id=post.course_id,
        user_id=post.user_id,
        author_name=post.author.full_name if post.author else "Member",
        author_role=post.author.role if post.author else "mentee",
        module_id=post.module_id,
        content=post.content,
        is_announcement=bool(post.is_announcement),
        created_at=post.created_at,
    )


@router.get("/{course_id}/discussions", response_model=list[CoursePostOut])
def list_course_discussions(
    course_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List mentor announcements and mentee Q&A posts for a classroom."""
    course = db.query(Course).filter(Course.id == course_id).first()
    if not course:
        raise HTTPException(status_code=404, detail="Course not found")
    role = (current_user.role or "").lower()
    if not course.is_published and role != "admin" and course.created_by != current_user.id:
        raise HTTPException(status_code=404, detail="Course not found")

    posts = (
        db.query(CoursePost)
        .filter(CoursePost.course_id == course_id)
        .order_by(CoursePost.is_announcement.desc(), CoursePost.created_at.desc())
        .limit(100)
        .all()
    )
    return [_serialize_post(p) for p in posts]


@router.post("/{course_id}/discussions", response_model=CoursePostOut, status_code=status.HTTP_201_CREATED)
def create_course_discussion(
    course_id: int,
    payload: CoursePostCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Post a question, reply, or mentor announcement inside a classroom."""
    course = db.query(Course).filter(Course.id == course_id).first()
    if not course:
        raise HTTPException(status_code=404, detail="Course not found")
    if not _can_participate_in_course(course, current_user, db):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Enroll in this classroom to participate in discussions.",
        )

    text_val = payload.content.strip()
    if not text_val:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    role = (current_user.role or "").lower()
    is_ann = bool(payload.is_announcement and (role == "admin" or course.created_by == current_user.id))

    post = CoursePost(
        course_id=course_id,
        user_id=current_user.id,
        module_id=payload.module_id,
        content=text_val,
        is_announcement=is_ann,
    )
    db.add(post)
    db.commit()
    db.refresh(post)

    # Notify enrolled mentees on mentor announcements (in-app)
    if is_ann:
        from notifications import create_notification
        enrollees = db.query(Enrollment).filter(Enrollment.course_id == course_id).limit(200).all()
        for enr in enrollees:
            if enr.user_id != current_user.id:
                create_notification(
                    db,
                    enr.user_id,
                    "announcement",
                    f"Announcement in {course.title}",
                    text_val[:260],
                    link=f"classroom_detail.html?id={course_id}",
                    send_email_alert=False,
                )
        if enrollees:
            db.commit()

    return _serialize_post(post)


@router.delete("/{course_id}/discussions/{post_id}", status_code=status.HTTP_200_OK)
def delete_course_discussion(
    course_id: int,
    post_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Delete a classroom post (author, course mentor, or admin)."""
    post = db.query(CoursePost).filter(CoursePost.id == post_id, CoursePost.course_id == course_id).first()
    if not post:
        raise HTTPException(status_code=404, detail="Post not found")
    course = db.query(Course).filter(Course.id == course_id).first()
    role = (current_user.role or "").lower()
    if post.user_id != current_user.id and role != "admin" and (not course or course.created_by != current_user.id):
        raise HTTPException(status_code=403, detail="Not authorized to delete this post")
    db.delete(post)
    db.commit()
    return {"message": "Post deleted"}


@router.get("/{course_id}/reviews")
def list_course_reviews(
    course_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return average rating, review list, and whether current mentee can rate this course."""
    course = db.query(Course).filter(Course.id == course_id).first()
    if not course:
        raise HTTPException(status_code=404, detail="Course not found")

    rows = (
        db.query(CourseReview)
        .filter(CourseReview.course_id == course_id)
        .order_by(CourseReview.updated_at.desc(), CourseReview.created_at.desc())
        .all()
    )
    avg = round(sum(r.rating for r in rows) / len(rows), 2) if rows else 0.0
    my_row = next((r for r in rows if r.user_id == current_user.id), None)
    is_enrolled = (
        db.query(Enrollment)
        .filter(Enrollment.course_id == course_id, Enrollment.user_id == current_user.id)
        .first()
        is not None
    )
    can_rate = (current_user.role or "").lower() == "mentee" and is_enrolled

    return {
        "course_id": course.id,
        "average_rating": avg,
        "total_reviews": len(rows),
        "can_rate": can_rate,
        "my_review": {
            "rating": my_row.rating,
            "review_text": my_row.review_text,
        } if my_row else None,
        "reviews": [
            CourseReviewOut(
                id=r.id,
                course_id=r.course_id,
                user_id=r.user_id,
                student_name=r.user.full_name if r.user else "Mentee",
                rating=r.rating,
                review_text=r.review_text,
                created_at=r.updated_at or r.created_at,
            ).model_dump()
            for r in rows
        ],
    }


@router.post("/{course_id}/reviews", status_code=status.HTTP_201_CREATED)
def rate_course(
    course_id: int,
    payload: CourseReviewCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Enrolled mentee submits or updates a 1-5 star rating & review for a course."""
    require_mentee(current_user)
    course = db.query(Course).filter(Course.id == course_id, Course.is_published == True).first()
    if not course:
        raise HTTPException(status_code=404, detail="Course not found")

    enrolled = db.query(Enrollment).filter(
        Enrollment.course_id == course_id,
        Enrollment.user_id == current_user.id,
    ).first()
    if not enrolled:
        raise HTTPException(status_code=403, detail="Enroll in this class before rating it")

    existing = db.query(CourseReview).filter(
        CourseReview.course_id == course_id,
        CourseReview.user_id == current_user.id,
    ).first()
    txt = (payload.review_text or "").strip() or None
    if existing:
        existing.rating = payload.rating
        existing.review_text = txt
        row = existing
    else:
        row = CourseReview(
            course_id=course_id,
            user_id=current_user.id,
            rating=payload.rating,
            review_text=txt,
        )
        db.add(row)
    db.commit()
    db.refresh(row)

    agg = db.query(func.avg(CourseReview.rating), func.count(CourseReview.id)).filter(
        CourseReview.course_id == course_id
    ).first()
    avg = round(float(agg[0] or 0.0), 2) if agg and agg[1] else float(payload.rating)
    total = int(agg[1] or 1) if agg else 1

    return {
        "id": row.id,
        "course_id": row.course_id,
        "user_id": row.user_id,
        "student_name": current_user.full_name,
        "rating": row.rating,
        "review_text": row.review_text,
        "average_rating": avg,
        "total_reviews": total,
        "created_at": row.updated_at or row.created_at,
    }


@router.get("/assignments", response_model=list[AssignmentOut])
def list_assignments(
    course_id: Optional[int] = Query(None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List published assignments for mentees; mentors can see all."""
    q = db.query(Assignment)
    if current_user.role.lower() == "mentor":
        q = q.filter(Assignment.created_by == current_user.id)
    elif current_user.role.lower() != "admin":
        q = q.filter(Assignment.is_published == True)
    if course_id:
        q = q.filter(Assignment.course_id == course_id)
    return q.order_by(Assignment.created_at.desc()).all()


@router.post("/assignments", response_model=AssignmentOut, status_code=status.HTTP_201_CREATED)
def create_assignment(
    payload: AssignmentCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Create an assignment. Mentors and admins only."""
    require_mentor_or_admin(current_user)
    if payload.course_id:
        owned_course_or_404(db, payload.course_id, current_user)

    assignment = Assignment(
        created_by=current_user.id,
        title=payload.title.strip(),
        instructions=payload.instructions,
        course_id=payload.course_id,
        due_at=payload.due_at,
        points=payload.points,
        is_published=payload.is_published,
    )
    db.add(assignment)
    db.commit()
    db.refresh(assignment)
    return assignment


@router.patch("/assignments/{assignment_id}", response_model=AssignmentOut)
def update_assignment(
    assignment_id: int,
    payload: AssignmentUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Update an assignment owned by the current mentor."""
    require_mentor_or_admin(current_user)
    assignment = owned_record_or_404(db, Assignment, assignment_id, current_user)
    changes = payload.model_dump(exclude_unset=True)
    if "course_id" in changes and changes["course_id"] is not None:
        owned_course_or_404(db, changes["course_id"], current_user)
    for field, value in changes.items():
        setattr(assignment, field, value.strip() if field == "title" else value)
    db.commit()
    db.refresh(assignment)
    return assignment


@router.delete("/assignments/{assignment_id}", status_code=status.HTTP_200_OK)
def delete_assignment(
    assignment_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Delete an assignment (and its submissions). Owner mentor or admin only."""
    require_mentor_or_admin(current_user)
    assignment = owned_record_or_404(db, Assignment, assignment_id, current_user)
    db.query(AssignmentSubmission).filter(
        AssignmentSubmission.assignment_id == assignment_id
    ).delete(synchronize_session=False)
    db.delete(assignment)
    db.commit()
    return {"message": "Assignment deleted"}


def _sanitize_questions_for_mentee(questions: list[dict]) -> list[dict]:
    """Remove answer keys before returning quiz questions to mentees."""
    cleaned = []
    for item in (questions or []):
        if isinstance(item, dict):
            cleaned.append({
                k: v for k, v in item.items()
                if k not in ("correct_index", "answer", "correct")
            })
        else:
            cleaned.append(item)
    return cleaned


def _effective_max_attempts(quiz: Quiz, user_id: int) -> int:
    base = max(1, int(quiz.max_attempts or 1))
    extra_map = quiz.extra_attempts_by_user if isinstance(quiz.extra_attempts_by_user, dict) else {}
    try:
        extra = max(0, int(extra_map.get(str(user_id), 0) or 0))
    except (TypeError, ValueError):
        extra = 0
    return base + extra


def _serialize_quiz(quiz: Quiz, role: str, user_id: int, attempts_used: int = 0) -> QuizOut:
    is_staff = role in ("mentor", "admin")
    eff_max = max(1, int(quiz.max_attempts or 1)) if is_staff else _effective_max_attempts(quiz, user_id)
    remaining = None if is_staff else max(0, eff_max - attempts_used)
    answers_unlocked = True if is_staff else (bool(quiz.show_answers) and attempts_used >= eff_max)
    return QuizOut(
        id=quiz.id,
        title=quiz.title,
        description=quiz.description,
        course_id=quiz.course_id,
        questions=(quiz.questions or []) if is_staff else _sanitize_questions_for_mentee(quiz.questions or []),
        time_limit_minutes=quiz.time_limit_minutes or 10,
        max_attempts=max(1, int(quiz.max_attempts or 1)),
        show_answers=bool(quiz.show_answers),
        attempts_used=0 if is_staff else attempts_used,
        effective_max_attempts=eff_max,
        attempts_remaining=remaining,
        answers_unlocked=answers_unlocked,
        is_published=bool(quiz.is_published),
        created_at=quiz.created_at,
    )


@router.get("/quizzes", response_model=list[QuizOut])
def list_quizzes(
    course_id: Optional[int] = Query(None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List published quizzes for mentees (without answer keys); mentors see their own."""
    role = (current_user.role or "").lower()
    q = db.query(Quiz)
    if role == "mentor":
        q = q.filter(Quiz.created_by == current_user.id)
    elif role != "admin":
        q = q.filter(Quiz.is_published == True)
    if course_id:
        q = q.filter(Quiz.course_id == course_id)
    quizzes = q.order_by(Quiz.created_at.desc()).all()

    if role in ("mentor", "admin"):
        return [_serialize_quiz(item, role, current_user.id) for item in quizzes]

    quiz_ids = [item.id for item in quizzes]
    attempt_counts: dict[int, int] = {}
    if quiz_ids:
        rows = (
            db.query(QuizAttempt.quiz_id, func.count(QuizAttempt.id))
            .filter(
                QuizAttempt.quiz_id.in_(quiz_ids),
                QuizAttempt.user_id == current_user.id,
            )
            .group_by(QuizAttempt.quiz_id)
            .all()
        )
        attempt_counts = {qid: int(cnt) for qid, cnt in rows}

    return [
        _serialize_quiz(item, role, current_user.id, attempts_used=attempt_counts.get(item.id, 0))
        for item in quizzes
    ]


@router.post("/quizzes", response_model=QuizOut, status_code=status.HTTP_201_CREATED)
def create_quiz(
    payload: QuizCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Create a quiz. Mentors and admins only."""
    require_mentor_or_admin(current_user)
    if payload.course_id:
        owned_course_or_404(db, payload.course_id, current_user)

    quiz = Quiz(
        created_by=current_user.id,
        title=payload.title.strip(),
        description=payload.description,
        course_id=payload.course_id,
        questions=payload.questions,
        time_limit_minutes=payload.time_limit_minutes,
        max_attempts=payload.max_attempts,
        show_answers=payload.show_answers,
        extra_attempts_by_user={},
        is_published=payload.is_published,
    )
    db.add(quiz)
    db.commit()
    db.refresh(quiz)
    return _serialize_quiz(quiz, (current_user.role or "").lower(), current_user.id)


@router.patch("/quizzes/{quiz_id}", response_model=QuizOut)
def update_quiz(
    quiz_id: int,
    payload: QuizUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Update a quiz owned by the current mentor (including max_attempts & show_answers)."""
    require_mentor_or_admin(current_user)
    quiz = owned_record_or_404(db, Quiz, quiz_id, current_user)
    changes = payload.model_dump(exclude_unset=True)
    if "course_id" in changes and changes["course_id"] is not None:
        owned_course_or_404(db, changes["course_id"], current_user)
    for field, value in changes.items():
        setattr(quiz, field, value.strip() if field == "title" else value)
    db.commit()
    db.refresh(quiz)
    return _serialize_quiz(quiz, (current_user.role or "").lower(), current_user.id)


@router.post("/quizzes/{quiz_id}/reopen/{user_id}", status_code=status.HTTP_200_OK)
def reopen_quiz_for_mentee(
    quiz_id: int,
    user_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Grant one additional retake attempt to a specific mentee without altering other students."""
    require_mentor_or_admin(current_user)
    quiz = owned_record_or_404(db, Quiz, quiz_id, current_user)
    extra_map = dict(quiz.extra_attempts_by_user) if isinstance(quiz.extra_attempts_by_user, dict) else {}
    current_extra = int(extra_map.get(str(user_id), 0) or 0)
    extra_map[str(user_id)] = current_extra + 1
    quiz.extra_attempts_by_user = extra_map
    db.commit()
    db.refresh(quiz)

    from notifications import create_notification
    quiz_link = f"classroom_detail.html?id={quiz.course_id}" if quiz.course_id else "classrooms.html"
    create_notification(
        db,
        user_id,
        "quiz",
        f"Quiz reopened: {quiz.title}",
        f"{current_user.full_name} granted you 1 extra attempt on '{quiz.title}'.",
        link=quiz_link,
        send_email_alert=True,
        cta_label="Take Quiz",
        commit=True,
    )

    return {
        "message": "Granted 1 extra attempt for this mentee",
        "quiz_id": quiz.id,
        "user_id": user_id,
        "effective_max_attempts": _effective_max_attempts(quiz, user_id),
    }


@router.delete("/quizzes/{quiz_id}", status_code=status.HTTP_200_OK)
def delete_quiz(
    quiz_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Delete a quiz (and its attempts). Owner mentor or admin only."""
    require_mentor_or_admin(current_user)
    quiz = owned_record_or_404(db, Quiz, quiz_id, current_user)
    db.query(QuizAttempt).filter(QuizAttempt.quiz_id == quiz_id).delete(synchronize_session=False)
    db.delete(quiz)
    db.commit()
    return {"message": "Quiz deleted"}


def _serialize_submission(sub: AssignmentSubmission) -> AssignmentSubmissionOut:
    return AssignmentSubmissionOut(
        id=sub.id,
        assignment_id=sub.assignment_id,
        user_id=sub.user_id,
        student_name=sub.student.full_name if sub.student else "Mentee",
        student_email=sub.student.email if sub.student else "",
        submission_text=sub.submission_text,
        submission_url=sub.submission_url,
        status=sub.status,
        score=sub.score,
        feedback=sub.feedback,
        submitted_at=sub.submitted_at,
        graded_at=sub.graded_at,
    )


def _serialize_attempt(
    att: QuizAttempt,
    breakdown: Optional[list[dict]] = None,
    answers_unlocked: bool = False,
    attempts_used: int = 0,
    effective_max_attempts: int = 1,
) -> QuizAttemptOut:
    return QuizAttemptOut(
        id=att.id,
        quiz_id=att.quiz_id,
        user_id=att.user_id,
        student_name=att.student.full_name if att.student else "Mentee",
        answers=att.answers or [],
        score=att.score,
        correct_count=att.correct_count,
        total_questions=att.total_questions,
        passed=bool(att.passed),
        submitted_at=att.submitted_at,
        breakdown=breakdown or [],
        answers_unlocked=answers_unlocked,
        attempts_used=attempts_used,
        effective_max_attempts=effective_max_attempts,
    )


@router.post("/assignments/{assignment_id}/submit", response_model=AssignmentSubmissionOut, status_code=status.HTTP_201_CREATED)
def submit_assignment(
    assignment_id: int,
    payload: AssignmentSubmitRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Mentee submits or updates work for a published assignment."""
    require_mentee(current_user)
    assignment = db.query(Assignment).filter(
        Assignment.id == assignment_id,
        Assignment.is_published == True,
    ).first()
    if not assignment:
        raise HTTPException(status_code=404, detail="Assignment not found")

    text_val = (payload.submission_text or "").strip() or None
    url_val = (payload.submission_url or "").strip() or None
    if not text_val and not url_val:
        raise HTTPException(status_code=400, detail="Provide submission text or a submission link")

    sub = db.query(AssignmentSubmission).filter(
        AssignmentSubmission.assignment_id == assignment_id,
        AssignmentSubmission.user_id == current_user.id,
    ).first()
    if sub:
        sub.submission_text = text_val
        sub.submission_url = url_val
        sub.status = "submitted"
        sub.submitted_at = datetime.now(timezone.utc)
    else:
        sub = AssignmentSubmission(
            assignment_id=assignment_id,
            user_id=current_user.id,
            submission_text=text_val,
            submission_url=url_val,
            status="submitted",
        )
        db.add(sub)

    db.commit()
    db.refresh(sub)

    if assignment.created_by and assignment.created_by != current_user.id:
        from notifications import create_notification
        course_link = f"classroom_detail.html?id={assignment.course_id}" if assignment.course_id else "classrooms.html"
        create_notification(
            db,
            assignment.created_by,
            "grade",
            f"New submission: {assignment.title}",
            f"{current_user.full_name} submitted '{assignment.title}'. Review and grade it in the Gradebook.",
            link=course_link,
            send_email_alert=False,
            commit=True,
        )

    return _serialize_submission(sub)


@router.get("/assignments/{assignment_id}/submissions", response_model=list[AssignmentSubmissionOut])
def list_assignment_submissions(
    assignment_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Mentor/admin lists all student submissions; mentee sees their own submission."""
    role = (current_user.role or "").lower()
    if role in ("mentor", "admin"):
        owned_record_or_404(db, Assignment, assignment_id, current_user)
        rows = (
            db.query(AssignmentSubmission)
            .filter(AssignmentSubmission.assignment_id == assignment_id)
            .order_by(AssignmentSubmission.submitted_at.desc())
            .all()
        )
        return [_serialize_submission(r) for r in rows]

    rows = (
        db.query(AssignmentSubmission)
        .filter(
            AssignmentSubmission.assignment_id == assignment_id,
            AssignmentSubmission.user_id == current_user.id,
        )
        .all()
    )
    return [_serialize_submission(r) for r in rows]


@router.patch("/assignments/submissions/{submission_id}/grade", response_model=AssignmentSubmissionOut)
def grade_assignment_submission(
    submission_id: int,
    payload: AssignmentGradeRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Mentor (owner of assignment) or admin grades a mentee submission."""
    require_mentor_or_admin(current_user)
    sub = db.query(AssignmentSubmission).filter(AssignmentSubmission.id == submission_id).first()
    if not sub:
        raise HTTPException(status_code=404, detail="Submission not found")

    assignment = owned_record_or_404(db, Assignment, sub.assignment_id, current_user)
    if payload.score > (assignment.points or 100):
        raise HTTPException(
            status_code=400,
            detail=f"Score cannot exceed assignment maximum ({assignment.points or 100})",
        )

    was_graded = sub.status == "graded"
    sub.score = payload.score
    sub.feedback = (payload.feedback or "").strip() or None
    sub.status = payload.status
    sub.graded_by = current_user.id
    sub.graded_at = datetime.now(timezone.utc)

    # Award XP once when first graded
    if payload.status == "graded" and not was_graded:
        profile = db.query(MenteeProfile).filter(MenteeProfile.user_id == sub.user_id).first()
        if profile:
            profile.completed_tasks = (profile.completed_tasks or 0) + 1
            profile.total_points = (profile.total_points or 0) + min(payload.score, 100)

    db.commit()
    db.refresh(sub)

    from notifications import create_notification
    course_link = f"classroom_detail.html?id={assignment.course_id}" if assignment.course_id else "classrooms.html"
    if payload.status == "needs_revision":
        n_title = f"Revision requested: {assignment.title}"
        n_msg = f"Your mentor reviewed '{assignment.title}' ({payload.score}/{assignment.points or 100}) and requested a revision."
    else:
        n_title = f"Assignment graded: {assignment.title}"
        n_msg = f"You scored {payload.score}/{assignment.points or 100} on '{assignment.title}'."
    if sub.feedback:
        n_msg += f" Feedback: {sub.feedback[:180]}"
    create_notification(
        db,
        sub.user_id,
        "grade",
        n_title,
        n_msg,
        link=course_link,
        send_email_alert=True,
        cta_label="View Feedback",
        commit=True,
    )

    return _serialize_submission(sub)


def _grade_quiz_answers(
    questions: list[dict],
    submitted: list[Any],
) -> tuple[int, int, int, list[dict]]:
    """Auto-grade MCQ/short-answer quiz questions; returns (correct_count, total, pct, breakdown)."""
    total = len(questions or [])
    if total == 0:
        return 0, 0, 100, []

    correct = 0
    breakdown: list[dict] = []
    for idx, q in enumerate(questions):
        ans = submitted[idx] if idx < len(submitted) else None
        if not isinstance(q, dict):
            breakdown.append({
                "index": idx,
                "question": f"Question {idx + 1}",
                "selected_text": str(ans) if ans is not None else "",
                "correct_text": "",
                "is_correct": False,
            })
            continue

        q_text = q.get("question") or q.get("prompt") or f"Question {idx + 1}"
        opts = q.get("options") if isinstance(q.get("options"), list) else []
        is_right = False
        selected_text = ""
        correct_text = ""

        if "correct_index" in q and q["correct_index"] is not None:
            try:
                c_idx = int(q["correct_index"])
                if 0 <= c_idx < len(opts):
                    letter = chr(65 + c_idx) if c_idx < 26 else str(c_idx + 1)
                    correct_text = f"{letter}. {opts[c_idx]}"
                else:
                    correct_text = str(c_idx)
            except (TypeError, ValueError):
                c_idx = None

            if ans is not None and ans != "":
                try:
                    s_idx = int(ans)
                    if 0 <= s_idx < len(opts):
                        s_letter = chr(65 + s_idx) if s_idx < 26 else str(s_idx + 1)
                        selected_text = f"{s_letter}. {opts[s_idx]}"
                    else:
                        selected_text = str(ans)
                    if c_idx is not None and s_idx == c_idx:
                        is_right = True
                except (TypeError, ValueError):
                    selected_text = str(ans)
        elif "answer" in q and q["answer"] is not None:
            correct_text = str(q["answer"])
            selected_text = str(ans) if ans is not None else ""
            if ans is not None and str(ans).strip().lower() == str(q["answer"]).strip().lower():
                is_right = True
        elif "correct" in q and q["correct"] is not None:
            correct_text = str(q["correct"])
            selected_text = str(ans) if ans is not None else ""
            if ans is not None and str(ans).strip().lower() == str(q["correct"]).strip().lower():
                is_right = True
        else:
            selected_text = str(ans) if ans is not None else ""

        if is_right:
            correct += 1

        breakdown.append({
            "index": idx,
            "question": q_text,
            "selected_text": selected_text,
            "correct_text": correct_text,
            "is_correct": is_right,
        })

    pct = round((correct / total) * 100)
    return correct, total, int(pct), breakdown


@router.post("/quizzes/{quiz_id}/attempt", response_model=QuizAttemptOut, status_code=status.HTTP_201_CREATED)
def attempt_quiz(
    quiz_id: int,
    payload: QuizAttemptRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Mentee submits answers for a published quiz within their allowed attempt limit."""
    require_mentee(current_user)
    quiz = db.query(Quiz).filter(Quiz.id == quiz_id, Quiz.is_published == True).first()
    if not quiz:
        raise HTTPException(status_code=404, detail="Quiz not found")

    existing_count = (
        db.query(func.count(QuizAttempt.id))
        .filter(
            QuizAttempt.quiz_id == quiz_id,
            QuizAttempt.user_id == current_user.id,
        )
        .scalar()
        or 0
    )
    allowed = _effective_max_attempts(quiz, current_user.id)
    if existing_count >= allowed:
        raise HTTPException(
            status_code=400,
            detail=f"You have used all {allowed} attempt(s) for this quiz. Ask your mentor if you need another attempt.",
        )

    correct, total, pct, breakdown = _grade_quiz_answers(quiz.questions or [], payload.answers)
    passed = pct >= 60

    already_passed = db.query(QuizAttempt).filter(
        QuizAttempt.quiz_id == quiz_id,
        QuizAttempt.user_id == current_user.id,
        QuizAttempt.passed == True,
    ).first() is not None

    attempt = QuizAttempt(
        quiz_id=quiz_id,
        user_id=current_user.id,
        answers=payload.answers,
        score=pct,
        correct_count=correct,
        total_questions=total,
        passed=passed,
    )
    db.add(attempt)

    if passed and not already_passed:
        profile = db.query(MenteeProfile).filter(MenteeProfile.user_id == current_user.id).first()
        if profile:
            profile.completed_tasks = (profile.completed_tasks or 0) + 1
            profile.total_points = (profile.total_points or 0) + 30

    db.commit()
    db.refresh(attempt)

    # Auto-issue verifiable certificate if passing this quiz finishes all requirements
    if passed and quiz.course_id:
        course_obj = db.query(Course).filter(Course.id == quiz.course_id).first()
        if course_obj:
            from certificates import issue_certificate_if_eligible
            issue_certificate_if_eligible(db, current_user, course_obj, notify=True)

    attempts_used = existing_count + 1
    unlocked = bool(quiz.show_answers) and (attempts_used >= allowed)
    return _serialize_attempt(
        attempt,
        breakdown=breakdown if unlocked else [],
        answers_unlocked=unlocked,
        attempts_used=attempts_used,
        effective_max_attempts=allowed,
    )


@router.get("/quizzes/{quiz_id}/attempts", response_model=list[QuizAttemptOut])
def list_quiz_attempts(
    quiz_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Mentee lists their attempts (breakdown only when mentor releases answers & attempts are exhausted)."""
    role = (current_user.role or "").lower()
    if role in ("mentor", "admin"):
        quiz = owned_record_or_404(db, Quiz, quiz_id, current_user)
        rows = (
            db.query(QuizAttempt)
            .filter(QuizAttempt.quiz_id == quiz_id)
            .order_by(QuizAttempt.submitted_at.desc())
            .all()
        )
        counts_by_uid: dict[int, int] = {}
        for r in rows:
            counts_by_uid[r.user_id] = counts_by_uid.get(r.user_id, 0) + 1
        return [
            _serialize_attempt(
                r,
                breakdown=_grade_quiz_answers(quiz.questions or [], r.answers or [])[3],
                answers_unlocked=True,
                attempts_used=counts_by_uid.get(r.user_id, 1),
                effective_max_attempts=_effective_max_attempts(quiz, r.user_id),
            )
            for r in rows
        ]

    quiz = db.query(Quiz).filter(Quiz.id == quiz_id).first()
    rows = (
        db.query(QuizAttempt)
        .filter(QuizAttempt.quiz_id == quiz_id, QuizAttempt.user_id == current_user.id)
        .order_by(QuizAttempt.submitted_at.desc())
        .all()
    )
    attempts_used = len(rows)
    allowed = _effective_max_attempts(quiz, current_user.id) if quiz else 1
    unlocked = bool(quiz and quiz.show_answers) and (attempts_used >= allowed)
    return [
        _serialize_attempt(
            r,
            breakdown=(
                _grade_quiz_answers((quiz.questions if quiz else []) or [], r.answers or [])[3]
                if unlocked else []
            ),
            answers_unlocked=unlocked,
            attempts_used=attempts_used,
            effective_max_attempts=allowed,
        )
        for r in rows
    ]


@router.get("/mentor/overview")
def mentor_gradebook_overview(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Aggregate attendance, assignment submission stats, and quiz score stats for mentor Studio."""
    require_mentor_or_admin(current_user)
    role = (current_user.role or "").lower()

    c_q = db.query(Course)
    a_q = db.query(Assignment)
    q_q = db.query(Quiz)
    if role != "admin":
        c_q = c_q.filter(Course.created_by == current_user.id)
        a_q = a_q.filter(Assignment.created_by == current_user.id)
        q_q = q_q.filter(Quiz.created_by == current_user.id)

    courses = c_q.order_by(Course.created_at.desc()).all()
    course_map = {c.id: c.title for c in courses}
    course_ids = list(course_map.keys())

    enrollments = (
        db.query(Enrollment).filter(Enrollment.course_id.in_(course_ids)).all()
        if course_ids else []
    )
    unique_enrolled_ids = {e.user_id for e in enrollments}
    active_enrollments = sum(1 for e in enrollments if (e.progress or 0) > 0)
    completed_enrollments = sum(1 for e in enrollments if (e.progress or 0) >= 100 or e.completed_at is not None)

    assignments = a_q.order_by(Assignment.created_at.desc()).all()
    assign_ids = [a.id for a in assignments]
    all_subs = (
        db.query(AssignmentSubmission)
        .filter(AssignmentSubmission.assignment_id.in_(assign_ids))
        .all()
        if assign_ids else []
    )
    subs_by_assign: dict[int, list[AssignmentSubmission]] = {}
    for s in all_subs:
        subs_by_assign.setdefault(s.assignment_id, []).append(s)

    assignment_summaries = []
    total_pending_grades = 0
    for a in assignments:
        subs = subs_by_assign.get(a.id, [])
        graded = [s for s in subs if s.status == "graded"]
        pending = [s for s in subs if s.status != "graded"]
        total_pending_grades += len(pending)
        avg_score = round(sum(s.score for s in graded if s.score is not None) / len(graded), 1) if graded else None
        assignment_summaries.append({
            "id": a.id,
            "title": a.title,
            "instructions": a.instructions,
            "course_id": a.course_id,
            "course_title": course_map.get(a.course_id, "General") if a.course_id else "General",
            "points": a.points or 100,
            "due_at": a.due_at,
            "is_published": bool(a.is_published),
            "submission_count": len(subs),
            "graded_count": len(graded),
            "pending_count": len(pending),
            "avg_score": avg_score,
        })

    quizzes = q_q.order_by(Quiz.created_at.desc()).all()
    quiz_ids = [q.id for q in quizzes]
    all_attempts = (
        db.query(QuizAttempt)
        .filter(QuizAttempt.quiz_id.in_(quiz_ids))
        .all()
        if quiz_ids else []
    )
    att_by_quiz: dict[int, list[QuizAttempt]] = {}
    for att in all_attempts:
        att_by_quiz.setdefault(att.quiz_id, []).append(att)

    quiz_summaries = []
    for q in quizzes:
        atts = att_by_quiz.get(q.id, [])
        unique_students = len({a.user_id for a in atts})
        avg_score = round(sum(a.score for a in atts) / len(atts), 1) if atts else None
        pass_count = sum(1 for a in atts if a.passed)
        quiz_summaries.append({
            "id": q.id,
            "title": q.title,
            "description": q.description,
            "course_id": q.course_id,
            "course_title": course_map.get(q.course_id, "General") if q.course_id else "General",
            "question_count": len(q.questions or []),
            "questions": q.questions or [],
            "time_limit_minutes": q.time_limit_minutes or 10,
            "max_attempts": max(1, int(q.max_attempts or 1)),
            "show_answers": bool(q.show_answers),
            "is_published": bool(q.is_published),
            "attempt_count": len(atts),
            "unique_students": unique_students,
            "pass_count": pass_count,
            "avg_score": avg_score,
        })

    return {
        "summary": {
            "total_classes": len(courses),
            "total_enrollments": len(enrollments),
            "unique_students": len(unique_enrolled_ids),
            "active_enrollments": active_enrollments,
            "completed_enrollments": completed_enrollments,
            "total_assignments": len(assignments),
            "pending_grades": total_pending_grades,
            "total_quizzes": len(quizzes),
            "total_quiz_attempts": len(all_attempts),
        },
        "courses": [{"id": c.id, "title": c.title} for c in courses],
        "assignments": assignment_summaries,
        "quizzes": quiz_summaries,
    }


@router.get("/{course_id}/gradebook")
def get_course_gradebook(
    course_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Mentor/admin gradebook & attendance report for a specific class."""
    require_mentor_or_admin(current_user)
    course = owned_course_or_404(db, course_id, current_user)

    module_ids = [m.id for m in (course.modules or [])]
    total_modules = len(module_ids)

    enrollments = (
        db.query(Enrollment)
        .filter(Enrollment.course_id == course_id)
        .order_by(Enrollment.enrolled_at.desc())
        .all()
    )
    enroll_by_uid = {e.user_id: e for e in enrollments}

    lesson_rows = (
        db.query(LessonProgress)
        .filter(LessonProgress.module_id.in_(module_ids))
        .all()
        if module_ids else []
    )
    completed_mods_by_uid: dict[int, int] = {}
    last_lesson_by_uid: dict[int, datetime] = {}
    for lp in lesson_rows:
        if lp.completed:
            completed_mods_by_uid[lp.user_id] = completed_mods_by_uid.get(lp.user_id, 0) + 1
        if lp.updated_at:
            prev = last_lesson_by_uid.get(lp.user_id)
            if prev is None or lp.updated_at > prev:
                last_lesson_by_uid[lp.user_id] = lp.updated_at

    assignments = (
        db.query(Assignment)
        .filter(Assignment.course_id == course_id)
        .order_by(Assignment.created_at.desc())
        .all()
    )
    assign_ids = [a.id for a in assignments]
    all_subs = (
        db.query(AssignmentSubmission)
        .filter(AssignmentSubmission.assignment_id.in_(assign_ids))
        .order_by(AssignmentSubmission.submitted_at.desc())
        .all()
        if assign_ids else []
    )
    subs_by_assign: dict[int, list[AssignmentSubmission]] = {}
    subs_by_uid: dict[int, list[AssignmentSubmission]] = {}
    for s in all_subs:
        subs_by_assign.setdefault(s.assignment_id, []).append(s)
        subs_by_uid.setdefault(s.user_id, []).append(s)

    quizzes = (
        db.query(Quiz)
        .filter(Quiz.course_id == course_id)
        .order_by(Quiz.created_at.desc())
        .all()
    )
    quiz_ids = [q.id for q in quizzes]
    all_attempts = (
        db.query(QuizAttempt)
        .filter(QuizAttempt.quiz_id.in_(quiz_ids))
        .order_by(QuizAttempt.submitted_at.desc())
        .all()
        if quiz_ids else []
    )
    att_by_quiz: dict[int, list[QuizAttempt]] = {}
    att_by_uid: dict[int, list[QuizAttempt]] = {}
    for att in all_attempts:
        att_by_quiz.setdefault(att.quiz_id, []).append(att)
        att_by_uid.setdefault(att.user_id, []).append(att)

    # Combine enrolled students + any student with submissions/attempts
    student_ids = set(enroll_by_uid.keys()) | set(subs_by_uid.keys()) | set(att_by_uid.keys())
    users_by_id = (
        {u.id: u for u in db.query(User).filter(User.id.in_(list(student_ids))).all()}
        if student_ids else {}
    )

    students_out = []
    for uid in student_ids:
        u = users_by_id.get(uid)
        enr = enroll_by_uid.get(uid)
        u_subs = subs_by_uid.get(uid, [])
        u_atts = att_by_uid.get(uid, [])
        comp_mods = completed_mods_by_uid.get(uid, 0)
        prog = enr.progress if enr else 0

        graded_scores = [s.score for s in u_subs if s.status == "graded" and s.score is not None]
        avg_assign = round(sum(graded_scores) / len(graded_scores), 1) if graded_scores else None

        # Best score per quiz for this student
        best_by_quiz: dict[int, QuizAttempt] = {}
        for att in u_atts:
            prev = best_by_quiz.get(att.quiz_id)
            if prev is None or att.score > prev.score:
                best_by_quiz[att.quiz_id] = att
        quizzes_passed = sum(1 for a in best_by_quiz.values() if a.passed)
        avg_quiz = (
            round(sum(a.score for a in best_by_quiz.values()) / len(best_by_quiz), 1)
            if best_by_quiz else None
        )

        # Last activity timestamp
        candidates = [
            dt for dt in (
                [enr.enrolled_at if enr else None, last_lesson_by_uid.get(uid)]
                + [s.submitted_at for s in u_subs]
                + [a.submitted_at for a in u_atts]
            )
            if dt is not None
        ]
        last_activity = max(candidates) if candidates else None

        if prog >= 100 or (enr and enr.completed_at):
            attendance_status = "Completed"
        elif prog > 0 or comp_mods > 0 or u_subs or u_atts:
            attendance_status = "Active"
        else:
            attendance_status = "Enrolled"

        students_out.append({
            "user_id": uid,
            "full_name": u.full_name if u else f"Student #{uid}",
            "email": u.email if u else "",
            "enrolled_at": enr.enrolled_at if enr else None,
            "progress": prog,
            "completed_modules": comp_mods,
            "total_modules": total_modules,
            "attendance_status": attendance_status,
            "assignments_submitted": len(u_subs),
            "assignments_total": len(assignments),
            "avg_assignment_score": avg_assign,
            "quizzes_attempted": len(best_by_quiz),
            "quizzes_passed": quizzes_passed,
            "quizzes_total": len(quizzes),
            "avg_quiz_score": avg_quiz,
            "last_activity_at": last_activity,
        })

    students_out.sort(key=lambda item: (item["progress"], item["assignments_submitted"], item["quizzes_attempted"]), reverse=True)

    assignments_out = []
    pending_grades = 0
    for a in assignments:
        subs = subs_by_assign.get(a.id, [])
        graded_cnt = sum(1 for s in subs if s.status == "graded")
        pend_cnt = len(subs) - graded_cnt
        pending_grades += pend_cnt
        assignments_out.append({
            "id": a.id,
            "title": a.title,
            "instructions": a.instructions,
            "course_id": a.course_id,
            "due_at": a.due_at,
            "points": a.points or 100,
            "is_published": bool(a.is_published),
            "submission_count": len(subs),
            "graded_count": graded_cnt,
            "pending_count": pend_cnt,
            "submissions": [_serialize_submission(s).model_dump() for s in subs],
        })

    quizzes_out = []
    for q in quizzes:
        atts = att_by_quiz.get(q.id, [])
        unique_cnt = len({a.user_id for a in atts})
        pass_cnt = sum(1 for a in atts if a.passed)
        avg_sc = round(sum(a.score for a in atts) / len(atts), 1) if atts else None
        counts_by_uid: dict[int, int] = {}
        for a in atts:
            counts_by_uid[a.user_id] = counts_by_uid.get(a.user_id, 0) + 1
        quizzes_out.append({
            "id": q.id,
            "title": q.title,
            "description": q.description,
            "course_id": q.course_id,
            "time_limit_minutes": q.time_limit_minutes or 10,
            "max_attempts": max(1, int(q.max_attempts or 1)),
            "show_answers": bool(q.show_answers),
            "is_published": bool(q.is_published),
            "questions": q.questions or [],
            "attempt_count": len(atts),
            "unique_students": unique_cnt,
            "pass_count": pass_cnt,
            "avg_score": avg_sc,
            "attempts": [
                _serialize_attempt(
                    a,
                    attempts_used=counts_by_uid.get(a.user_id, 1),
                    effective_max_attempts=_effective_max_attempts(q, a.user_id),
                ).model_dump()
                for a in atts
            ],
        })

    all_quiz_scores = [a.score for a in all_attempts]
    overall_avg_quiz = round(sum(all_quiz_scores) / len(all_quiz_scores), 1) if all_quiz_scores else None

    return {
        "course_id": course.id,
        "course_title": course.title,
        "total_modules": total_modules,
        "enrolled_count": len(enrollments),
        "active_count": sum(1 for s in students_out if s["attendance_status"] in ("Active", "Completed")),
        "completed_count": sum(1 for s in students_out if s["attendance_status"] == "Completed"),
        "pending_grades": pending_grades,
        "avg_quiz_score": overall_avg_quiz,
        "students": students_out,
        "assignments": assignments_out,
        "quizzes": quizzes_out,
    }


@router.get("/{course_id}", response_model=CourseDetail)
def get_course(
    course_id:    int,
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Get full course detail including all modules and user progress."""
    seed_courses_if_enabled(db)

    role = (current_user.role or "").lower()
    course = db.query(Course).filter(Course.id == course_id).first()
    if not course:
        raise HTTPException(status_code=404, detail="Course not found")

    if role == "admin":
        pass
    elif role == "mentor":
        if not course.is_published and course.created_by != current_user.id:
            raise HTTPException(status_code=404, detail="Course not found")
    else:
        if not course.is_published:
            raise HTTPException(status_code=404, detail="Course not found")

    # Check enrollment
    enrollment = db.query(Enrollment).filter(
        Enrollment.user_id  == current_user.id,
        Enrollment.course_id == course_id,
    ).first()

    # Get completed modules for this user
    completed_ids = {
        lp.module_id
        for lp in db.query(LessonProgress).filter(
            LessonProgress.user_id   == current_user.id,
            LessonProgress.completed == True,
        ).all()
    }

    modules = [
        ModuleOut(
            id               = m.id,
            title            = m.title,
            description      = m.description,
            video_url        = m.video_url,
            duration_minutes = m.duration_minutes,
            order            = m.order,
            completed        = m.id in completed_ids,
        )
        for m in course.modules
    ]

    return CourseDetail(
        **_course_card_kwargs(
            course, current_user,
            is_enrolled=(enrollment is not None),
            progress=(enrollment.progress if enrollment else 0),
            db=db,
        ),
        instructor_bio=course.instructor_bio,
        modules=modules,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  POST /classrooms/{id}/enroll
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/{course_id}/enroll", response_model=EnrollResponse)
def enroll(
    course_id:    int,
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Enroll the current user in a course or scheduled live class."""
    require_mentee(current_user)
    course = db.query(Course).filter(
        Course.id == course_id,
        Course.is_published == True,
    ).first()
    if not course:
        raise HTTPException(status_code=404, detail="Course not found")

    existing = db.query(Enrollment).filter(
        Enrollment.user_id   == current_user.id,
        Enrollment.course_id == course_id,
    ).first()

    if existing:
        raise HTTPException(status_code=400, detail="Already enrolled in this course")

    if course.max_seats is not None:
        current_count = db.query(Enrollment).filter(Enrollment.course_id == course_id).count()
        if current_count >= course.max_seats:
            raise HTTPException(status_code=400, detail="This class has reached its maximum seat capacity")

    # Enforce verified Paystack payment for paid classes whenever Paystack is configured
    if course.is_paid and (course.price_ngn or 0) > 0:
        from payments import Payment, is_paystack_configured

        if is_paystack_configured():
            paid_row = db.query(Payment).filter(
                Payment.user_id == current_user.id,
                Payment.item_type == "course",
                Payment.item_id == course_id,
                Payment.status == "paid",
            ).first()
            if not paid_row:
                raise HTTPException(
                    status_code=status.HTTP_402_PAYMENT_REQUIRED,
                    detail=f"This is a paid class (₦{int(course.price_ngn):,}). Complete Paystack checkout to enroll.",
                )

    enrollment = Enrollment(user_id=current_user.id, course_id=course_id)
    db.add(enrollment)
    db.commit()
    db.refresh(enrollment)

    return EnrollResponse(
        message     = f"Successfully enrolled in '{course.title}'",
        course_id   = course_id,
        enrolled_at = enrollment.enrolled_at,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  POST /classrooms/{id}/progress
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/{course_id}/progress", response_model=ProgressResponse)
def update_progress(
    course_id:    int,
    payload:      ProgressUpdate,
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Mark a lesson as complete and recalculate overall course progress."""
    require_mentee(current_user)
    # Must be enrolled
    enrollment = db.query(Enrollment).filter(
        Enrollment.user_id   == current_user.id,
        Enrollment.course_id == course_id,
    ).first()

    if not enrollment:
        raise HTTPException(status_code=400, detail="Not enrolled in this course")

    module = db.query(Module).filter(
        Module.id == payload.module_id,
        Module.course_id == course_id,
    ).first()
    if not module:
        raise HTTPException(status_code=404, detail="Module not found in this course")

    # Upsert lesson progress
    lp = db.query(LessonProgress).filter(
        LessonProgress.user_id   == current_user.id,
        LessonProgress.module_id == payload.module_id,
    ).first()

    if lp:
        lp.completed  = payload.completed
        lp.watch_time = max(lp.watch_time or 0, payload.watch_time)
    else:
        lp = LessonProgress(
            user_id   = current_user.id,
            module_id = payload.module_id,
            completed = payload.completed,
            watch_time = payload.watch_time or 0,
        )
        db.add(lp)

    db.flush()

    # Recalculate overall course progress
    total   = db.query(Module).filter(Module.course_id == course_id).count()
    done    = db.query(LessonProgress).join(Module).filter(
        Module.course_id           == course_id,
        LessonProgress.user_id     == current_user.id,
        LessonProgress.completed   == True,
    ).count()

    pct = int((done / total) * 100) if total > 0 else 0
    enrollment.progress = pct

    if pct == 100:
        enrollment.completed_at = datetime.now(timezone.utc)
    else:
        enrollment.completed_at = None

    db.commit()

    if pct == 100:
        course_obj = db.query(Course).filter(Course.id == course_id).first()
        if course_obj:
            from certificates import issue_certificate_if_eligible
            issue_certificate_if_eligible(db, current_user, course_obj, notify=True)

    return ProgressResponse(
        message         = "Progress updated",
        course_progress = pct,
    )
