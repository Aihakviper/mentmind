"""
MentMinds FastAPI Application
Run with: uvicorn main:app --reload
"""
from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
from pathlib import Path
from decouple import config

from database import engine, Base, SessionLocal
from models import User, MentorProfile, MenteeProfile
from dependencies import get_current_user
from security import hash_password
import admin, auth, dashboard, mentors, classrooms, forum, opportunities, resources, ai_matching, ai_mentor, sessions, messages, payments, notifications, certificates


def seed_sample_profiles():
    from datetime import datetime, timedelta, timezone
    from classrooms import Module, LessonProgress, seed_courses_if_empty

    db = SessionLocal()
    try:
        mentor_count = db.query(MentorProfile).count()
        mentee_count = db.query(MenteeProfile).count()

        if mentor_count == 0:
            mentors = [
                {
                    "email": "david.okoro@mentminds.com",
                    "full_name": "David Okoro",
                    "password": "MentMind$123",
                    "role": "mentor",
                    "current_position": "Lead Product Designer",
                    "company": "NairaSoft",
                    "years_of_experience": 8,
                    "expertise_areas": ["Design", "UX", "Product"],
                    "rating": 4.7,
                    "total_mentees": 24,
                    "total_sessions": 56,
                    "acceptance_rate": 92.0,
                    "verification_status": "verified",
                    "availability": "Weeknights",
                    "languages": ["English"],
                },
                {
                    "email": "ngozi.eze@mentminds.com",
                    "full_name": "Ngozi Eze",
                    "password": "MentMind$123",
                    "role": "mentor",
                    "current_position": "Senior Data Engineer",
                    "company": "Paystack",
                    "years_of_experience": 10,
                    "expertise_areas": ["Engineering", "Python", "Data"],
                    "rating": 4.5,
                    "total_mentees": 18,
                    "total_sessions": 48,
                    "acceptance_rate": 88.0,
                    "verification_status": "verified",
                    "availability": "Flexible",
                    "languages": ["English"],
                },
                {
                    "email": "kemi.ade@mentminds.com",
                    "full_name": "Kemi Ade",
                    "password": "MentMind$123",
                    "role": "mentor",
                    "current_position": "Growth Marketing Lead",
                    "company": "Flutterwave",
                    "years_of_experience": 7,
                    "expertise_areas": ["Marketing", "Growth", "Strategy"],
                    "rating": 4.2,
                    "total_mentees": 14,
                    "total_sessions": 34,
                    "acceptance_rate": 85.0,
                    "verification_status": "verified",
                    "availability": "Weekends",
                    "languages": ["English"],
                },
            ]

            for mentor in mentors:
                user = User(
                    email=mentor["email"],
                    full_name=mentor["full_name"],
                    hashed_password=hash_password(mentor["password"]),
                    role=mentor["role"],
                    is_verified=True,
                    is_active=True,
                )
                db.add(user)
                db.flush()
                db.add(MentorProfile(
                    user_id=user.id,
                    current_position=mentor["current_position"],
                    company=mentor["company"],
                    years_of_experience=mentor["years_of_experience"],
                    expertise_areas=mentor["expertise_areas"],
                    rating=mentor["rating"],
                    total_mentees=mentor["total_mentees"],
                    total_sessions=mentor["total_sessions"],
                    acceptance_rate=mentor["acceptance_rate"],
                    verification_status=mentor["verification_status"],
                    availability=mentor["availability"],
                    languages=mentor["languages"],
                ))

        if mentee_count == 0:
            mentee_user = User(
                email="amina.yusuf@mentminds.com",
                full_name="Amina Yusuf",
                hashed_password=hash_password("MentMind$123"),
                role="mentee",
                is_verified=True,
                is_active=True,
            )
            db.add(mentee_user)
            db.flush()
            db.add(MenteeProfile(
                user_id=mentee_user.id,
                current_level="intermediate",
                areas_of_interest=["Design", "Product", "UX"],
                availability_hours=8,
                total_points=180,
                learning_hours=12.5,
                completed_tasks=9,
            ))

            # Seed sample classroom content and lesson progress for engagement tracking
            seed_courses_if_empty(db)
            modules = db.query(Module).limit(3).all()
            for i, module in enumerate(modules):
                db.add(LessonProgress(
                    user_id=mentee_user.id,
                    module_id=module.id,
                    completed=True,
                    watch_time=600 + i * 120,
                    updated_at=datetime.now(timezone.utc) - timedelta(days=i),
                ))

        if mentor_count == 0 or mentee_count == 0:
            db.commit()
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(" Starting MentMinds API...")
    from classrooms    import Course, Module, Enrollment, LessonProgress, Assignment, Quiz, AssignmentSubmission, QuizAttempt, CoursePost, CourseReview
    from forum         import ForumTopic, ForumReply, ForumLike
    from opportunities import Opportunity, Application
    from resources     import Resource
    from mentors       import MentorshipRequest, MentorRating, MenteeRating
    from sessions      import MentorshipSession, MentorReview
    from messages      import DirectMessage
    from payments      import Payment, MentorPayoutAccount, PayoutRequest
    from notifications import Notification
    from certificates  import CourseCertificate
    from admin         import AdminAuditLog
    from ai_matching   import MLMatchResult
    from ai_mentor     import ChatMessage
    Base.metadata.create_all(bind=engine)
    if engine.dialect.name == "postgresql":
        from sqlalchemy import text
        with engine.begin() as conn:
            conn.execute(text("""
                ALTER TABLE courses
                    ADD COLUMN IF NOT EXISTS class_format VARCHAR(20) NOT NULL DEFAULT 'self_paced',
                    ADD COLUMN IF NOT EXISTS is_paid BOOLEAN NOT NULL DEFAULT FALSE,
                    ADD COLUMN IF NOT EXISTS price_ngn INTEGER NOT NULL DEFAULT 0,
                    ADD COLUMN IF NOT EXISTS scheduled_at TIMESTAMPTZ,
                    ADD COLUMN IF NOT EXISTS meeting_link VARCHAR(500),
                    ADD COLUMN IF NOT EXISTS max_seats INTEGER;
            """))
            conn.execute(text("""
                ALTER TABLE quizzes
                    ADD COLUMN IF NOT EXISTS max_attempts INTEGER NOT NULL DEFAULT 1,
                    ADD COLUMN IF NOT EXISTS show_answers BOOLEAN NOT NULL DEFAULT FALSE,
                    ADD COLUMN IF NOT EXISTS extra_attempts_by_user JSON NOT NULL DEFAULT '{}'::json;
            """))
            conn.execute(text("""
                ALTER TABLE mentor_profiles
                    ADD COLUMN IF NOT EXISTS session_fee_ngn INTEGER NOT NULL DEFAULT 0;
            """))
            conn.execute(text("""
                ALTER TABLE mentorship_sessions
                    ADD COLUMN IF NOT EXISTS fee_ngn INTEGER NOT NULL DEFAULT 0,
                    ADD COLUMN IF NOT EXISTS payment_status VARCHAR(20) NOT NULL DEFAULT 'free';
            """))
    if config('SEED_SAMPLE_DATA', default=False, cast=bool):
        seed_sample_profiles()
    # Ensure no dangling pending mentorship requests remain attached to admin accounts
    cleanup_db = SessionLocal()
    try:
        admin_mentor_ids = [
            row[0]
            for row in cleanup_db.query(MentorProfile.id)
            .join(MentorProfile.user)
            .filter(User.role == "admin")
            .all()
        ]
        if admin_mentor_ids:
            cleanup_db.query(MentorshipRequest).filter(
                MentorshipRequest.mentor_id.in_(admin_mentor_ids),
                MentorshipRequest.status == "pending",
            ).update({"status": "declined"}, synchronize_session=False)
            cleanup_db.commit()
    except Exception:
        cleanup_db.rollback()
    finally:
        cleanup_db.close()
    print(" Database tables ready")
    yield
    print(" Shutting down...")


app = FastAPI(
    title       = "MentMinds API",
    description = "AI-powered mentorship platform",
    version     = "1.0.0",
    lifespan    = lifespan,
    docs_url    = "/docs",
    redoc_url   = "/redoc",
)

CORS_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in config(
        "CORS_ORIGINS",
        default=(
            "http://localhost:5500,http://127.0.0.1:5500,"
            "http://localhost:5501,http://127.0.0.1:5501,"
            "http://localhost:3000,http://localhost:8000,"
            "https://mentminds.vercel.app"
        ),
    ).split(",")
    if origin.strip()
]
if "https://mentminds.vercel.app" not in CORS_ORIGINS:
    CORS_ORIGINS.append("https://mentminds.vercel.app")

app.add_middleware(
    CORSMiddleware,
    allow_origins     = CORS_ORIGINS,
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

UPLOAD_ROOT = Path(__file__).resolve().parent / "uploads"
UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_ROOT)), name="uploads")

app.include_router(admin.router,          prefix="/api")
app.include_router(auth.router,           prefix="/api")
app.include_router(dashboard.router,      prefix="/api")
app.include_router(mentors.router,        prefix="/api")
app.include_router(classrooms.router,     prefix="/api")
app.include_router(forum.router,          prefix="/api")
app.include_router(opportunities.router,  prefix="/api")
app.include_router(resources.router,      prefix="/api")
app.include_router(ai_matching.router,     prefix="/api")
app.include_router(ai_mentor.router,      prefix="/api")
app.include_router(sessions.router,       prefix="/api")
app.include_router(messages.router,       prefix="/api")
app.include_router(payments.router,       prefix="/api")
app.include_router(notifications.router,  prefix="/api")
app.include_router(certificates.router,   prefix="/api")


@app.get("/", tags=["Health"])
def root():
    return {
        "status":    "online",
        "message":   "MentMinds API ",
        "docs":      "/docs",
        "endpoints": {
            "admin":         "/api/admin",
            "auth":          "/api/auth",
            "dashboard":     "/api/dashboard",
            "mentors":       "/api/mentors",
            "classrooms":    "/api/classrooms",
            "forum":         "/api/forum",
            "opportunities": "/api/opportunities",
            "resources":     "/api/resources",
            "ai_mentor":     "/api/ai-mentor",
            "sessions":      "/api/sessions",
            "messages":      "/api/messages",
            "payments":      "/api/payments",
            "notifications": "/api/notifications",
            "certificates":  "/api/certificates",
        }
    }

@app.get("/health", tags=["Health"])
def health():
    return {"status": "healthy"}

@app.get("/api/debug/me", tags=["Debug"])
def debug_me(current_user: User = Depends(get_current_user)):
    return {
        "id":          current_user.id,
        "email":       current_user.email,
        "full_name":   current_user.full_name,
        "role":        current_user.role,
        "is_verified": current_user.is_verified,
        "is_active":   current_user.is_active,
    }
