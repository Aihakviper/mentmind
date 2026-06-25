"""
MentMinds FastAPI Application
Run with: uvicorn main:app --reload
"""
from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from database import engine, Base
from models import User
from dependencies import get_current_user
from router import auth, dashboard, mentors, classrooms, forum, opportunities, resources


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 Starting MentMinds API...")
    from routers.classrooms    import Course, Module, Enrollment, LessonProgress
    from routers.forum         import ForumTopic, ForumReply, ForumLike
    from routers.opportunities import Opportunity, Application
    from routers.resources     import Resource
    Base.metadata.create_all(bind=engine)
    print("✅ Database tables ready")
    yield
    print("👋 Shutting down...")


app = FastAPI(
    title       = "MentMinds API",
    description = "AI-powered mentorship platform",
    version     = "1.0.0",
    lifespan    = lifespan,
    docs_url    = "/docs",
    redoc_url   = "/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["http://localhost:5500", "http://127.0.0.1:5500",
                         "http://localhost:3000", "http://localhost:8000"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

app.include_router(auth.router,           prefix="/api")
app.include_router(dashboard.router,      prefix="/api")
app.include_router(mentors.router,        prefix="/api")
app.include_router(classrooms.router,     prefix="/api")
app.include_router(forum.router,          prefix="/api")
app.include_router(opportunities.router,  prefix="/api")
app.include_router(resources.router,      prefix="/api")


@app.get("/", tags=["Health"])
def root():
    return {
        "status":    "online",
        "message":   "MentMinds API 🎓",
        "docs":      "/docs",
        "endpoints": {
            "auth":          "/api/auth",
            "dashboard":     "/api/dashboard",
            "mentors":       "/api/mentors",
            "classrooms":    "/api/classrooms",
            "forum":         "/api/forum",
            "opportunities": "/api/opportunities",
            "resources":     "/api/resources",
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
