"""
Resources routes
GET  /resources              - list all resources (filterable)
GET  /resources/{id}         - single resource detail
POST /resources              - upload resource (mentors only)
DELETE /resources/{id}       - delete resource (owner or admin)
GET  /resources/course/{id}  - resources for a specific course
"""
from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile, status
from sqlalchemy import Column, Integer, String, Text, Boolean, ForeignKey, DateTime, BigInteger
from sqlalchemy.orm import Session, relationship
from sqlalchemy.sql import func
from pydantic import BaseModel
from typing import Optional
from datetime import datetime, timezone
from decouple import config

from database import Base, get_db
from models import User
from dependencies import get_current_user
from storage import save_upload

router = APIRouter(prefix="/resources", tags=["Resources"])

ALLOWED_RESOURCE_TYPES = {
    "application/pdf": ".pdf",
    "application/msword": ".doc",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.ms-excel": ".xls",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.ms-powerpoint": ".ppt",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "text/csv": ".csv",
    "text/plain": ".txt",
    "application/zip": ".zip",
    "application/x-zip-compressed": ".zip",
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
}
EXT_TO_RESOURCE_KIND = {
    ".pdf": "pdf",
    ".doc": "doc",
    ".docx": "doc",
    ".xls": "xlsx",
    ".xlsx": "xlsx",
    ".ppt": "ppt",
    ".pptx": "ppt",
    ".csv": "csv",
    ".txt": "doc",
    ".zip": "zip",
    ".png": "image",
    ".jpg": "image",
    ".webp": "image",
    ".mp4": "video",
    ".webm": "video",
}
MAX_RESOURCE_BYTES = 50 * 1024 * 1024


# ─────────────────────────────────────────────────────────────────────────────
#  DB Model
# ─────────────────────────────────────────────────────────────────────────────

class Resource(Base):
    __tablename__ = "resources"

    id           = Column(Integer, primary_key=True, index=True)
    uploaded_by  = Column(Integer, ForeignKey("users.id"), nullable=False)
    course_id    = Column(Integer, nullable=True)          # optional link to a course
    title        = Column(String(255), nullable=False)
    description  = Column(Text, nullable=True)
    file_type    = Column(String(20))                      # pdf | video | xlsx | zip | doc | image
    file_size    = Column(String(30), nullable=True)       # "4.2 MB"
    file_url     = Column(String, nullable=True)           # actual download URL (future)
    category     = Column(String(100), nullable=True)      # Design | Engineering | General …
    is_public    = Column(Boolean, default=True)
    download_count = Column(Integer, default=0)
    created_at   = Column(DateTime(timezone=True), server_default=func.now())
    updated_at   = Column(DateTime(timezone=True), onupdate=func.now(), server_default=func.now())

    uploader = relationship("User")


# ─────────────────────────────────────────────────────────────────────────────
#  Schemas
# ─────────────────────────────────────────────────────────────────────────────

class UploaderOut(BaseModel):
    id: int
    full_name: str
    role: str
    profile_image: Optional[str]

    class Config:
        from_attributes = True


class ResourceOut(BaseModel):
    id: int
    title: str
    description: Optional[str]
    file_type: str
    file_size: Optional[str]
    file_url: Optional[str]
    category: Optional[str]
    course_id: Optional[int]
    is_public: bool
    download_count: int
    uploader: UploaderOut
    created_at: datetime
    time_ago: str

    class Config:
        from_attributes = True


class CreateResourceRequest(BaseModel):
    title: str
    description: Optional[str] = None
    file_type: str = "pdf"
    file_size: Optional[str] = None
    file_url: Optional[str] = None
    category: Optional[str] = "General"
    course_id: Optional[int] = None
    is_public: bool = True


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

FILE_ICONS = {
    "pdf":   "📄", "video": "🎬", "xlsx": "📊",
    "zip":   "📦", "doc":   "📝", "image": "🖼️",
    "ppt":   "📋", "csv":   "📈", "other": "📁",
}

def time_ago(dt: datetime) -> str:
    now  = datetime.now(timezone.utc)
    diff = now - dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else now - dt
    s    = int(diff.total_seconds())
    if s < 60:      return "just now"
    if s < 3600:    return f"{s//60}m ago"
    if s < 86400:   return f"{s//3600}h ago"
    if s < 604800:  return f"{s//86400}d ago"
    return dt.strftime("%b %d")


def to_out(r: Resource) -> ResourceOut:
    return ResourceOut(
        id             = r.id,
        title          = r.title,
        description    = r.description,
        file_type      = r.file_type,
        file_size      = r.file_size,
        file_url       = r.file_url,
        category       = r.category,
        course_id      = r.course_id,
        is_public      = r.is_public,
        download_count = r.download_count,
        uploader       = UploaderOut(
            id            = r.uploader.id,
            full_name     = r.uploader.full_name,
            role          = r.uploader.role,
            profile_image = r.uploader.profile_image,
        ),
        created_at = r.created_at,
        time_ago   = time_ago(r.created_at),
    )


def seed_resources_if_empty(db: Session, user_id: int):
    if not config("SEED_SAMPLE_DATA", default=False, cast=bool):
        return
    if db.query(Resource).count() > 0:
        return

    samples = [
        {
            "title": "Design System Guide",
            "description": "Comprehensive guide to building scalable design systems with Figma.",
            "file_type": "pdf",
            "file_size": "4.2 MB",
            "category": "Design",
        },
        {
            "title": "Token Structure Template",
            "description": "Excel template for organizing design tokens across platforms.",
            "file_type": "xlsx",
            "file_size": "1.1 MB",
            "category": "Design",
        },
        {
            "title": "Asset Pack v1",
            "description": "Complete asset pack with icons, illustrations and UI components.",
            "file_type": "zip",
            "file_size": "25 MB",
            "category": "Design",
        },
        {
            "title": "Portfolio Review Session #4",
            "description": "Recorded session covering portfolio best practices for junior designers.",
            "file_type": "video",
            "file_size": "850 MB",
            "category": "Career",
        },
        {
            "title": "React Component Library",
            "description": "Pre-built React components following atomic design principles.",
            "file_type": "zip",
            "file_size": "12 MB",
            "category": "Engineering",
        },
        {
            "title": "Career Roadmap Template",
            "description": "Plan your career path with this structured roadmap template.",
            "file_type": "doc",
            "file_size": "380 KB",
            "category": "Career",
        },
        {
            "title": "Python Data Analysis Notebook",
            "description": "Jupyter notebook with real-world data analysis examples using Nigerian datasets.",
            "file_type": "other",
            "file_size": "2.3 MB",
            "category": "Engineering",
        },
        {
            "title": "Interview Preparation Guide",
            "description": "50+ common technical interview questions with detailed answers.",
            "file_type": "pdf",
            "file_size": "1.8 MB",
            "category": "Career",
        },
    ]

    for s in samples:
        db.add(Resource(uploaded_by=user_id, **s))

    db.commit()


# ─────────────────────────────────────────────────────────────────────────────
#  POST /resources/upload   (upload real file to Supabase Storage / local)
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/upload")
async def upload_resource_file(
    request: Request,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
):
    """Upload a study resource file (PDF, DOC, XLSX, PPT, CSV, ZIP, image, video) and return its URL."""
    if current_user.role.lower() not in ["mentor", "admin"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only mentors and admins can upload resource files",
        )

    saved = await save_upload(
        file,
        folder="resources",
        allowed_types=ALLOWED_RESOURCE_TYPES,
        max_bytes=MAX_RESOURCE_BYTES,
        request=request,
        invalid_type_detail="Supported formats: PDF, DOC/DOCX, XLS/XLSX, PPT/PPTX, CSV, TXT, ZIP, PNG/JPG/WEBP, MP4/WEBM",
    )
    ext = "." + saved["file_name"].rsplit(".", 1)[-1].lower()
    return {
        "message": "Resource file uploaded",
        "file_url": saved["file_url"],
        "file_size": saved["file_size"],
        "file_type": EXT_TO_RESOURCE_KIND.get(ext, "other"),
        "file_name": saved["file_name"],
        "storage": saved["storage"],
    }


# ─────────────────────────────────────────────────────────────────────────────
#  GET /resources/course/{course_id}   (must be before /{id})
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/course/{course_id}", response_model=list[ResourceOut])
def resources_by_course(
    course_id:    int,
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Get resources linked to a specific course (includes private course files for enrolled/staff)."""
    seed_resources_if_empty(db, current_user.id)
    rows = (
        db.query(Resource)
        .filter(Resource.course_id == course_id)
        .order_by(Resource.created_at.desc())
        .all()
    )
    visible = [
        r for r in rows
        if r.is_public or _can_access_private_resource(r, current_user, db)
    ]
    return [to_out(r) for r in visible]


# ─────────────────────────────────────────────────────────────────────────────
#  GET /resources
# ─────────────────────────────────────────────────────────────────────────────

@router.get("", response_model=list[ResourceOut])
def list_resources(
    search:    Optional[str] = Query(None),
    category:  Optional[str] = Query(None),
    file_type: Optional[str] = Query(None),
    sort_by:   str           = Query("latest", description="latest | popular"),
    limit:     int           = Query(20, ge=1, le=100),
    offset:    int           = Query(0, ge=0),
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """List all public resources with optional search and filter."""
    seed_resources_if_empty(db, current_user.id)

    q = db.query(Resource).filter(Resource.is_public == True)

    if search:
        q = q.filter(
            Resource.title.ilike(f"%{search}%") |
            Resource.description.ilike(f"%{search}%")
        )

    if category and category.lower() != "all":
        q = q.filter(Resource.category.ilike(f"%{category}%"))

    if file_type:
        q = q.filter(Resource.file_type == file_type.lower())

    resources = q.all()

    if sort_by == "popular":
        resources.sort(key=lambda r: r.download_count, reverse=True)
    else:
        resources.sort(key=lambda r: r.created_at, reverse=True)

    return [to_out(r) for r in resources[offset: offset + limit]]


def _can_access_private_resource(r: Resource, current_user: User, db: Session) -> bool:
    """Check if user is allowed to access a private (is_public=False) mentor resource."""
    role = (current_user.role or "").lower()
    if role == "admin" or r.uploaded_by == current_user.id:
        return True

    from classrooms import Course, Enrollment
    from mentors import MentorshipRequest
    from models import MentorProfile

    # 1. Enrolled in the linked course (or any course by this mentor if unlinked)
    if r.course_id:
        enrolled = db.query(Enrollment).filter(
            Enrollment.user_id == current_user.id,
            Enrollment.course_id == r.course_id,
        ).first()
        if enrolled:
            return True
    else:
        mentor_course_ids = [
            c.id for c in db.query(Course.id).filter(Course.created_by == r.uploaded_by).all()
        ]
        if mentor_course_ids:
            enrolled_any = db.query(Enrollment).filter(
                Enrollment.user_id == current_user.id,
                Enrollment.course_id.in_(mentor_course_ids),
            ).first()
            if enrolled_any:
                return True

    # 2. Accepted mentorship connection with the uploading mentor
    mentor_prof = db.query(MentorProfile).filter(MentorProfile.user_id == r.uploaded_by).first()
    if mentor_prof:
        conn = db.query(MentorshipRequest).filter(
            MentorshipRequest.mentee_user_id == current_user.id,
            MentorshipRequest.mentor_id == mentor_prof.id,
            MentorshipRequest.status == "accepted",
        ).first()
        if conn:
            return True

    return False


@router.get("/{resource_id}/access")
async def get_resource_access_url(
    resource_id: int,
    expires_in: int = Query(300, ge=60, le=3600),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Authorize access to a resource and return a short-lived signed URL for private/Supabase files.
    """
    r = db.query(Resource).filter(Resource.id == resource_id).first()
    if not r:
        raise HTTPException(status_code=404, detail="Resource not found")

    if not r.is_public and not _can_access_private_resource(r, current_user, db):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This resource is restricted to enrolled or connected mentees of this mentor.",
        )

    if not r.file_url:
        raise HTTPException(status_code=404, detail="No file attached to this resource")

    from storage import create_signed_access_url

    access = await create_signed_access_url(r.file_url, expires_in=expires_in)
    r.download_count = (r.download_count or 0) + 1
    db.commit()

    return {
        "resource_id": r.id,
        "title": r.title,
        "is_public": bool(r.is_public),
        **access,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  GET /resources/{id}
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/{resource_id}", response_model=ResourceOut)
def get_resource(
    resource_id:  int,
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    r = db.query(Resource).filter(Resource.id == resource_id).first()
    if not r:
        raise HTTPException(status_code=404, detail="Resource not found")

    # Increment download count
    r.download_count += 1
    db.commit()

    return to_out(r)


# ─────────────────────────────────────────────────────────────────────────────
#  POST /resources   (mentors and admins only)
# ─────────────────────────────────────────────────────────────────────────────

@router.post("", response_model=ResourceOut, status_code=status.HTTP_201_CREATED)
def create_resource(
    payload:      CreateResourceRequest,
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Upload a new resource. Mentors and admins only."""
    if current_user.role.lower() not in ["mentor", "admin"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only mentors and admins can upload resources",
        )

    r = Resource(
        uploaded_by = current_user.id,
        title       = payload.title.strip(),
        description = payload.description,
        file_type   = payload.file_type.lower(),
        file_size   = payload.file_size,
        file_url    = payload.file_url,
        category    = payload.category,
        course_id   = payload.course_id,
        is_public   = payload.is_public,
    )
    db.add(r)
    db.commit()
    db.refresh(r)
    return to_out(r)


# ─────────────────────────────────────────────────────────────────────────────
#  DELETE /resources/{id}
# ─────────────────────────────────────────────────────────────────────────────

@router.delete("/{resource_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_resource(
    resource_id:  int,
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    r = db.query(Resource).filter(Resource.id == resource_id).first()
    if not r:
        raise HTTPException(status_code=404, detail="Resource not found")

    if r.uploaded_by != current_user.id and current_user.role.lower() != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You can only delete your own resources",
        )

    db.delete(r)
    db.commit()
