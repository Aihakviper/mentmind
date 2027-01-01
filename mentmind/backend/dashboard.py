"""
Dashboard routes
GET  /dashboard/mentee        - Full mentee dashboard data (real DB-backed)
GET  /dashboard/mentor        - Full mentor dashboard data (real DB-backed)
POST /dashboard/update-stats  - Add learning hours / tasks / points
GET  /dashboard/badges        - Dynamically computed earned badges
"""
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from ai_matching import get_match_score
from database import get_db
from dependencies import get_current_user
from models import MenteeProfile, MentorProfile, User
from schemas import UserResponse

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


# ─────────────────────────────────────────────────────────────────────────────
#  Response / Request Schemas
# ─────────────────────────────────────────────────────────────────────────────

class StatsResponse(BaseModel):
    learning_hours: float
    completed_tasks: int
    total_points: int
    hours_change: str
    tasks_change: str
    points_change: str


class ProgressItem(BaseModel):
    id: int
    name: str
    icon: str
    progress: int
    status: str  # on_track | behind | completed


class WeeklyEngagement(BaseModel):
    labels: list[str]
    data: list[int]


class MentorMatch(BaseModel):
    id: int
    name: str
    position: Optional[str]
    company: Optional[str]
    match_score: float
    rating: float
    expertise_areas: list[str]
    avatar_url: Optional[str]


class Badge(BaseModel):
    id: int
    name: str
    icon: str
    color: str
    description: str


class MenteeDashboardResponse(BaseModel):
    user: UserResponse
    stats: StatsResponse
    learning_progress: list[ProgressItem]
    weekly_engagement: WeeklyEngagement
    mentor_matches: list[MentorMatch]
    badges: list[Badge]
    welcome_message: str
    progress_message: str


class MentorDashboardResponse(BaseModel):
    user: UserResponse
    stats: dict
    weekly_engagement: WeeklyEngagement
    welcome_message: str


class UpdateStatsRequest(BaseModel):
    learning_hours: Optional[float] = 0
    completed_tasks: Optional[int] = 0
    points: Optional[int] = 0


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers (real DB queries — no hardcoded demo placeholders)
# ─────────────────────────────────────────────────────────────────────────────

def get_top_matches(db: Session, mentee_profile: MenteeProfile, top_k: int = 3) -> list[MentorMatch]:
    mentors = db.query(MentorProfile).join(MentorProfile.user).filter(
        MentorProfile.verification_status == "verified",
        User.is_active == True,
        User.role == "mentor",
    ).all()

    results = [
        MentorMatch(
            id=m.id,
            name=m.user.full_name,
            position=m.current_position,
            company=m.company,
            match_score=get_match_score(m, mentee_profile),
            rating=float(m.rating or 0),
            expertise_areas=m.expertise_areas or [],
            avatar_url=m.user.profile_image,
        )
        for m in mentors
    ]
    results.sort(key=lambda x: x.match_score, reverse=True)
    return results[:top_k]


def get_mentee_weekly_engagement(db: Session, user_id: int) -> WeeklyEngagement:
    """Last 7 days count of lesson progress updates for a mentee."""
    from classrooms import LessonProgress

    today = datetime.now(timezone.utc).date()
    labels: list[str] = []
    data: list[int] = []

    for i in range(6, -1, -1):
        day = today - timedelta(days=i)
        labels.append(day.strftime("%a"))
        start_of_day = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc)
        end_of_day = start_of_day + timedelta(days=1)

        count = db.query(func.count(LessonProgress.id)).filter(
            LessonProgress.user_id == user_id,
            LessonProgress.updated_at >= start_of_day,
            LessonProgress.updated_at < end_of_day,
        ).scalar() or 0
        data.append(int(count))

    return WeeklyEngagement(labels=labels, data=data)


def get_mentor_weekly_engagement(db: Session, user_id: int, mentor_profile_id: int) -> WeeklyEngagement:
    """Last 7 days count of mentoring activity (incoming requests + published courses/assignments/quizzes)."""
    from classrooms import Assignment, Course, Quiz
    from mentors import MentorshipRequest

    today = datetime.now(timezone.utc).date()
    labels: list[str] = []
    data: list[int] = []

    for i in range(6, -1, -1):
        day = today - timedelta(days=i)
        labels.append(day.strftime("%a"))
        start_of_day = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc)
        end_of_day = start_of_day + timedelta(days=1)

        req_count = db.query(func.count(MentorshipRequest.id)).filter(
            MentorshipRequest.mentor_id == mentor_profile_id,
            MentorshipRequest.created_at >= start_of_day,
            MentorshipRequest.created_at < end_of_day,
        ).scalar() or 0

        course_count = db.query(func.count(Course.id)).filter(
            Course.created_by == user_id,
            Course.created_at >= start_of_day,
            Course.created_at < end_of_day,
        ).scalar() or 0

        assign_count = db.query(func.count(Assignment.id)).filter(
            Assignment.created_by == user_id,
            Assignment.created_at >= start_of_day,
            Assignment.created_at < end_of_day,
        ).scalar() or 0

        quiz_count = db.query(func.count(Quiz.id)).filter(
            Quiz.created_by == user_id,
            Quiz.created_at >= start_of_day,
            Quiz.created_at < end_of_day,
        ).scalar() or 0

        data.append(int(req_count + course_count + assign_count + quiz_count))

    return WeeklyEngagement(labels=labels, data=data)


def get_real_learning_progress(db: Session, user_id: int) -> list[ProgressItem]:
    """Build learning progress cards from actual course enrollments."""
    from classrooms import Course, Enrollment

    enrollments = (
        db.query(Enrollment)
        .join(Course, Enrollment.course_id == Course.id)
        .filter(Enrollment.user_id == user_id)
        .order_by(Enrollment.enrolled_at.desc())
        .limit(6)
        .all()
    )

    items: list[ProgressItem] = []
    for enr in enrollments:
        if not enr.course:
            continue
        pct = int(enr.progress or 0)
        status_label = "completed" if pct >= 100 else ("on_track" if pct >= 50 else "behind")
        code = (enr.course.category or enr.course.title or "CR").strip()[:2].upper()
        items.append(
            ProgressItem(
                id=enr.course.id,
                name=enr.course.title,
                icon=code,
                progress=pct,
                status=status_label,
            )
        )
    return items


def compute_weekly_stat_deltas(db: Session, user_id: int) -> tuple[str, str, str]:
    """Compute truthful week-over-week activity indicators from LessonProgress."""
    from classrooms import LessonProgress

    now = datetime.now(timezone.utc)
    week_ago = now - timedelta(days=7)
    two_weeks_ago = now - timedelta(days=14)

    this_week_watch_s = db.query(func.coalesce(func.sum(LessonProgress.watch_time), 0)).filter(
        LessonProgress.user_id == user_id,
        LessonProgress.updated_at >= week_ago,
    ).scalar() or 0

    prev_week_watch_s = db.query(func.coalesce(func.sum(LessonProgress.watch_time), 0)).filter(
        LessonProgress.user_id == user_id,
        LessonProgress.updated_at >= two_weeks_ago,
        LessonProgress.updated_at < week_ago,
    ).scalar() or 0

    this_week_completed = db.query(func.count(LessonProgress.id)).filter(
        LessonProgress.user_id == user_id,
        LessonProgress.completed == True,
        LessonProgress.updated_at >= week_ago,
    ).scalar() or 0

    if prev_week_watch_s > 0:
        pct_change = round(((this_week_watch_s - prev_week_watch_s) / prev_week_watch_s) * 100)
        hours_change = f"{'+' if pct_change >= 0 else ''}{pct_change}% vs last wk"
    else:
        hrs = round(float(this_week_watch_s) / 3600.0, 1)
        hours_change = f"+{hrs}h this wk"

    tasks_change = f"+{int(this_week_completed)} this wk"
    points_change = f"+{int(this_week_completed) * 20} pts"
    return hours_change, tasks_change, points_change


def compute_earned_badges(db: Session, user: User, profile: Optional[MenteeProfile]) -> list[Badge]:
    """Derive earned badges from real user activity in the database."""
    from classrooms import Enrollment, LessonProgress
    from forum import ForumReply, ForumTopic
    from mentors import MentorshipRequest

    badges: list[Badge] = []

    enrolled_count = db.query(func.count(Enrollment.id)).filter(
        Enrollment.user_id == user.id
    ).scalar() or 0
    completed_courses = db.query(func.count(Enrollment.id)).filter(
        Enrollment.user_id == user.id,
        Enrollment.progress >= 100,
    ).scalar() or 0
    completed_lessons = db.query(func.count(LessonProgress.id)).filter(
        LessonProgress.user_id == user.id,
        LessonProgress.completed == True,
    ).scalar() or 0
    forum_posts = (
        (db.query(func.count(ForumTopic.id)).filter(ForumTopic.user_id == user.id).scalar() or 0)
        + (db.query(func.count(ForumReply.id)).filter(ForumReply.user_id == user.id).scalar() or 0)
    )
    connections_sent = db.query(func.count(MentorshipRequest.id)).filter(
        MentorshipRequest.mentee_user_id == user.id
    ).scalar() or 0

    hours = float(profile.learning_hours or 0) if profile else 0.0
    tasks = int(profile.completed_tasks or 0) if profile else 0

    if enrolled_count >= 1 or completed_lessons >= 1:
        badges.append(Badge(
            id=1, name="First Step", icon="FS", color="blue",
            description="Started learning in a MentMinds classroom",
        ))
    if hours >= 10:
        badges.append(Badge(
            id=2, name="Fast Learner", icon="FL", color="gold",
            description="Logged 10 or more learning hours",
        ))
    if tasks >= 5 or completed_lessons >= 5:
        badges.append(Badge(
            id=3, name="Consistent Builder", icon="CB", color="green",
            description="Completed 5 or more lessons or tasks",
        ))
    if completed_courses >= 1:
        badges.append(Badge(
            id=4, name="Course Finisher", icon="CF", color="gold",
            description="Completed an entire classroom course",
        ))
    if forum_posts >= 1:
        badges.append(Badge(
            id=5, name="Community Voice", icon="CV", color="blue",
            description="Contributed a discussion or reply in the forum",
        ))
    if connections_sent >= 1:
        badges.append(Badge(
            id=6, name="Mentor Connected", icon="MC", color="pink",
            description="Reached out to a verified mentor",
        ))

    return badges


# ─────────────────────────────────────────────────────────────────────────────
#  MENTEE DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/mentee", response_model=MenteeDashboardResponse)
def mentee_dashboard(
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """
    Return everything the mentee dashboard needs in one call:
    user info, stats, real learning progress, weekly chart,
    top 3 AI mentor matches, and earned badges.
    """
    if current_user.role.lower() != "mentee":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"This endpoint is only for mentees. Your role is: '{current_user.role}'",
        )

    profile = db.query(MenteeProfile).filter(
        MenteeProfile.user_id == current_user.id
    ).first()

    if not profile:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Mentee profile not found",
        )

    hours_change, tasks_change, points_change = compute_weekly_stat_deltas(db, current_user.id)
    stats = StatsResponse(
        learning_hours=float(profile.learning_hours or 0),
        completed_tasks=profile.completed_tasks or 0,
        total_points=profile.total_points or 0,
        hours_change=hours_change,
        tasks_change=tasks_change,
        points_change=points_change,
    )

    progress_items = get_real_learning_progress(db, current_user.id)
    weekly = get_mentee_weekly_engagement(db, current_user.id)
    top_matches = get_top_matches(db, profile)
    badges = compute_earned_badges(db, current_user, profile)

    first_name = current_user.full_name.split()[0]
    if progress_items:
        active_count = len(progress_items)
        progress_msg = f"You have {active_count} active course{'s' if active_count != 1 else ''} in progress."
    else:
        progress_msg = "Explore Classrooms or connect with a mentor to start your learning journey."

    return MenteeDashboardResponse(
        user=UserResponse.model_validate(current_user),
        stats=stats,
        learning_progress=progress_items,
        weekly_engagement=weekly,
        mentor_matches=top_matches,
        badges=badges,
        welcome_message=f"Welcome back, {first_name}",
        progress_message=progress_msg,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  MENTOR DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/mentor", response_model=MentorDashboardResponse)
def mentor_dashboard(
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Return everything the mentor dashboard needs."""
    if current_user.role.lower() != "mentor":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"This endpoint is only for mentors. Your role is: '{current_user.role}'",
        )

    profile = db.query(MentorProfile).filter(
        MentorProfile.user_id == current_user.id
    ).first()

    if not profile:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Mentor profile not found",
        )

    from classrooms import Course
    from mentors import MentorshipRequest

    pending_requests = db.query(func.count(MentorshipRequest.id)).filter(
        MentorshipRequest.mentor_id == profile.id,
        MentorshipRequest.status == "pending",
    ).scalar() or 0

    courses_created = db.query(func.count(Course.id)).filter(
        Course.created_by == current_user.id
    ).scalar() or 0

    first_name = current_user.full_name.split()[0]
    stats = {
        "total_mentees": profile.total_mentees or 0,
        "total_sessions": profile.total_sessions or 0,
        "rating": float(profile.rating or 0),
        "acceptance_rate": float(profile.acceptance_rate or 0),
        "verification_status": profile.verification_status,
        "pending_requests": int(pending_requests),
        "courses_created": int(courses_created),
    }

    return MentorDashboardResponse(
        user=UserResponse.model_validate(current_user),
        stats=stats,
        weekly_engagement=get_mentor_weekly_engagement(db, current_user.id, profile.id),
        welcome_message=f"Welcome back, {first_name}",
    )


# ─────────────────────────────────────────────────────────────────────────────
#  UPDATE STATS  (mentee only)
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/update-stats")
def update_stats(
    payload:      UpdateStatsRequest,
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Add learning hours, tasks completed, and/or points to the mentee profile."""
    if current_user.role.lower() != "mentee":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Only mentees can update stats. Your role is: '{current_user.role}'",
        )

    profile = db.query(MenteeProfile).filter(
        MenteeProfile.user_id == current_user.id
    ).first()

    if not profile:
        raise HTTPException(status_code=404, detail="Mentee profile not found")

    if payload.learning_hours:
        profile.learning_hours = float(profile.learning_hours or 0) + payload.learning_hours
    if payload.completed_tasks:
        profile.completed_tasks = (profile.completed_tasks or 0) + payload.completed_tasks
    if payload.points:
        profile.total_points = (profile.total_points or 0) + payload.points

    db.commit()
    db.refresh(profile)

    return {
        "message": "Stats updated successfully",
        "stats": {
            "learning_hours": float(profile.learning_hours),
            "completed_tasks": profile.completed_tasks,
            "total_points": profile.total_points,
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
#  BADGES
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/badges")
def get_badges(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return the user's dynamically computed earned badges."""
    profile = db.query(MenteeProfile).filter(
        MenteeProfile.user_id == current_user.id
    ).first()
    earned = compute_earned_badges(db, current_user, profile)
    return {
        "badges": earned,
        "total_badges": len(earned),
    }
