"""
Bounded, query-aware context retrieval for MentMinds AI Mentor / Teaching Co-Pilot.

Designed to stay O(1) in prompt size even when a mentor has 1,000+ mentees:
- Mentors receive SQL-aggregated cohort stats (level split, top interests/skills,
  pending work) + up to 5 query-matched or recently connected mentees + up to 6
  owned classes/resources.
- Mentees receive their own learning state, enrolled courses, connected mentors,
  upcoming sessions, mentor assignment feedback, and top query-matched resources
  uploaded by their connected mentors.
"""
from collections import Counter
import re
from typing import Any

from sqlalchemy import func
from sqlalchemy.orm import Session

from classrooms import Assignment, AssignmentSubmission, Course, Enrollment, Quiz, QuizAttempt
from mentors import MentorshipRequest
from models import MenteeProfile, MentorProfile, User
from resources import Resource
from sessions import MentorshipSession

MAX_CONTEXT_CHARS = 2600
MAX_MENTEE_SAMPLES = 5
MAX_RESOURCES = 8
MAX_COURSES = 6


def _tokenize(text: str) -> set[str]:
    if not text:
        return set()
    return {w for w in re.findall(r"[a-z0-9]{3,}", text.lower())}


def _keyword_score(query_tokens: set[str], *fields: Any) -> int:
    if not query_tokens:
        return 0
    blob = " ".join(str(f or "") for f in fields).lower()
    return sum(1 for tok in query_tokens if tok in blob)


def _trim(text: str, limit: int = 120) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3].rstrip() + "..."


def build_mentor_context(user: User, db: Session, query: str = "") -> tuple[str, dict]:
    """Build compact, scalable cohort & teaching context for a mentor."""
    mentor = db.query(MentorProfile).filter(MentorProfile.user_id == user.id).first()
    if not mentor:
        return "", {"role": "mentor", "connected_mentees": 0, "courses": 0, "resources": 0}

    q_tokens = _tokenize(query)

    # 1. Aggregate connection counts
    accepted_reqs = (
        db.query(MentorshipRequest)
        .filter(
            MentorshipRequest.mentor_id == mentor.id,
            MentorshipRequest.status == "accepted",
        )
        .order_by(MentorshipRequest.updated_at.desc(), MentorshipRequest.created_at.desc())
        .all()
    )
    pending_req_count = (
        db.query(func.count(MentorshipRequest.id))
        .filter(
            MentorshipRequest.mentor_id == mentor.id,
            MentorshipRequest.status == "pending",
        )
        .scalar()
        or 0
    )

    total_mentees = len(accepted_reqs)
    mentee_user_ids = [r.mentee_user_id for r in accepted_reqs]

    # 2. Aggregate cohort level / interest / skill distributions safely
    level_counts: Counter[str] = Counter()
    interest_counts: Counter[str] = Counter()
    skill_counts: Counter[str] = Counter()
    profiles_by_uid: dict[int, MenteeProfile] = {}

    if mentee_user_ids:
        profiles = (
            db.query(MenteeProfile)
            .filter(MenteeProfile.user_id.in_(mentee_user_ids))
            .all()
        )
        for p in profiles:
            profiles_by_uid[p.user_id] = p
            level_counts[(p.current_level or "beginner").lower()] += 1
            for item in (p.areas_of_interest or []):
                if item:
                    interest_counts[str(item).strip()] += 1
            for item in (p.current_skills or []):
                if item:
                    skill_counts[str(item).strip()] += 1

    # 3. Mentor's courses, pending grading, sessions, and uploaded resources
    courses = (
        db.query(Course)
        .filter(Course.created_by == user.id)
        .order_by(Course.created_at.desc())
        .all()
    )
    total_enrolled = sum(len(c.enrollments or []) for c in courses)

    ungraded_subs = (
        db.query(func.count(AssignmentSubmission.id))
        .join(Assignment, AssignmentSubmission.assignment_id == Assignment.id)
        .filter(
            Assignment.created_by == user.id,
            AssignmentSubmission.status == "submitted",
        )
        .scalar()
        or 0
    )

    quiz_stats = (
        db.query(
            func.count(QuizAttempt.id),
            func.avg(QuizAttempt.score),
        )
        .join(Quiz, QuizAttempt.quiz_id == Quiz.id)
        .filter(Quiz.created_by == user.id)
        .first()
    )
    quiz_attempts_count = int(quiz_stats[0] or 0) if quiz_stats else 0
    avg_quiz_score = round(float(quiz_stats[1] or 0), 1) if quiz_stats and quiz_stats[1] is not None else None

    upcoming_sessions = (
        db.query(MentorshipSession)
        .filter(
            MentorshipSession.mentor_id == mentor.id,
            MentorshipSession.status.in_(["requested", "confirmed"]),
        )
        .order_by(MentorshipSession.scheduled_at.asc())
        .limit(5)
        .all()
    )

    mentor_resources = (
        db.query(Resource)
        .filter(Resource.uploaded_by == user.id)
        .order_by(Resource.created_at.desc())
        .limit(MAX_RESOURCES)
        .all()
    )

    # 4. Select up to MAX_MENTEE_SAMPLES mentees (prioritizing any name/topic mentioned in query)
    scored_reqs: list[tuple[int, int, MentorshipRequest]] = []
    for idx, req in enumerate(accepted_reqs):
        m_user = req.mentee_user
        prof = profiles_by_uid.get(req.mentee_user_id)
        score = _keyword_score(
            q_tokens,
            m_user.full_name if m_user else "",
            req.message or "",
            prof.goals if prof else "",
            " ".join(prof.areas_of_interest or []) if prof else "",
            " ".join(prof.current_skills or []) if prof else "",
        )
        scored_reqs.append((score, -idx, req))
    scored_reqs.sort(key=lambda x: (x[0], x[1]), reverse=True)
    sampled_reqs = [item[2] for item in scored_reqs[:MAX_MENTEE_SAMPLES]]

    # Fetch enrollments only for sampled mentees (bounded query)
    sample_uids = [r.mentee_user_id for r in sampled_reqs]
    enroll_by_uid: dict[int, list[str]] = {uid: [] for uid in sample_uids}
    if sample_uids:
        sample_enr = (
            db.query(Enrollment)
            .filter(Enrollment.user_id.in_(sample_uids))
            .all()
        )
        for enr in sample_enr:
            if enr.course:
                enroll_by_uid.setdefault(enr.user_id, []).append(
                    f"{enr.course.title} ({enr.progress or 0}%)"
                )

    # 5. Format compact grounded prompt block
    lines = ["[LIVE MENTMINDS COHORT CONTEXT]"]
    lines.append(
        f"Totals: {total_mentees} connected mentees, {pending_req_count} pending requests, "
        f"{len(courses)} classes ({total_enrolled} enrollments), "
        f"{len(upcoming_sessions)} upcoming/requested 1-on-1 sessions, "
        f"{ungraded_subs} ungraded assignment submissions."
    )
    if level_counts:
        levels_str = ", ".join(f"{k}: {v}" for k, v in level_counts.most_common())
        lines.append(f"Cohort levels: {levels_str}.")
    if interest_counts:
        top_int = ", ".join(f"{k} ({v})" for k, v in interest_counts.most_common(6))
        lines.append(f"Top mentee interests: {top_int}.")
    if skill_counts:
        top_sk = ", ".join(f"{k} ({v})" for k, v in skill_counts.most_common(6))
        lines.append(f"Top mentee current skills: {top_sk}.")
    if quiz_attempts_count > 0 and avg_quiz_score is not None:
        lines.append(f"Quiz performance across your classes: {avg_quiz_score}% avg over {quiz_attempts_count} attempts.")

    if sampled_reqs:
        header = (
            f"Mentee roster sample (showing {len(sampled_reqs)} of {total_mentees}; "
            "prioritized by your question & recency):"
        )
        lines.append(header)
        for req in sampled_reqs:
            m_user = req.mentee_user
            prof = profiles_by_uid.get(req.mentee_user_id)
            name = m_user.full_name if m_user else f"Mentee #{req.mentee_user_id}"
            lvl = (prof.current_level if prof else "beginner") or "beginner"
            interests = ", ".join((prof.areas_of_interest or [])[:3]) if prof else ""
            goals = _trim(prof.goals, 80) if prof and prof.goals else _trim(req.message, 80)
            tasks = prof.completed_tasks if prof else 0
            hrs = float(prof.learning_hours or 0) if prof else 0.0
            enr_str = ", ".join(enroll_by_uid.get(req.mentee_user_id, [])[:2])
            parts = [f"- {name} ({lvl}, {hrs:.1f}h, {tasks} tasks)"]
            if interests:
                parts.append(f"interests: {interests}")
            if goals:
                parts.append(f"goal/note: {goals}")
            if enr_str:
                parts.append(f"courses: {enr_str}")
            lines.append(" | ".join(parts))
    else:
        lines.append("Mentee roster: You currently have 0 accepted mentees.")

    if courses:
        lines.append("Your classes:")
        for c in courses[:MAX_COURSES]:
            fmt = "Live" if c.class_format == "live" else "Self-paced"
            price = f"NGN {c.price_ngn:,}" if c.is_paid and c.price_ngn else "Free"
            lines.append(
                f"- {c.title} ({fmt}, {price}, {len(c.enrollments or [])} enrolled, {c.level})"
            )

    if mentor_resources:
        lines.append("Your uploaded resources:")
        for r in mentor_resources[:5]:
            lines.append(f"- {r.title} [{r.file_type.upper()}] ({r.category or 'General'}): {_trim(r.description, 80)}")

    if upcoming_sessions:
        lines.append("Upcoming/requested 1-on-1 sessions:")
        for s in upcoming_sessions[:3]:
            m_name = s.mentee_user.full_name if s.mentee_user else "Mentee"
            lines.append(f"- {s.topic} with {m_name} ({s.status}, {s.scheduled_at.strftime('%Y-%m-%d %H:%M UTC') if s.scheduled_at else 'TBD'})")

    context_text = "\n".join(lines)[:MAX_CONTEXT_CHARS]
    summary = {
        "role": "mentor",
        "connected_mentees": total_mentees,
        "pending_requests": int(pending_req_count),
        "courses": len(courses),
        "resources": len(mentor_resources),
        "ungraded_submissions": int(ungraded_subs),
        "upcoming_sessions": len(upcoming_sessions),
    }
    return context_text, summary


def build_mentee_context(user: User, db: Session, query: str = "") -> tuple[str, dict]:
    """Build compact learning & mentor-resource context for a mentee."""
    profile = db.query(MenteeProfile).filter(MenteeProfile.user_id == user.id).first()
    q_tokens = _tokenize(query)

    # 1. Accepted mentors
    accepted_conns = (
        db.query(MentorshipRequest)
        .filter(
            MentorshipRequest.mentee_user_id == user.id,
            MentorshipRequest.status == "accepted",
        )
        .all()
    )
    connected_mentor_user_ids = [
        c.mentor.user_id for c in accepted_conns if c.mentor and c.mentor.user_id
    ]
    mentor_names = [
        c.mentor.user.full_name for c in accepted_conns if c.mentor and c.mentor.user
    ]

    # 2. Enrolled courses
    enrollments = (
        db.query(Enrollment)
        .filter(Enrollment.user_id == user.id)
        .order_by(Enrollment.enrolled_at.desc())
        .limit(MAX_COURSES)
        .all()
    )
    enrolled_course_ids = [e.course_id for e in enrollments]
    course_creator_ids = [
        e.course.created_by for e in enrollments if e.course and e.course.created_by
    ]

    # 3. Resources from connected mentors OR linked to enrolled courses (query-ranked)
    relevant_uploader_ids = list(set(connected_mentor_user_ids + course_creator_ids))
    candidate_resources: list[Resource] = []
    if relevant_uploader_ids or enrolled_course_ids:
        res_q = db.query(Resource).filter(Resource.is_public == True)
        if relevant_uploader_ids and enrolled_course_ids:
            res_q = res_q.filter(
                Resource.uploaded_by.in_(relevant_uploader_ids)
                | Resource.course_id.in_(enrolled_course_ids)
            )
        elif relevant_uploader_ids:
            res_q = res_q.filter(Resource.uploaded_by.in_(relevant_uploader_ids))
        else:
            res_q = res_q.filter(Resource.course_id.in_(enrolled_course_ids))
        candidate_resources = res_q.order_by(Resource.created_at.desc()).limit(40).all()

    ranked_resources = sorted(
        candidate_resources,
        key=lambda r: (
            _keyword_score(q_tokens, r.title, r.description, r.category, r.file_type),
            r.id,
        ),
        reverse=True,
    )[:MAX_RESOURCES]

    # 4. Upcoming sessions & recent mentor grading feedback
    sessions = (
        db.query(MentorshipSession)
        .filter(
            MentorshipSession.mentee_user_id == user.id,
            MentorshipSession.status.in_(["requested", "confirmed", "completed"]),
        )
        .order_by(MentorshipSession.scheduled_at.desc())
        .limit(3)
        .all()
    )

    graded_subs = (
        db.query(AssignmentSubmission)
        .filter(
            AssignmentSubmission.user_id == user.id,
            AssignmentSubmission.status == "graded",
        )
        .order_by(AssignmentSubmission.graded_at.desc())
        .limit(3)
        .all()
    )

    # 5. Format compact grounded block
    lines = ["[LIVE MENTMINDS LEARNING CONTEXT]"]
    if profile:
        interests = ", ".join(profile.areas_of_interest or []) or "not set"
        skills = ", ".join(profile.current_skills or []) or "not set"
        lines.append(
            f"Profile: level={profile.current_level or 'beginner'}, "
            f"hours={float(profile.learning_hours or 0):.1f}h, "
            f"completed_tasks={profile.completed_tasks or 0}, points={profile.total_points or 0}."
        )
        lines.append(f"Interests: {interests} | Current skills: {skills}")
        if profile.goals:
            lines.append(f"Stated goals: {_trim(profile.goals, 160)}")

    if mentor_names:
        lines.append(f"Connected mentors: {', '.join(mentor_names[:5])}.")
    else:
        lines.append("Connected mentors: none yet.")

    if enrollments:
        lines.append("Enrolled classes:")
        for e in enrollments[:5]:
            if e.course:
                lines.append(
                    f"- {e.course.title} by {e.course.instructor_name or 'Mentor'} ({e.progress or 0}% complete)"
                )

    if ranked_resources:
        lines.append("Resources shared by your mentors & courses (cite these directly when helpful):")
        for r in ranked_resources:
            uploader_name = r.uploader.full_name if r.uploader else "Mentor"
            desc = _trim(r.description, 100)
            url_note = f" | link: {r.file_url}" if r.file_url else ""
            lines.append(
                f"- \"{r.title}\" [{(r.file_type or 'file').upper()}] by {uploader_name} ({r.category or 'General'}): {desc}{url_note}"
            )
    else:
        lines.append("Mentor resources: none uploaded by your connected mentors yet.")

    if graded_subs:
        lines.append("Recent mentor assignment feedback:")
        for sub in graded_subs:
            a_title = sub.assignment.title if sub.assignment else "Assignment"
            lines.append(f"- {a_title}: {sub.score} pts — {_trim(sub.feedback, 100)}")

    if sessions:
        lines.append("Recent/upcoming 1-on-1 sessions:")
        for s in sessions:
            m_name = s.mentor.user.full_name if s.mentor and s.mentor.user else "Mentor"
            note = f" | mentor note: {_trim(s.mentor_notes, 80)}" if s.mentor_notes else ""
            lines.append(f"- {s.topic} with {m_name} ({s.status}){note}")

    context_text = "\n".join(lines)[:MAX_CONTEXT_CHARS]
    summary = {
        "role": "mentee",
        "connected_mentors": len(mentor_names),
        "enrolled_courses": len(enrollments),
        "mentor_resources": len(ranked_resources),
        "sessions": len(sessions),
    }
    return context_text, summary


def build_user_ai_context(user: User, db: Session, query: str = "") -> tuple[str, dict]:
    role = (user.role or "mentee").lower()
    if role == "mentor":
        return build_mentor_context(user, db, query=query)
    if role == "mentee":
        return build_mentee_context(user, db, query=query)
    return "", {"role": role}
