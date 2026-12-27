"""
Phase 2 Integration Tests:
- Full profile editing + ML v2 matching feature activation
- Real acceptance rate recalculation
- 1-on-1 session booking, confirmation, completion, stat awards, and reviews
- Direct mentor-mentee messaging with authorization & unread counts
"""
from datetime import datetime, timedelta, timezone

from models import User
from security import hash_password


def _register_and_login(client, email: str, full_name: str, role: str, extra: dict | None = None) -> tuple[dict, str]:
    payload = {
        "email": email,
        "full_name": full_name,
        "password": "Password123",
        "confirm_password": "Password123",
        "role": role,
    }
    if extra:
        payload.update(extra)
    reg = client.post("/api/auth/register", json=payload)
    assert reg.status_code == 201, reg.text
    login = client.post("/api/auth/login", json={"email": email, "password": "Password123"})
    assert login.status_code == 200, login.text
    data = login.json()
    return data["user"], data["tokens"]["access_token"]


def _create_admin_token(client, db_session) -> str:
    existing = db_session.query(User).filter(User.email == "admin2@mentminds.com").first()
    if not existing:
        admin = User(
            email="admin2@mentminds.com",
            full_name="Phase2 Admin",
            hashed_password=hash_password("AdminPass123"),
            role="admin",
            is_verified=True,
            is_active=True,
        )
        db_session.add(admin)
        db_session.commit()
    login = client.post("/api/auth/login", json={"email": "admin2@mentminds.com", "password": "AdminPass123"})
    assert login.status_code == 200
    return login.json()["tokens"]["access_token"]


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _verify_mentor(client, admin_token: str) -> int:
    pending = client.get("/api/admin/mentors?status=pending", headers=_auth(admin_token)).json()
    assert len(pending) >= 1
    mentor_id = pending[0]["id"]
    res = client.patch(
        f"/api/admin/mentors/{mentor_id}/verify",
        headers=_auth(admin_token),
        json={"status": "verified"},
    )
    assert res.status_code == 200
    return mentor_id


def test_profile_update_activates_ml_v2_features(client, db_session):
    mentee, mentee_token = _register_and_login(client, "p2_mentee@mentminds.com", "Sadiq Musa", "mentee")
    _, mentor_token = _register_and_login(client, "p2_mentor@mentminds.com", "Kemi Ade", "mentor")
    admin_token = _create_admin_token(client, db_session)

    # Update mentee profile with rich matching attributes
    me_upd = client.put(
        "/api/auth/me/profile",
        headers=_auth(mentee_token),
        json={
            "location": "Lagos, Nigeria",
            "bio": "Aspiring fintech backend engineer",
            "current_level": "intermediate",
            "industry": "FinTech",
            "preferred_style": "hands-on",
            "availability_hours": 10,
            "areas_of_interest": ["Engineering", "Python"],
            "current_skills": ["Python", "SQL"],
            "goals": "Build scalable Python APIs in Nigerian fintech",
        },
    )
    assert me_upd.status_code == 200, me_upd.text
    me_data = me_upd.json()
    assert me_data["mentee_profile"]["industry"] == "FinTech"
    assert me_data["mentee_profile"]["preferred_style"] == "hands-on"
    assert set(me_data["mentee_profile"]["current_skills"]) == {"Python", "SQL"}

    # Update mentor profile with matching attributes
    m_upd = client.put(
        "/api/auth/me/profile",
        headers=_auth(mentor_token),
        json={
            "bio": "Senior Python engineer building fintech APIs at Paystack",
            "current_position": "Staff Engineer",
            "company": "Paystack",
            "industry": "FinTech",
            "years_of_experience": 9,
            "mentorship_style": "hands-on",
            "availability_hours": 10,
            "expertise_areas": ["Engineering", "Python"],
            "skills": ["Python", "SQL", "FastAPI"],
            "languages": ["English", "Yoruba"],
        },
    )
    assert m_upd.status_code == 200, m_upd.text
    assert m_upd.json()["mentor_profile"]["mentorship_style"] == "hands-on"

    mentor_id = _verify_mentor(client, admin_token)

    # Verify ML v2 feature vector reflects real stored attributes
    match_res = client.post(
        "/api/ml/match",
        headers=_auth(mentee_token),
        json={"mentor_id": mentor_id, "mentee_user_id": mentee["id"]},
    )
    assert match_res.status_code == 200, match_res.text
    feats = match_res.json()["features"]
    assert feats["style_match"] == 1.0
    assert feats["industry_match"] == 1.0
    assert feats["availability_compat"] == 1.0
    assert feats["skill_overlap"] > 0.5


def test_acceptance_rate_sessions_and_reviews_lifecycle(client, db_session):
    _, mentee1_token = _register_and_login(client, "s_mentee1@mentminds.com", "Zainab Ali", "mentee")
    _, mentee2_token = _register_and_login(client, "s_mentee2@mentminds.com", "Emeka Obi", "mentee")
    _, mentor_token = _register_and_login(client, "s_mentor@mentminds.com", "David Okoro", "mentor")
    admin_token = _create_admin_token(client, db_session)
    mentor_id = _verify_mentor(client, admin_token)

    # Booking before connection is accepted is forbidden
    when = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()
    blocked = client.post(
        "/api/sessions",
        headers=_auth(mentee1_token),
        json={"mentor_id": mentor_id, "topic": "Career Roadmap", "scheduled_at": when},
    )
    assert blocked.status_code == 403

    # Both mentees request connection; mentor accepts #1 and declines #2 -> 50% acceptance rate
    req1 = client.post(f"/api/mentors/{mentor_id}/connect", headers=_auth(mentee1_token), json={"message": "Hi!"})
    req2 = client.post(f"/api/mentors/{mentor_id}/connect", headers=_auth(mentee2_token), json={"message": "Hello!"})
    assert req1.status_code == 201 and req2.status_code == 201

    assert client.patch(
        f"/api/mentors/connections/{req1.json()['id']}",
        headers=_auth(mentor_token),
        json={"status": "accepted"},
    ).status_code == 200
    assert client.patch(
        f"/api/mentors/connections/{req2.json()['id']}",
        headers=_auth(mentor_token),
        json={"status": "declined"},
    ).status_code == 200

    mentor_me = client.get("/api/auth/me", headers=_auth(mentor_token)).json()
    assert mentor_me["mentor_profile"]["acceptance_rate"] == 50.0

    # Mentee 1 books a 60-minute session
    booked = client.post(
        "/api/sessions",
        headers=_auth(mentee1_token),
        json={
            "mentor_id": mentor_id,
            "topic": "System Design Interview Prep",
            "scheduled_at": when,
            "duration_minutes": 60,
            "meeting_channel": "google_meet",
            "notes": "Focus on scaling FastAPI services.",
        },
    )
    assert booked.status_code == 201, booked.text
    session_id = booked.json()["id"]

    # Mentee cannot self-confirm
    assert client.patch(
        f"/api/sessions/{session_id}",
        headers=_auth(mentee1_token),
        json={"status": "confirmed"},
    ).status_code == 403

    # Mentor confirms with meeting link
    confirmed = client.patch(
        f"/api/sessions/{session_id}",
        headers=_auth(mentor_token),
        json={"status": "confirmed", "meeting_link": "https://meet.google.com/abc-defg-hij"},
    )
    assert confirmed.status_code == 200
    assert confirmed.json()["status"] == "confirmed"
    assert confirmed.json()["meeting_link"] == "https://meet.google.com/abc-defg-hij"

    # Cannot review before completion
    assert client.post(
        f"/api/sessions/{session_id}/review",
        headers=_auth(mentee1_token),
        json={"rating": 5, "feedback": "Great"},
    ).status_code == 400

    # Mentor marks completed -> stats awarded to both mentor and mentee
    completed = client.patch(
        f"/api/sessions/{session_id}",
        headers=_auth(mentor_token),
        json={"status": "completed", "mentor_notes": "Strong progress on DB indexing."},
    )
    assert completed.status_code == 200
    assert completed.json()["status"] == "completed"

    mentee_after = client.get("/api/auth/me", headers=_auth(mentee1_token)).json()["mentee_profile"]
    assert mentee_after["total_points"] == 50
    assert mentee_after["completed_tasks"] == 1
    assert mentee_after["learning_hours"] == 1.0

    mentor_after = client.get("/api/auth/me", headers=_auth(mentor_token)).json()["mentor_profile"]
    assert mentor_after["total_sessions"] == 1

    # Mentee submits 5-star review -> mentor rating updates to 5.0
    rev = client.post(
        f"/api/sessions/{session_id}/review",
        headers=_auth(mentee1_token),
        json={"rating": 5, "feedback": "Super practical advice!"},
    )
    assert rev.status_code == 201, rev.text

    # Duplicate review blocked
    assert client.post(
        f"/api/sessions/{session_id}/review",
        headers=_auth(mentee1_token),
        json={"rating": 4},
    ).status_code == 400

    reviews_resp = client.get(f"/api/sessions/mentor/{mentor_id}/reviews", headers=_auth(mentee1_token)).json()
    assert reviews_resp["average_rating"] == 5.0
    assert reviews_resp["total_reviews"] == 1


def test_direct_messaging_and_unread_tracking(client, db_session):
    _, mentee_token = _register_and_login(client, "dm_mentee@mentminds.com", "Aisha Bello", "mentee")
    _, outsider_token = _register_and_login(client, "dm_other@mentminds.com", "Outsider User", "mentee")
    _, mentor_token = _register_and_login(client, "dm_mentor@mentminds.com", "Tobi Lawal", "mentor")
    admin_token = _create_admin_token(client, db_session)
    mentor_id = _verify_mentor(client, admin_token)

    conn = client.post(f"/api/mentors/{mentor_id}/connect", headers=_auth(mentee_token), json={"message": "Hi!"})
    conn_id = conn.json()["id"]

    # Blocked while connection is still pending
    assert client.post(
        f"/api/messages/threads/{conn_id}",
        headers=_auth(mentee_token),
        json={"content": "Can we chat?"},
    ).status_code == 403

    # Accept connection
    client.patch(f"/api/mentors/connections/{conn_id}", headers=_auth(mentor_token), json={"status": "accepted"})

    # Outsider is still blocked
    assert client.get(f"/api/messages/threads/{conn_id}", headers=_auth(outsider_token)).status_code == 403

    # Mentee sends message -> mentor unread count becomes 1
    sent = client.post(
        f"/api/messages/threads/{conn_id}",
        headers=_auth(mentee_token),
        json={"content": "Good afternoon! Ready for our kickoff session."},
    )
    assert sent.status_code == 201
    assert sent.json()["is_mine"] is True

    assert client.get("/api/messages/unread-count", headers=_auth(mentor_token)).json()["unread_count"] == 1
    mentor_threads = client.get("/api/messages/threads", headers=_auth(mentor_token)).json()
    assert len(mentor_threads) == 1
    assert mentor_threads[0]["unread_count"] == 1
    assert "kickoff" in mentor_threads[0]["last_message"]

    # Mentor opens thread -> marks message read
    msgs = client.get(f"/api/messages/threads/{conn_id}", headers=_auth(mentor_token)).json()
    assert len(msgs) == 1
    assert msgs[0]["is_mine"] is False
    assert client.get("/api/messages/unread-count", headers=_auth(mentor_token)).json()["unread_count"] == 0
