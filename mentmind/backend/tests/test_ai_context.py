"""
Tests for bounded, query-aware AI Mentor / Co-Pilot live context grounding:
- Mentor cohort aggregation stays strictly bounded even with many mentees
- Query-aware mentee name lookup pulls the named mentee into the sample
- Mentee context retrieves and ranks connected mentors' uploaded resources
- Context-summary endpoint returns accurate live counts for both roles
"""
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
    admin = User(
        email="ctx_admin@mentminds.com",
        full_name="Context Admin",
        hashed_password=hash_password("AdminPass123"),
        role="admin",
        is_verified=True,
        is_active=True,
    )
    db_session.add(admin)
    db_session.commit()
    login = client.post("/api/auth/login", json={"email": "ctx_admin@mentminds.com", "password": "AdminPass123"})
    return login.json()["tokens"]["access_token"]


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def test_mentor_context_scales_and_recaps_cohort(client, db_session):
    import ai_context
    import ai_mentor

    _, mentor_token = _register_and_login(
        client, "ctx_mentor@mentminds.com", "Aihak Coach", "mentor",
        {"expertise_areas": ["Python", "Data"]},
    )
    admin_token = _create_admin_token(client, db_session)
    mentor_id = client.get("/api/admin/mentors?status=pending", headers=_auth(admin_token)).json()[0]["id"]
    client.patch(f"/api/admin/mentors/{mentor_id}/verify", headers=_auth(admin_token), json={"status": "verified"})

    # Connect 8 mentees (more than MAX_MENTEE_SAMPLES=5) to verify bounded sampling + aggregation
    names = [
        "Zainab Bello", "Emeka Okafor", "Tunde Balogun", "Chiamaka Nwosu",
        "Sadiq Musa", "Aisha Lawal", "Kolawole Ade", "Ibrahim Danjuma",
    ]
    for idx, full_name in enumerate(names):
        _, m_tok = _register_and_login(
            client, f"ctx_m{idx}@mentminds.com", full_name, "mentee",
            {"areas_of_interest": ["Python", "Data"] if idx % 2 == 0 else ["Design", "Product"]},
        )
        req = client.post(
            f"/api/mentors/{mentor_id}/connect",
            headers=_auth(m_tok),
            json={"message": f"Goal for {full_name}: master backend APIs"},
        )
        client.patch(
            f"/api/mentors/connections/{req.json()['id']}",
            headers=_auth(mentor_token),
            json={"status": "accepted"},
        )

    # Mentor creates 1 class and uploads 1 resource
    client.post(
        "/api/classrooms",
        headers=_auth(mentor_token),
        json={"title": "Python Cohort", "category": "Engineering", "level": "beginner"},
    )
    client.post(
        "/api/resources",
        headers=_auth(mentor_token),
        json={
            "title": "Python API Checklist",
            "description": "Production FastAPI best practices",
            "file_type": "pdf",
            "category": "Engineering",
            "file_url": "https://cdn.example.com/python-checklist.pdf",
        },
    )

    mentor_user = db_session.query(User).filter(User.email == "ctx_mentor@mentminds.com").first()

    # 1. General cohort recap stays strictly bounded and includes aggregate totals
    ctx_general, summary = ai_context.build_user_ai_context(
        mentor_user, db_session, query="Give me a recap of my mentees and recommend steps to teach them"
    )
    assert len(ctx_general) <= ai_context.MAX_CONTEXT_CHARS
    assert "8 connected mentees" in ctx_general
    assert "showing 5 of 8" in ctx_general
    assert "Python Cohort" in ctx_general
    assert "Python API Checklist" in ctx_general
    assert summary["connected_mentees"] == 8
    assert summary["courses"] == 1
    assert summary["resources"] == 1

    # 2. Query-aware lookup pulls specifically named mentee ("Zainab") into the bounded sample
    prompt_named = ai_mentor.build_system_prompt(
        mentor_user, db_session, query="How is Zainab Bello doing and what should I teach her next?"
    )
    assert "Zainab Bello" in prompt_named

    # 3. Context summary endpoint returns live counts
    api_summary = client.get("/api/ai-mentor/context-summary", headers=_auth(mentor_token))
    assert api_summary.status_code == 200
    assert api_summary.json()["connected_mentees"] == 8


def test_mentee_context_retrieves_connected_mentor_resources(client, db_session):
    import ai_mentor

    _, mentee_token = _register_and_login(
        client, "res_mentee@mentminds.com", "Amaka Obi", "mentee",
        {"areas_of_interest": ["Python", "Engineering"]},
    )
    _, stranger_token = _register_and_login(
        client, "res_stranger@mentminds.com", "Unconnected Mentee", "mentee",
        {"areas_of_interest": ["Python"]},
    )
    _, mentor_token = _register_and_login(
        client, "res_mentor@mentminds.com", "Ngozi Eze", "mentor",
        {"expertise_areas": ["Python", "Engineering"]},
    )
    admin_token = _create_admin_token(client, db_session)
    mentor_id = client.get("/api/admin/mentors?status=pending", headers=_auth(admin_token)).json()[0]["id"]
    client.patch(f"/api/admin/mentors/{mentor_id}/verify", headers=_auth(admin_token), json={"status": "verified"})

    # Connect mentee to mentor
    req = client.post(f"/api/mentors/{mentor_id}/connect", headers=_auth(mentee_token), json={"message": "Hi!"})
    client.patch(f"/api/mentors/connections/{req.json()['id']}", headers=_auth(mentor_token), json={"status": "accepted"})

    # Mentor publishes 2 resources
    client.post(
        "/api/resources",
        headers=_auth(mentor_token),
        json={
            "title": "Figma Grid System Guide",
            "description": "Layout principles for UI designers",
            "file_type": "pdf",
            "category": "Design",
            "file_url": "https://cdn.example.com/figma.pdf",
        },
    )
    client.post(
        "/api/resources",
        headers=_auth(mentor_token),
        json={
            "title": "FastAPI & PostgreSQL Playbook",
            "description": "Step-by-step Python backend architecture for Nigerian fintech apps",
            "file_type": "pdf",
            "category": "Engineering",
            "file_url": "https://cdn.example.com/fastapi-playbook.pdf",
        },
    )

    mentee_user = db_session.query(User).filter(User.email == "res_mentee@mentminds.com").first()
    stranger_user = db_session.query(User).filter(User.email == "res_stranger@mentminds.com").first()

    # Connected mentee prompt includes mentor's resources & ranks the Python playbook above Figma
    prompt = ai_mentor.build_system_prompt(
        mentee_user, db_session, query="Teach me FastAPI backend architecture using my mentor's resources"
    )
    assert "Ngozi Eze" in prompt
    assert "FastAPI & PostgreSQL Playbook" in prompt
    assert "https://cdn.example.com/fastapi-playbook.pdf" in prompt
    assert prompt.index("FastAPI & PostgreSQL Playbook") < prompt.index("Figma Grid System Guide")

    # Unconnected mentee does NOT get Ngozi's mentor-only context
    stranger_prompt = ai_mentor.build_system_prompt(stranger_user, db_session, query="Show mentor resources")
    assert "FastAPI & PostgreSQL Playbook" not in stranger_prompt

    # Context summary endpoint reflects mentor resources for connected mentee
    ctx_resp = client.get("/api/ai-mentor/context-summary", headers=_auth(mentee_token))
    assert ctx_resp.status_code == 200
    assert ctx_resp.json()["connected_mentors"] == 1
    assert ctx_resp.json()["mentor_resources"] == 2
