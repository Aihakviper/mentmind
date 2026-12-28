"""
Phase 1 Pre-Beta Smoke & Regression Tests for MentMinds Backend.
Covers auth, admin verification, ML matching + IDOR guards, seed guards,
mentorship connections, classrooms (mentor & mentee), real dashboard stats,
and AI mentor fallback.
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
        email="admin@mentminds.com",
        full_name="Platform Admin",
        hashed_password=hash_password("AdminPass123"),
        role="admin",
        is_verified=True,
        is_active=True,
    )
    db_session.add(admin)
    db_session.commit()

    login = client.post(
        "/api/auth/login",
        json={"email": "admin@mentminds.com", "password": "AdminPass123"},
    )
    assert login.status_code == 200, login.text
    return login.json()["tokens"]["access_token"]


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def test_health_and_root(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"

    root = client.get("/")
    assert root.status_code == 200
    assert "/api/admin" in root.json()["endpoints"].values()


def test_auth_logout_and_no_token_leak_in_logs(client, capsys):
    user, token = _register_and_login(
        client, "amina@mentminds.com", "Amina Yusuf", "mentee",
        {"areas_of_interest": ["Design", "Product"]},
    )
    assert user["email"] == "amina@mentminds.com"

    # Forgot password should not print raw token to stdout when DEBUG=false
    reset_resp = client.post("/api/auth/forgot-password", json={"email": "amina@mentminds.com"})
    assert reset_resp.status_code == 200
    captured = capsys.readouterr()
    assert "RESET TOKEN" not in captured.out
    assert "VERIFICATION TOKEN" not in captured.out

    # Correct logout endpoint works
    logout_resp = client.post("/api/auth/logout", headers=_auth(token))
    assert logout_resp.status_code == 200


def test_seed_guards_stay_empty_when_disabled(client):
    _, token = _register_and_login(client, "seedcheck@mentminds.com", "Seed Check", "mentee")
    headers = _auth(token)

    assert client.get("/api/classrooms", headers=headers).json() == []
    assert client.get("/api/forum/topics", headers=headers).json() == []
    assert client.get("/api/opportunities", headers=headers).json() == []
    assert client.get("/api/resources", headers=headers).json() == []


def test_admin_verification_unlocks_mentor_discovery_and_partner(client, db_session):
    _, mentee_token = _register_and_login(
        client, "mentee1@mentminds.com", "Mentee One", "mentee",
        {"areas_of_interest": ["Engineering", "Python"]},
    )
    _, mentor_token = _register_and_login(
        client, "mentor1@mentminds.com", "Mentor One", "mentor",
        {"expertise_areas": ["Engineering", "Python"], "bio": "Senior Python engineer"},
    )
    _, partner_token = _register_and_login(
        client, "partner1@mentminds.com", "Partner One", "partner",
        {"organization_name": "Lagos Tech Hub"},
    )
    admin_token = _create_admin_token(client, db_session)

    # Non-admin rejected
    assert client.get("/api/admin/overview", headers=_auth(mentee_token)).status_code == 403
    assert client.get("/api/admin/mentors", headers=_auth(mentor_token)).status_code == 403
    assert client.get("/api/admin/partners", headers=_auth(partner_token)).status_code == 403

    # Pending mentor not yet visible in discovery
    assert client.get("/api/mentors", headers=_auth(mentee_token)).json()["total"] == 0

    # Admin inspects queue and approves mentor + partner
    overview = client.get("/api/admin/overview", headers=_auth(admin_token)).json()
    assert overview["pending_mentors"] == 1
    assert overview["pending_partners"] == 1

    pending_mentors = client.get("/api/admin/mentors?status=pending", headers=_auth(admin_token)).json()
    assert len(pending_mentors) == 1
    mentor_id = pending_mentors[0]["id"]

    approve_m = client.patch(
        f"/api/admin/mentors/{mentor_id}/verify",
        headers=_auth(admin_token),
        json={"status": "verified"},
    )
    assert approve_m.status_code == 200
    assert approve_m.json()["verification_status"] == "verified"

    pending_partners = client.get("/api/admin/partners?status=pending", headers=_auth(admin_token)).json()
    partner_id = pending_partners[0]["id"]
    approve_p = client.patch(
        f"/api/admin/partners/{partner_id}/verify",
        headers=_auth(admin_token),
        json={"status": "verified"},
    )
    assert approve_p.status_code == 200
    assert approve_p.json()["verification_status"] == "verified"

    # Now mentor appears in discovery (for both mentee and admin)
    mentors_resp = client.get("/api/mentors", headers=_auth(mentee_token)).json()
    assert mentors_resp["total"] == 1
    assert mentors_resp["mentors"][0]["name"] == "Mentor One"
    admin_mentors_resp = client.get("/api/mentors", headers=_auth(admin_token)).json()
    assert admin_mentors_resp["total"] == 1

    # Admin can list users and block/unblock mentors and mentees
    all_users = client.get("/api/admin/users?role=all&status=all", headers=_auth(admin_token)).json()
    mentor_uid = pending_mentors[0]["user_id"]
    mentee_row = next(u for u in all_users if u["role"] == "mentee")
    admin_row = next(u for u in all_users if u["role"] == "admin")

    # Admin cannot block self
    assert client.patch(
        f"/api/admin/users/{admin_row['id']}/status",
        headers=_auth(admin_token),
        json={"is_active": False},
    ).status_code == 400

    # Block mentor -> disappears immediately from discovery
    blk_m = client.patch(
        f"/api/admin/users/{mentor_uid}/status",
        headers=_auth(admin_token),
        json={"is_active": False},
    )
    assert blk_m.status_code == 200
    assert blk_m.json()["is_active"] is False
    assert client.get("/api/mentors", headers=_auth(mentee_token)).json()["total"] == 0

    # Block mentee -> active token immediately rejected (401) and login rejected (403)
    blk_s = client.patch(
        f"/api/admin/users/{mentee_row['id']}/status",
        headers=_auth(admin_token),
        json={"is_active": False},
    )
    assert blk_s.status_code == 200
    assert client.get("/api/auth/me", headers=_auth(mentee_token)).status_code == 401
    assert client.post(
        "/api/auth/login",
        json={"email": mentee_row["email"], "password": "Password123"},
    ).status_code == 403

    # Unblock both -> access & discovery restored
    assert client.patch(
        f"/api/admin/users/{mentor_uid}/status",
        headers=_auth(admin_token),
        json={"is_active": True},
    ).status_code == 200
    assert client.patch(
        f"/api/admin/users/{mentee_row['id']}/status",
        headers=_auth(admin_token),
        json={"is_active": True},
    ).status_code == 200
    assert client.get("/api/mentors", headers=_auth(mentee_token)).json()["total"] == 1


def test_ml_status_and_idor_guards(client, db_session):
    mentee1, token1 = _register_and_login(
        client, "m1@mentminds.com", "Mentee Alpha", "mentee",
        {"areas_of_interest": ["Data", "Python"]},
    )
    mentee2, token2 = _register_and_login(
        client, "m2@mentminds.com", "Mentee Beta", "mentee",
        {"areas_of_interest": ["Design"]},
    )
    _, _ = _register_and_login(
        client, "mentor_ml@mentminds.com", "Dr Ada", "mentor",
        {"expertise_areas": ["Data", "Python"], "bio": "Machine learning and Python specialist"},
    )
    admin_token = _create_admin_token(client, db_session)

    # Approve mentor
    m_id = client.get("/api/admin/mentors?status=pending", headers=_auth(admin_token)).json()[0]["id"]
    client.patch(f"/api/admin/mentors/{m_id}/verify", headers=_auth(admin_token), json={"status": "verified"})

    # Check ML model status
    status_data = client.get("/api/ml/status").json()
    assert status_data["ml_model_loaded"] is True
    assert status_data["model_version"] == "v2"
    assert status_data["uses_scaler"] is False
    assert "C:\\" not in status_data["models_directory"]

    # IDOR check: mentee2 cannot read mentee1's recommendations or pair match
    assert client.get(f"/api/ml/recommend/{mentee1['id']}", headers=_auth(token2)).status_code == 403
    assert client.post(
        "/api/ml/match",
        headers=_auth(token2),
        json={"mentor_id": m_id, "mentee_user_id": mentee1["id"]},
    ).status_code == 403

    # Self & admin succeed
    rec = client.get(f"/api/ml/recommend/{mentee1['id']}", headers=_auth(token1))
    assert rec.status_code == 200
    assert len(rec.json()) == 1
    assert 0.0 <= rec.json()[0]["match_score"] <= 100.0

    rec_admin = client.get(f"/api/ml/recommend/{mentee1['id']}", headers=_auth(admin_token))
    assert rec_admin.status_code == 200


def test_classrooms_mentor_preview_and_real_dashboard_data(client, db_session):
    _, mentee_token = _register_and_login(
        client, "learner@mentminds.com", "Tunde Balogun", "mentee",
        {"areas_of_interest": ["Design"]},
    )
    _, mentor_token = _register_and_login(
        client, "coach@mentminds.com", "Ngozi Eze", "mentor",
        {"expertise_areas": ["Design"]},
    )

    # Mentor creates course with 1 module
    create_resp = client.post(
        "/api/classrooms",
        headers=_auth(mentor_token),
        json={
            "title": "Figma Foundations",
            "description": "Hands-on UI design.",
            "category": "Design",
            "level": "beginner",
            "modules": [{"title": "Frames & Auto Layout", "duration_minutes": 30}],
        },
    )
    assert create_resp.status_code == 201, create_resp.text
    course = create_resp.json()
    course_id = course["id"]
    module_id = course["modules"][0]["id"]

    # Mentor can preview their own course detail (no longer blocked by require_mentee)
    preview = client.get(f"/api/classrooms/{course_id}", headers=_auth(mentor_token))
    assert preview.status_code == 200
    assert preview.json()["title"] == "Figma Foundations"

    # Mentee dashboard before enrollment has empty real learning_progress & badges
    dash_before = client.get("/api/dashboard/mentee", headers=_auth(mentee_token)).json()
    assert dash_before["learning_progress"] == []
    assert dash_before["badges"] == []
    assert "👋" not in dash_before["welcome_message"]

    # Mentee enrolls and completes module
    assert client.post(f"/api/classrooms/{course_id}/enroll", headers=_auth(mentee_token)).status_code == 200
    prog = client.post(
        f"/api/classrooms/{course_id}/progress",
        headers=_auth(mentee_token),
        json={"module_id": module_id, "completed": True, "watch_time": 1800},
    )
    assert prog.status_code == 200
    assert prog.json()["course_progress"] == 100

    # Mentee dashboard now reflects real enrollment & dynamically earned badges
    dash_after = client.get("/api/dashboard/mentee", headers=_auth(mentee_token)).json()
    assert len(dash_after["learning_progress"]) == 1
    assert dash_after["learning_progress"][0]["name"] == "Figma Foundations"
    assert dash_after["learning_progress"][0]["progress"] == 100
    badge_names = {b["name"] for b in dash_after["badges"]}
    assert {"First Step", "Course Finisher"}.issubset(badge_names)

    # Mentor dashboard reflects real courses_created & weekly engagement
    mentor_dash = client.get("/api/dashboard/mentor", headers=_auth(mentor_token)).json()
    assert mentor_dash["stats"]["courses_created"] == 1
    assert sum(mentor_dash["weekly_engagement"]["data"]) >= 1
    assert "👋" not in mentor_dash["welcome_message"]


def test_ai_mentor_fallback_clean(client):
    _, token = _register_and_login(client, "chat@mentminds.com", "Chidi Okafor", "mentee")
    resp = client.post("/api/ai-mentor/chat", headers=_auth(token), json={"message": "hello there"})
    assert resp.status_code == 201
    reply_text = resp.json()["reply"]["content"]
    assert "MentMinds" in reply_text
    assert "📈" not in reply_text


def test_brevo_https_email_dispatch(monkeypatch):
    import json
    import email_utils

    captured = {}

    class _DummyResp:
        status = 201
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def _fake_urlopen(req, timeout=15):
        captured["url"] = req.full_url
        captured["api_key"] = req.headers.get("Api-key")
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _DummyResp()

    monkeypatch.setenv("BREVO_API_KEY", "xkeysib-test-only")
    monkeypatch.setenv("DEFAULT_FROM_EMAIL", "sender@mentminds.com")
    monkeypatch.setattr(email_utils.urllib.request, "urlopen", _fake_urlopen)

    ok = email_utils.send_verification_email("user@mentminds.com", "Abubakar", "tok123")
    assert ok is True
    assert captured["url"] == "https://api.brevo.com/v3/smtp/email"
    assert captured["api_key"] == "xkeysib-test-only"
    assert captured["body"]["to"] == [{"email": "user@mentminds.com"}]
    assert "tok123" in captured["body"]["htmlContent"]

