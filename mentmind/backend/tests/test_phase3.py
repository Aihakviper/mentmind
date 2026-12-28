"""
Phase 3 Integration Tests:
- Supabase Storage + local fallback media uploads (POST /api/resources/upload)
- Assignment submission, mentor grading, ownership checks & one-time XP award
- Interactive quiz auto-grading & one-time pass XP award
- Partner ATS-lite portal (post, view applicants, update status, close listing, ownership guard)
"""
import io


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


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def test_resource_upload_local_and_supabase(client, monkeypatch, tmp_path):
    import storage

    _, mentee_token = _register_and_login(client, "p3_mentee_u@mentminds.com", "Mentee U", "mentee")
    _, mentor_token = _register_and_login(client, "p3_mentor_u@mentminds.com", "Mentor U", "mentor")

    monkeypatch.setattr(storage, "UPLOAD_ROOT", tmp_path)
    monkeypatch.setenv("SUPABASE_URL", "")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "")

    # Mentee blocked from uploading resource files
    r_forbid = client.post(
        "/api/resources/upload",
        headers=_auth(mentee_token),
        files={"file": ("notes.pdf", io.BytesIO(b"%PDF-1.4 test"), "application/pdf")},
    )
    assert r_forbid.status_code == 403

    # Unsupported file type blocked
    r_bad = client.post(
        "/api/resources/upload",
        headers=_auth(mentor_token),
        files={"file": ("bad.exe", io.BytesIO(b"MZ"), "application/x-msdownload")},
    )
    assert r_bad.status_code == 400

    # Local fallback upload works
    r_local = client.post(
        "/api/resources/upload",
        headers=_auth(mentor_token),
        files={"file": ("guide.pdf", io.BytesIO(b"%PDF-1.4 hello world"), "application/pdf")},
    )
    assert r_local.status_code == 200, r_local.text
    body = r_local.json()
    assert body["storage"] == "local"
    assert body["file_type"] == "pdf"
    assert "/uploads/resources/" in body["file_url"]

    # Supabase Storage upload path (mocked HTTP)
    captured = {}

    class _DummyResp:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def _fake_urlopen(req, timeout=60):
        captured["url"] = req.full_url
        captured["auth"] = req.headers.get("Authorization")
        return _DummyResp()

    monkeypatch.setenv("SUPABASE_URL", "https://demo.supabase.co/rest/v1/")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "sb-service-test-key")
    monkeypatch.setenv("SUPABASE_STORAGE_BUCKET", "mentminds-media")
    monkeypatch.setattr(storage.urllib.request, "urlopen", _fake_urlopen)

    r_sb = client.post(
        "/api/resources/upload",
        headers=_auth(mentor_token),
        files={"file": ("deck.pdf", io.BytesIO(b"%PDF-1.4 cloud"), "application/pdf")},
    )
    assert r_sb.status_code == 200, r_sb.text
    sb_body = r_sb.json()
    assert sb_body["storage"] == "supabase"
    assert sb_body["file_url"].startswith("https://demo.supabase.co/storage/v1/object/public/mentminds-media/resources/")
    assert captured["url"].startswith("https://demo.supabase.co/storage/v1/object/mentminds-media/resources/")
    assert captured["auth"] == "Bearer sb-service-test-key"


def test_assignments_and_quizzes_end_to_end(client):
    mentee_user, mentee_token = _register_and_login(client, "p3_student@mentminds.com", "Chinedu Eze", "mentee")
    _, mentor_token = _register_and_login(client, "p3_teacher@mentminds.com", "Bola Adeyemi", "mentor")
    _, other_mentor_token = _register_and_login(client, "p3_other_m@mentminds.com", "Other Mentor", "mentor")

    # Mentor creates course, assignment, and quiz
    course = client.post(
        "/api/classrooms",
        headers=_auth(mentor_token),
        json={"title": "FastAPI Mastery", "category": "Engineering", "level": "beginner"},
    ).json()

    assign = client.post(
        "/api/classrooms/assignments",
        headers=_auth(mentor_token),
        json={
            "title": "Build Auth API",
            "instructions": "Submit your GitHub repo link",
            "course_id": course["id"],
            "points": 100,
        },
    ).json()

    quiz = client.post(
        "/api/classrooms/quizzes",
        headers=_auth(mentor_token),
        json={
            "title": "HTTP Basics Quiz",
            "course_id": course["id"],
            "time_limit_minutes": 10,
            "questions": [
                {"question": "Status code for Created?", "options": ["200", "201", "404"], "correct_index": 1},
                {"question": "HTTP method to create?", "answer": "POST"},
            ],
        },
    ).json()

    # Mentee submits assignment
    sub_res = client.post(
        f"/api/classrooms/assignments/{assign['id']}/submit",
        headers=_auth(mentee_token),
        json={"submission_url": "https://github.com/example/auth-api", "submission_text": "All endpoints tested."},
    )
    assert sub_res.status_code == 201, sub_res.text
    sub_id = sub_res.json()["id"]

    # Non-owner mentor cannot grade another mentor's assignment
    assert client.patch(
        f"/api/classrooms/assignments/submissions/{sub_id}/grade",
        headers=_auth(other_mentor_token),
        json={"score": 90, "feedback": "Nice"},
    ).status_code == 404

    # Score above maximum rejected
    assert client.patch(
        f"/api/classrooms/assignments/submissions/{sub_id}/grade",
        headers=_auth(mentor_token),
        json={"score": 150, "feedback": "Too high"},
    ).status_code == 400

    # Owner mentor grades submission -> awards XP once
    graded = client.patch(
        f"/api/classrooms/assignments/submissions/{sub_id}/grade",
        headers=_auth(mentor_token),
        json={"score": 85, "feedback": "Clean routers and validation.", "status": "graded"},
    )
    assert graded.status_code == 200
    assert graded.json()["score"] == 85

    me_after_assign = client.get("/api/auth/me", headers=_auth(mentee_token)).json()["mentee_profile"]
    assert me_after_assign["total_points"] == 85
    assert me_after_assign["completed_tasks"] == 1

    # Quiz attempt #1: fails (1/2 = 50%) -> no XP awarded; answers STAY HIDDEN by default
    att1 = client.post(
        f"/api/classrooms/quizzes/{quiz['id']}/attempt",
        headers=_auth(mentee_token),
        json={"answers": [0, "post"]},
    )
    assert att1.status_code == 201
    att1_data = att1.json()
    assert att1_data["score"] == 50
    assert att1_data["passed"] is False
    assert att1_data["answers_unlocked"] is False
    assert att1_data["breakdown"] == []
    assert att1_data["attempts_used"] == 1
    assert att1_data["effective_max_attempts"] == 1

    # Mentee cannot retake once default max_attempts=1 is exhausted
    blocked_retake = client.post(
        f"/api/classrooms/quizzes/{quiz['id']}/attempt",
        headers=_auth(mentee_token),
        json={"answers": [1, "POST"]},
    )
    assert blocked_retake.status_code == 400

    # Mentee listing strips answer keys & shows 0 attempts remaining; mentor sees correct_index
    mentee_quizzes = client.get(f"/api/classrooms/quizzes?course_id={course['id']}", headers=_auth(mentee_token)).json()
    assert "correct_index" not in mentee_quizzes[0]["questions"][0]
    assert "answer" not in mentee_quizzes[0]["questions"][1]
    assert mentee_quizzes[0]["attempts_used"] == 1
    assert mentee_quizzes[0]["attempts_remaining"] == 0
    assert mentee_quizzes[0]["answers_unlocked"] is False
    mentor_quizzes = client.get(f"/api/classrooms/quizzes?course_id={course['id']}", headers=_auth(mentor_token)).json()
    assert mentor_quizzes[0]["questions"][0]["correct_index"] == 1

    # Non-owner cannot reopen; owner mentor grants +1 attempt for this mentee
    assert client.post(
        f"/api/classrooms/quizzes/{quiz['id']}/reopen/{mentee_user['id']}",
        headers=_auth(other_mentor_token),
    ).status_code == 404
    reopen1 = client.post(
        f"/api/classrooms/quizzes/{quiz['id']}/reopen/{mentee_user['id']}",
        headers=_auth(mentor_token),
    )
    assert reopen1.status_code == 200
    assert reopen1.json()["effective_max_attempts"] == 2

    # Quiz attempt #2: now allowed, passes (2/2 = 100%) -> +30 pts, +1 task; answers still hidden until mentor releases
    att2 = client.post(
        f"/api/classrooms/quizzes/{quiz['id']}/attempt",
        headers=_auth(mentee_token),
        json={"answers": [1, "POST"]},
    )
    assert att2.status_code == 201
    assert att2.json()["score"] == 100
    assert att2.json()["passed"] is True
    assert att2.json()["answers_unlocked"] is False
    assert att2.json()["breakdown"] == []

    # Mentor releases answers -> mentee with exhausted attempts now sees full breakdown
    rel = client.patch(
        f"/api/classrooms/quizzes/{quiz['id']}",
        headers=_auth(mentor_token),
        json={"show_answers": True},
    )
    assert rel.status_code == 200
    mentee_atts = client.get(f"/api/classrooms/quizzes/{quiz['id']}/attempts", headers=_auth(mentee_token)).json()
    assert mentee_atts[0]["answers_unlocked"] is True
    assert len(mentee_atts[0]["breakdown"]) == 2
    assert mentee_atts[0]["breakdown"][0]["correct_text"] == "B. 201"

    # Mentor grants one more attempt -> answers lock again while attempt remains; passing again does NOT double-award XP
    assert client.post(
        f"/api/classrooms/quizzes/{quiz['id']}/reopen/{mentee_user['id']}",
        headers=_auth(mentor_token),
    ).status_code == 200
    mentee_atts_reopened = client.get(f"/api/classrooms/quizzes/{quiz['id']}/attempts", headers=_auth(mentee_token)).json()
    assert mentee_atts_reopened[0]["answers_unlocked"] is False
    assert mentee_atts_reopened[0]["breakdown"] == []

    att3 = client.post(
        f"/api/classrooms/quizzes/{quiz['id']}/attempt",
        headers=_auth(mentee_token),
        json={"answers": [1, "POST"]},
    )
    assert att3.status_code == 201
    assert att3.json()["answers_unlocked"] is True
    assert len(att3.json()["breakdown"]) == 2

    me_after_quiz = client.get("/api/auth/me", headers=_auth(mentee_token)).json()["mentee_profile"]
    assert me_after_quiz["total_points"] == 115  # 85 + 30
    assert me_after_quiz["completed_tasks"] == 2

    # Mentor can inspect all attempts
    all_attempts = client.get(f"/api/classrooms/quizzes/{quiz['id']}/attempts", headers=_auth(mentor_token))
    assert all_attempts.status_code == 200
    assert len(all_attempts.json()) == 3

    # Mentor gradebook & attendance endpoints (plus RBAC & ownership guards)
    assert client.get(f"/api/classrooms/{course['id']}/gradebook", headers=_auth(mentee_token)).status_code == 403
    assert client.get(f"/api/classrooms/{course['id']}/gradebook", headers=_auth(other_mentor_token)).status_code == 404

    gb_res = client.get(f"/api/classrooms/{course['id']}/gradebook", headers=_auth(mentor_token))
    assert gb_res.status_code == 200, gb_res.text
    gb = gb_res.json()
    assert gb["course_id"] == course["id"]
    assert len(gb["students"]) == 1
    assert gb["students"][0]["attendance_status"] == "Active"
    assert gb["students"][0]["avg_assignment_score"] == 85.0
    assert gb["students"][0]["avg_quiz_score"] == 100.0
    assert len(gb["assignments"]) == 1
    assert gb["assignments"][0]["graded_count"] == 1
    assert len(gb["quizzes"]) == 1
    assert gb["quizzes"][0]["unique_students"] == 1

    ov_res = client.get("/api/classrooms/mentor/overview", headers=_auth(mentor_token))
    assert ov_res.status_code == 200, ov_res.text
    ov = ov_res.json()
    assert ov["summary"]["total_assignments"] == 1
    assert ov["summary"]["total_quizzes"] == 1
    assert ov["summary"]["pending_grades"] == 0

    # Ownership-checked deletes for quiz & assignment
    assert client.delete(f"/api/classrooms/quizzes/{quiz['id']}", headers=_auth(other_mentor_token)).status_code == 404
    assert client.delete(f"/api/classrooms/assignments/{assign['id']}", headers=_auth(other_mentor_token)).status_code == 404
    assert client.delete(f"/api/classrooms/quizzes/{quiz['id']}", headers=_auth(mentor_token)).status_code == 200
    assert client.delete(f"/api/classrooms/assignments/{assign['id']}", headers=_auth(mentor_token)).status_code == 200


def test_partner_ats_workflow_and_ownership(client):
    _, mentee_token = _register_and_login(client, "p3_cand@mentminds.com", "Fatima Danjuma", "mentee")
    _, partner1_token = _register_and_login(
        client, "p3_p1@mentminds.com", "Paystack Recruiter", "partner",
        {"organization_name": "Paystack"},
    )
    _, partner2_token = _register_and_login(
        client, "p3_p2@mentminds.com", "Other Partner", "partner",
        {"organization_name": "OtherCo"},
    )

    # Partner 1 posts an opportunity
    opp = client.post(
        "/api/opportunities",
        headers=_auth(partner1_token),
        json={
            "title": "Graduate Frontend Engineer",
            "organization": "Paystack",
            "type": "Internship",
            "location": "Lagos, Nigeria",
            "description": "Work on merchant dashboards.",
        },
    )
    assert opp.status_code == 201, opp.text
    opp_id = opp.json()["id"]

    # Mentee applies
    apply_res = client.post(
        f"/api/opportunities/{opp_id}/apply",
        headers=_auth(mentee_token),
        json={"cover_note": "Built 3 React apps and eager to learn."},
    )
    assert apply_res.status_code == 201

    # Partner 2 cannot inspect Partner 1's applicants
    assert client.get(f"/api/opportunities/{opp_id}/applicants", headers=_auth(partner2_token)).status_code == 404

    # Partner 1 sees summary & applicants
    mine = client.get("/api/opportunities/partner/mine", headers=_auth(partner1_token)).json()
    assert len(mine) == 1
    assert mine[0]["applicant_count"] == 1
    assert mine[0]["pending_count"] == 1

    applicants = client.get(f"/api/opportunities/{opp_id}/applicants", headers=_auth(partner1_token)).json()
    assert len(applicants) == 1
    app_id = applicants[0]["id"]
    assert applicants[0]["applicant_name"] == "Fatima Danjuma"

    # Partner 2 cannot change Partner 1's applicant status
    assert client.patch(
        f"/api/opportunities/applications/{app_id}",
        headers=_auth(partner2_token),
        json={"status": "accepted"},
    ).status_code == 404

    # Partner 1 accepts applicant and closes listing
    upd = client.patch(
        f"/api/opportunities/applications/{app_id}",
        headers=_auth(partner1_token),
        json={"status": "accepted"},
    )
    assert upd.status_code == 200
    assert upd.json()["status"] == "accepted"

    closed = client.patch(
        f"/api/opportunities/{opp_id}",
        headers=_auth(partner1_token),
        json={"is_active": False},
    )
    assert closed.status_code == 200

    mine_after = client.get("/api/opportunities/partner/mine", headers=_auth(partner1_token)).json()
    assert mine_after[0]["accepted_count"] == 1
    assert mine_after[0]["pending_count"] == 0
    assert mine_after[0]["is_active"] is False


def test_live_paid_classes_seat_limits_and_mentor_opp_posting(client):
    from datetime import datetime, timedelta, timezone

    _, mentee1_token = _register_and_login(client, "lc_m1@mentminds.com", "Mentee One", "mentee")
    _, mentee2_token = _register_and_login(client, "lc_m2@mentminds.com", "Mentee Two", "mentee")
    _, mentor_token = _register_and_login(client, "lc_mentor@mentminds.com", "Coach Ada", "mentor")

    # Paid class without price > 0 rejected
    bad_paid = client.post(
        "/api/classrooms",
        headers=_auth(mentor_token),
        json={"title": "Bad Paid", "is_paid": True, "price_ngn": 0},
    )
    assert bad_paid.status_code == 400

    # Live class with price, schedule, meeting link, and 1-seat limit
    sched = (datetime.now(timezone.utc) + timedelta(days=3)).isoformat()
    created = client.post(
        "/api/classrooms",
        headers=_auth(mentor_token),
        json={
            "title": "Live Backend Bootcamp",
            "category": "Engineering",
            "level": "intermediate",
            "class_format": "live",
            "is_paid": True,
            "price_ngn": 15000,
            "scheduled_at": sched,
            "meeting_link": "https://meet.google.com/live-class-123",
            "max_seats": 1,
        },
    )
    assert created.status_code == 201, created.text
    cls = created.json()
    assert cls["is_paid"] is True
    assert cls["price_ngn"] == 15000
    assert cls["meeting_link"] == "https://meet.google.com/live-class-123"

    # Non-enrolled mentee does NOT see meeting link yet
    catalog = client.get("/api/classrooms", headers=_auth(mentee1_token)).json()
    assert len(catalog) == 1
    assert catalog[0]["meeting_link"] is None
    assert catalog[0]["price_ngn"] == 15000

    # Mentee 1 enrolls -> now sees meeting link; Mentee 2 blocked by max_seats=1
    assert client.post(f"/api/classrooms/{cls['id']}/enroll", headers=_auth(mentee1_token)).status_code == 200
    detail = client.get(f"/api/classrooms/{cls['id']}", headers=_auth(mentee1_token)).json()
    assert detail["meeting_link"] == "https://meet.google.com/live-class-123"
    assert detail["enrolled_count"] == 1

    full = client.post(f"/api/classrooms/{cls['id']}/enroll", headers=_auth(mentee2_token))
    assert full.status_code == 400

    # Mentor can also post an opportunity referral
    mentor_opp = client.post(
        "/api/opportunities",
        headers=_auth(mentor_token),
        json={"title": "Junior Python Role", "organization": "NairaSoft", "type": "Internship"},
    )
    assert mentor_opp.status_code == 201

