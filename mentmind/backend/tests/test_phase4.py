"""
Phase 4 Tests:
- Paystack NGN checkout initialize, server-side verify, 402 enrollment gate,
  HMAC-SHA512 webhook fulfillment, and 90%/10% mentor earnings split
- Private mentor resources with Supabase Storage signed access URLs
- AI Mentor rolling 24h per-user rate limiting (HTTP 429) & quota reporting
"""
import hashlib
import hmac
import json

import payments
import storage


def _register_and_login(client, email: str, full_name: str, role: str) -> tuple[dict, str]:
    reg = client.post(
        "/api/auth/register",
        json={
            "email": email,
            "full_name": full_name,
            "password": "Password123",
            "confirm_password": "Password123",
            "role": role,
        },
    )
    assert reg.status_code == 201, reg.text
    login = client.post("/api/auth/login", json={"email": email, "password": "Password123"})
    assert login.status_code == 200, login.text
    data = login.json()
    return data["user"], data["tokens"]["access_token"]


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_paystack_checkout_webhook_and_mentor_earnings(client, monkeypatch):
    secret = "sk_test_mentminds_phase4_secret"
    monkeypatch.setenv("PAYSTACK_SECRET_KEY", secret)
    monkeypatch.setenv("FRONTEND_URL", "https://mentminds.vercel.app")

    _, mentor_token = _register_and_login(client, "p4_mentor@mentminds.com", "Tunde Balogun", "mentor")
    _, m1_token = _register_and_login(client, "p4_m1@mentminds.com", "Amina Yusuf", "mentee")
    _, m2_token = _register_and_login(client, "p4_m2@mentminds.com", "Kola Ade", "mentee")

    cfg = client.get("/api/payments/config").json()
    assert cfg["provider_ready"] is True
    assert cfg["currency"] == "NGN"
    assert cfg["platform_fee_pct"] == 10

    # Mentor publishes a paid NGN live class
    from datetime import datetime, timedelta, timezone

    course_res = client.post(
        "/api/classrooms",
        headers=_auth(mentor_token),
        json={
            "title": "Applied Machine Learning Cohort",
            "category": "Engineering",
            "level": "intermediate",
            "class_format": "live",
            "scheduled_at": (datetime.now(timezone.utc) + timedelta(days=5)).isoformat(),
            "is_paid": True,
            "price_ngn": 10000,
            "meeting_link": "https://meet.google.com/ml-cohort-live",
        },
    )
    assert course_res.status_code == 201, course_res.text
    course = course_res.json()

    # Unpaid direct enroll blocked with HTTP 402 Payment Required
    blocked = client.post(f"/api/classrooms/{course['id']}/enroll", headers=_auth(m1_token))
    assert blocked.status_code == 402

    # Mock Paystack HTTP initialize & verify
    captured_init = {}

    class _FakeResp:
        def __init__(self, payload: dict):
            self._payload = payload
            self.status = 200

        def read(self):
            return json.dumps(self._payload).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=30):
        if req.full_url.endswith("/transaction/initialize"):
            body = json.loads(req.data.decode("utf-8"))
            captured_init.update(body)
            return _FakeResp({
                "status": True,
                "message": "Authorization URL created",
                "data": {
                    "authorization_url": f"https://checkout.paystack.com/{body['reference']}",
                    "reference": body["reference"],
                },
            })
        if "/transaction/verify/" in req.full_url:
            return _FakeResp({
                "status": True,
                "message": "Verification successful",
                "data": {
                    "status": "success",
                    "amount": 10000 * 100,
                    "currency": "NGN",
                },
            })
        raise AssertionError(f"Unexpected Paystack URL: {req.full_url}")

    monkeypatch.setattr(payments.urllib.request, "urlopen", _fake_urlopen)

    # Mentee 1 initializes Paystack checkout (amount sent in kobo)
    init1 = client.post(
        "/api/payments/initialize",
        headers=_auth(m1_token),
        json={"item_type": "course", "item_id": course["id"]},
    )
    assert init1.status_code == 201, init1.text
    ref1 = init1.json()["reference"]
    assert captured_init["amount"] == 1000000
    assert captured_init["currency"] == "NGN"
    assert init1.json()["authorization_url"].startswith("https://checkout.paystack.com/")

    # Server-side verify marks paid & auto-enrolls Mentee 1
    ver1 = client.post(f"/api/payments/verify/{ref1}", headers=_auth(m1_token))
    assert ver1.status_code == 200, ver1.text
    assert ver1.json()["status"] == "paid"
    assert ver1.json()["enrolled"] is True

    detail1 = client.get(f"/api/classrooms/{course['id']}", headers=_auth(m1_token)).json()
    assert detail1["is_enrolled"] is True
    assert detail1["meeting_link"] == "https://meet.google.com/ml-cohort-live"

    # Mentee 2 initializes checkout and pays via Paystack webhook (HMAC-SHA512)
    init2 = client.post(
        "/api/payments/initialize",
        headers=_auth(m2_token),
        json={"item_type": "course", "item_id": course["id"]},
    )
    assert init2.status_code == 201
    ref2 = init2.json()["reference"]

    webhook_payload = json.dumps({
        "event": "charge.success",
        "data": {"reference": ref2, "amount": 10000 * 100, "currency": "NGN"},
    }).encode("utf-8")

    # Tampered signature rejected
    bad_wh = client.post(
        "/api/payments/webhook",
        content=webhook_payload,
        headers={"x-paystack-signature": "invalid-sig", "Content-Type": "application/json"},
    )
    assert bad_wh.status_code == 401

    # Valid HMAC-SHA512 signature fulfills payment & enrolls Mentee 2
    valid_sig = hmac.new(secret.encode("utf-8"), webhook_payload, hashlib.sha512).hexdigest()
    ok_wh = client.post(
        "/api/payments/webhook",
        content=webhook_payload,
        headers={"x-paystack-signature": valid_sig, "Content-Type": "application/json"},
    )
    assert ok_wh.status_code == 200
    assert client.get(f"/api/classrooms/{course['id']}", headers=_auth(m2_token)).json()["is_enrolled"] is True

    # Mentor earnings summary reflects both NGN transactions with 10% platform fee / 90% payout
    earnings = client.get("/api/payments/me", headers=_auth(mentor_token)).json()
    assert earnings["gross_ngn"] == 20000
    assert earnings["platform_fee_ngn"] == 2000
    assert earnings["net_earnings_ngn"] == 18000
    assert earnings["paid_transactions"] == 2

    receipts = client.get("/api/payments/me", headers=_auth(m1_token)).json()
    assert receipts["total_spent_ngn"] == 10000


def test_private_resource_signed_url_access_control(client, monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://demo.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "sb-service-key-test")
    monkeypatch.setenv("SUPABASE_STORAGE_BUCKET", "mentminds-media")

    _, mentor_token = _register_and_login(client, "p4_res_m@mentminds.com", "Resource Mentor", "mentor")
    _, enrolled_token = _register_and_login(client, "p4_res_s1@mentminds.com", "Enrolled Student", "mentee")
    _, outsider_token = _register_and_login(client, "p4_res_s2@mentminds.com", "Outsider Student", "mentee")

    course = client.post(
        "/api/classrooms",
        headers=_auth(mentor_token),
        json={"title": "Private Study Track", "category": "Engineering", "level": "beginner"},
    ).json()

    # Enroll Student 1 only
    assert client.post(f"/api/classrooms/{course['id']}/enroll", headers=_auth(enrolled_token)).status_code == 200

    # Mentor creates a private resource tied to that course
    res_item = client.post(
        "/api/resources",
        headers=_auth(mentor_token),
        json={
            "title": "Exclusive Lecture Slides",
            "file_type": "pdf",
            "category": "Engineering",
            "course_id": course["id"],
            "is_public": False,
            "file_url": "https://demo.supabase.co/storage/v1/object/public/mentminds-media/resources/slides.pdf",
        },
    )
    assert res_item.status_code == 201, res_item.text
    rid = res_item.json()["id"]

    # Outsider mentee blocked with 403
    assert client.get(f"/api/resources/{rid}/access", headers=_auth(outsider_token)).status_code == 403

    # Mock Supabase sign endpoint
    class _FakeSignResp:
        def read(self):
            return json.dumps({
                "signedURL": "/object/sign/mentminds-media/resources/slides.pdf?token=signed-abc123"
            }).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(storage.urllib.request, "urlopen", lambda req, timeout=20: _FakeSignResp())

    # Enrolled mentee receives a short-lived signed URL
    access_res = client.get(f"/api/resources/{rid}/access", headers=_auth(enrolled_token))
    assert access_res.status_code == 200, access_res.text
    body = access_res.json()
    assert body["is_signed"] is True
    assert "token=signed-abc123" in body["access_url"]
    assert body["expires_in_seconds"] == 300


def test_ai_mentor_daily_rate_limit(client, monkeypatch):
    monkeypatch.setenv("AI_DAILY_LIMIT_MENTEE", "2")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("AI_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    _, mentee_token = _register_and_login(client, "p4_rl@mentminds.com", "Rate Limit Tester", "mentee")

    q0 = client.get("/api/ai-mentor/context-summary", headers=_auth(mentee_token)).json()["quota"]
    assert q0["daily_limit"] == 2
    assert q0["used_today"] == 0
    assert q0["remaining_today"] == 2

    # First two messages succeed
    assert client.post("/api/ai-mentor/chat", headers=_auth(mentee_token), json={"message": "Tip 1"}).status_code == 201
    assert client.post("/api/ai-mentor/chat", headers=_auth(mentee_token), json={"message": "Tip 2"}).status_code == 201

    q2 = client.get("/api/ai-mentor/context-summary", headers=_auth(mentee_token)).json()["quota"]
    assert q2["used_today"] == 2
    assert q2["remaining_today"] == 0

    # Third message within 24h rejected with HTTP 429
    r3 = client.post("/api/ai-mentor/chat", headers=_auth(mentee_token), json={"message": "Tip 3"})
    assert r3.status_code == 429
    assert "Daily AI Mentor limit reached" in r3.json()["detail"]


def test_classroom_modules_course_resources_and_discussions(client):
    _, mentor_token = _register_and_login(client, "ci_mentor@mentminds.com", "Dr Musa", "mentor")
    _, other_mentor_token = _register_and_login(client, "ci_other_m@mentminds.com", "Other Teacher", "mentor")
    _, enrolled_token = _register_and_login(client, "ci_s1@mentminds.com", "Zainab Ali", "mentee")
    _, outsider_token = _register_and_login(client, "ci_s2@mentminds.com", "Guest Mentee", "mentee")

    # Create self-paced course with optional Q&A schedule + meeting link
    course = client.post(
        "/api/classrooms",
        headers=_auth(mentor_token),
        json={
            "title": "Self-Paced Product Analytics",
            "category": "Engineering",
            "level": "beginner",
            "class_format": "self_paced",
            "meeting_link": "https://meet.google.com/weekly-qa-room",
            "modules": [{"title": "Intro Video", "duration_minutes": 30, "video_url": "https://youtu.be/dQw4w9WgXcQ"}],
        },
    ).json()

    # Add second module post-creation; non-owner blocked
    assert client.post(
        f"/api/classrooms/{course['id']}/modules",
        headers=_auth(other_mentor_token),
        json={"title": "Unauthorized", "duration_minutes": 10},
    ).status_code == 404

    m2 = client.post(
        f"/api/classrooms/{course['id']}/modules",
        headers=_auth(mentor_token),
        json={"title": "SQL Funnels", "duration_minutes": 30, "video_url": "https://youtu.be/abc12345"},
    )
    assert m2.status_code == 201, m2.text
    detail = client.get(f"/api/classrooms/{course['id']}", headers=_auth(mentor_token)).json()
    assert detail["total_modules"] == 2
    assert detail["duration_hours"] == 1.0

    # Attach private course PDF -> visible to enrolled mentee & mentor, hidden from outsider
    pdf = client.post(
        "/api/resources",
        headers=_auth(mentor_token),
        json={
            "title": "Analytics Cheatsheet PDF",
            "file_type": "pdf",
            "file_url": "https://example.com/cheatsheet.pdf",
            "course_id": course["id"],
            "is_public": False,
        },
    )
    assert pdf.status_code == 201
    assert client.post(f"/api/classrooms/{course['id']}/enroll", headers=_auth(enrolled_token)).status_code == 200

    assert len(client.get(f"/api/resources/course/{course['id']}", headers=_auth(enrolled_token)).json()) == 1
    assert len(client.get(f"/api/resources/course/{course['id']}", headers=_auth(outsider_token)).json()) == 0

    # Classroom Q&A & Mentor Announcements
    assert client.post(
        f"/api/classrooms/{course['id']}/discussions",
        headers=_auth(outsider_token),
        json={"content": "Can I post without enrolling?"},
    ).status_code == 403

    ann = client.post(
        f"/api/classrooms/{course['id']}/discussions",
        headers=_auth(mentor_token),
        json={"content": "Welcome! Weekly live Q&A is every Friday at 5pm WAT.", "is_announcement": True},
    )
    assert ann.status_code == 201
    assert ann.json()["is_announcement"] is True

    q_post = client.post(
        f"/api/classrooms/{course['id']}/discussions",
        headers=_auth(enrolled_token),
        json={"content": "Should we install PostgreSQL before Module 2?", "is_announcement": True},
    )
    assert q_post.status_code == 201
    assert q_post.json()["is_announcement"] is False  # mentees cannot pin announcements

    posts = client.get(f"/api/classrooms/{course['id']}/discussions", headers=_auth(enrolled_token)).json()
    assert len(posts) == 2
    assert posts[0]["is_announcement"] is True

    # Delete second module recalculates total_modules back to 1
    assert client.delete(f"/api/classrooms/{course['id']}/modules/{m2.json()['id']}", headers=_auth(mentor_token)).status_code == 200
    assert client.get(f"/api/classrooms/{course['id']}", headers=_auth(mentor_token)).json()["total_modules"] == 1


def test_direct_mentor_mentee_and_course_ratings(client, db_session):
    from models import MentorProfile

    mentor_user, mentor_token = _register_and_login(client, "rt_mentor@mentminds.com", "Dr Halima", "mentor")
    _, other_mentor_token = _register_and_login(client, "rt_other_m@mentminds.com", "Other Coach", "mentor")
    s1_user, s1_token = _register_and_login(client, "rt_s1@mentminds.com", "Ibrahim Musa", "mentee")
    _, s2_token = _register_and_login(client, "rt_s2@mentminds.com", "Outsider Mentee", "mentee")

    # Verify mentor so they appear in discovery
    m_prof = db_session.query(MentorProfile).filter(MentorProfile.user_id == mentor_user["id"]).first()
    m_prof.verification_status = "verified"
    db_session.commit()
    mentor_id = m_prof.id

    # Create course & enroll Student 1
    course = client.post(
        "/api/classrooms",
        headers=_auth(mentor_token),
        json={"title": "Systems Design Clinic", "category": "Engineering", "level": "intermediate"},
    ).json()

    # Outsider cannot rate mentor or course before connecting/enrolling
    assert client.post(
        f"/api/mentors/{mentor_id}/rate",
        headers=_auth(s2_token),
        json={"rating": 5, "feedback": "Unconnected"},
    ).status_code == 403
    assert client.post(
        f"/api/classrooms/{course['id']}/reviews",
        headers=_auth(s2_token),
        json={"rating": 5, "review_text": "Not enrolled"},
    ).status_code == 403

    # Enroll Student 1 -> unlocks BOTH course rating and direct mentor rating
    assert client.post(f"/api/classrooms/{course['id']}/enroll", headers=_auth(s1_token)).status_code == 200

    # 1. Mentee rates mentor directly & updates rating
    r_m1 = client.post(
        f"/api/mentors/{mentor_id}/rate",
        headers=_auth(s1_token),
        json={"rating": 5, "feedback": "Super clear explanations!"},
    )
    assert r_m1.status_code == 201, r_m1.text
    assert r_m1.json()["average_rating"] == 5.0

    r_m2 = client.post(
        f"/api/mentors/{mentor_id}/rate",
        headers=_auth(s1_token),
        json={"rating": 4, "feedback": "Great mentor and helpful feedback."},
    )
    assert r_m2.status_code == 201
    assert r_m2.json()["average_rating"] == 4.0

    reviews_resp = client.get(f"/api/mentors/{mentor_id}/reviews", headers=_auth(s1_token)).json()
    assert reviews_resp["total_reviews"] == 1
    assert reviews_resp["can_rate"] is True
    assert reviews_resp["my_rating"]["rating"] == 4

    # 2. Mentor rates mentee (unrelated mentor blocked; course mentor succeeds)
    assert client.post(
        f"/api/mentors/mentees/{s1_user['id']}/rate",
        headers=_auth(other_mentor_token),
        json={"rating": 5, "feedback": "Not my student"},
    ).status_code == 403

    r_s = client.post(
        f"/api/mentors/mentees/{s1_user['id']}/rate",
        headers=_auth(mentor_token),
        json={"rating": 5, "feedback": "Consistent and proactive learner."},
    )
    assert r_s.status_code == 201, r_s.text
    assert r_s.json()["average_rating"] == 5.0

    s_ratings = client.get(f"/api/mentors/mentees/{s1_user['id']}/ratings", headers=_auth(s1_token)).json()
    assert s_ratings["total_ratings"] == 1
    assert s_ratings["ratings"][0]["rating"] == 5

    # 3. Mentee rates course & updates rating -> reflected on course card & reviews endpoint
    c_r1 = client.post(
        f"/api/classrooms/{course['id']}/reviews",
        headers=_auth(s1_token),
        json={"rating": 5, "review_text": "Loved the practical architecture walkthroughs."},
    )
    assert c_r1.status_code == 201, c_r1.text
    assert c_r1.json()["average_rating"] == 5.0

    c_r2 = client.post(
        f"/api/classrooms/{course['id']}/reviews",
        headers=_auth(s1_token),
        json={"rating": 4, "review_text": "Very practical; would love one more quiz."},
    )
    assert c_r2.status_code == 201
    assert c_r2.json()["average_rating"] == 4.0

    catalog = client.get("/api/classrooms", headers=_auth(s1_token)).json()
    assert catalog[0]["avg_rating"] == 4.0
    assert catalog[0]["review_count"] == 1


