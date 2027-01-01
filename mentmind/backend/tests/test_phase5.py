"""
Phase 5 Tests:
- In-app notifications across mentorship requests, sessions, grading, quiz reopen, and read/read-all
- Paystack Dashboard v2 webhook secret (Paystack-Signature), paid 1-on-1 sessions,
  mentor bank account setup, payout request balance checks, and admin payout settlement/rejection
- Verifiable course completion certificates (module + quiz gate, auto-issuance, public verification)
"""
import hashlib
import hmac
import json
from datetime import datetime, timedelta, timezone

import payments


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


def test_notifications_and_paid_session_paystack_v2_payouts(client, db_session, monkeypatch):
    from models import MentorProfile, User
    from security import hash_password

    api_key = "rk_test_mentminds_v2_restricted"
    wh_secret = "whsec_test_mentminds_v2_webhook_secret"
    monkeypatch.setenv("PAYSTACK_SECRET_KEY", api_key)
    monkeypatch.setenv("PAYSTACK_WEBHOOK_SECRET", wh_secret)
    monkeypatch.setenv("FRONTEND_URL", "https://mentminds.vercel.app")

    # Seed admin user
    admin_user = User(
        email="p5_admin@mentminds.com",
        full_name="Platform Admin",
        hashed_password=hash_password("Password123"),
        role="admin",
        is_verified=True,
        is_active=True,
    )
    db_session.add(admin_user)
    db_session.commit()
    admin_token = client.post(
        "/api/auth/login", json={"email": "p5_admin@mentminds.com", "password": "Password123"}
    ).json()["tokens"]["access_token"]

    mentor_user, mentor_token = _register_and_login(client, "p5_mentor@mentminds.com", "Sadiq Bello", "mentor")
    mentee_user, mentee_token = _register_and_login(client, "p5_mentee@mentminds.com", "Chiamaka Obi", "mentee")

    # Verify mentor & set 1-on-1 session fee (₦5,000)
    m_prof = db_session.query(MentorProfile).filter(MentorProfile.user_id == mentor_user["id"]).first()
    m_prof.verification_status = "verified"
    db_session.commit()
    mentor_id = m_prof.id

    prof_upd = client.put(
        "/api/auth/me/profile",
        headers=_auth(mentor_token),
        json={"session_fee_ngn": 5000},
    )
    assert prof_upd.status_code == 200, prof_upd.text
    assert prof_upd.json()["mentor_profile"]["session_fee_ngn"] == 5000

    # Mentee sends connection request -> mentor receives notification
    conn_res = client.post(
        f"/api/mentors/{mentor_id}/connect",
        headers=_auth(mentee_token),
        json={"message": "Looking for backend mentorship"},
    )
    assert conn_res.status_code == 201
    req_id = conn_res.json()["id"]

    m_notifs = client.get("/api/notifications", headers=_auth(mentor_token)).json()
    assert m_notifs["unread_count"] >= 1
    assert any(n["type"] == "connection" for n in m_notifs["notifications"])

    # Mentor accepts -> mentee receives notification
    acc_res = client.patch(
        f"/api/mentors/connections/{req_id}",
        headers=_auth(mentor_token),
        json={"status": "accepted"},
    )
    assert acc_res.status_code == 200
    s_notifs = client.get("/api/notifications", headers=_auth(mentee_token)).json()
    assert any(n["type"] == "connection" and "accepted" in n["title"].lower() for n in s_notifs["notifications"])

    # Mark single notification read + read-all
    first_nid = s_notifs["notifications"][0]["id"]
    assert client.patch(f"/api/notifications/{first_nid}/read", headers=_auth(mentee_token)).json()["is_read"] is True
    assert client.post("/api/notifications/read-all", headers=_auth(mentee_token)).status_code == 200
    assert client.get("/api/notifications/unread-count", headers=_auth(mentee_token)).json()["unread_count"] == 0

    # Mentee books a paid 1-on-1 session (fee_ngn inherited from mentor profile)
    sess_res = client.post(
        "/api/sessions",
        headers=_auth(mentee_token),
        json={
            "mentor_id": mentor_id,
            "topic": "FastAPI System Design Review",
            "scheduled_at": (datetime.now(timezone.utc) + timedelta(days=2)).isoformat(),
            "duration_minutes": 45,
            "meeting_channel": "google_meet",
        },
    )
    assert sess_res.status_code == 201, sess_res.text
    sess = sess_res.json()
    assert sess["fee_ngn"] == 5000
    assert sess["payment_status"] == "pending"

    # Mock Paystack initialize for session checkout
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
        body = json.loads(req.data.decode("utf-8"))
        return _FakeResp({
            "status": True,
            "data": {
                "authorization_url": f"https://checkout.paystack.com/{body['reference']}",
                "reference": body["reference"],
            },
        })

    monkeypatch.setattr(payments.urllib.request, "urlopen", _fake_urlopen)

    init_res = client.post(
        "/api/payments/initialize",
        headers=_auth(mentee_token),
        json={"item_type": "session", "item_id": sess["id"]},
    )
    assert init_res.status_code == 201, init_res.text
    ref = init_res.json()["reference"]

    # Paystack v2 webhook signed with PAYSTACK_WEBHOOK_SECRET via Paystack-Signature header
    wh_body = json.dumps({
        "event": "charge.success",
        "data": {"reference": ref, "amount": 5000 * 100, "currency": "NGN"},
    }).encode("utf-8")
    v2_sig = hmac.new(wh_secret.encode("utf-8"), wh_body, hashlib.sha512).hexdigest()
    wh_res = client.post(
        "/api/payments/webhook",
        content=wh_body,
        headers={"Paystack-Signature": v2_sig, "Content-Type": "application/json"},
    )
    assert wh_res.status_code == 200

    # Session is now paid & mentor has ₦4,500 available (90% of ₦5,000)
    my_sessions = client.get("/api/sessions/me", headers=_auth(mentee_token)).json()
    assert my_sessions[0]["payment_status"] == "paid"

    earnings = client.get("/api/payments/me", headers=_auth(mentor_token)).json()
    assert earnings["net_earnings_ngn"] == 4500
    assert earnings["available_balance_ngn"] == 4500

    # Cannot request payout before adding bank details
    assert client.post(
        "/api/payments/payouts",
        headers=_auth(mentor_token),
        json={"amount_ngn": 2000},
    ).status_code == 400

    # Save Nigerian bank account
    acct_res = client.put(
        "/api/payments/payout-account",
        headers=_auth(mentor_token),
        json={
            "bank_name": "GTBank",
            "account_number": "0123456789",
            "account_name": "Sadiq Bello",
        },
    )
    assert acct_res.status_code == 200, acct_res.text

    # Over-withdrawal blocked
    assert client.post(
        "/api/payments/payouts",
        headers=_auth(mentor_token),
        json={"amount_ngn": 5000},
    ).status_code == 400

    # Request ₦3,000 payout -> available drops to ₦1,500
    p1 = client.post(
        "/api/payments/payouts",
        headers=_auth(mentor_token),
        json={"amount_ngn": 3000},
    )
    assert p1.status_code == 201, p1.text
    payout_id = p1.json()["id"]

    bal_after_req = client.get("/api/payments/payouts/me", headers=_auth(mentor_token)).json()
    assert bal_after_req["pending_payout_ngn"] == 3000
    assert bal_after_req["available_balance_ngn"] == 1500

    # Admin lists payouts and marks #1 paid
    admin_list = client.get("/api/payments/admin/payouts?status=pending", headers=_auth(admin_token)).json()
    assert len(admin_list) == 1
    assert admin_list[0]["id"] == payout_id

    settled = client.patch(
        f"/api/payments/admin/payouts/{payout_id}",
        headers=_auth(admin_token),
        json={"status": "paid", "reference": "NIP-2026-9988"},
    )
    assert settled.status_code == 200
    assert settled.json()["status"] == "paid"

    bal_after_paid = client.get("/api/payments/payouts/me", headers=_auth(mentor_token)).json()
    assert bal_after_paid["paid_out_ngn"] == 3000
    assert bal_after_paid["available_balance_ngn"] == 1500

    # Request remaining ₦1,500 and have admin reject -> balance restored to ₦1,500
    p2 = client.post(
        "/api/payments/payouts",
        headers=_auth(mentor_token),
        json={"amount_ngn": 1500},
    ).json()
    rej = client.patch(
        f"/api/payments/admin/payouts/{p2['id']}",
        headers=_auth(admin_token),
        json={"status": "rejected", "admin_note": "Verify account name"},
    )
    assert rej.status_code == 200
    bal_restored = client.get("/api/payments/payouts/me", headers=_auth(mentor_token)).json()
    assert bal_restored["available_balance_ngn"] == 1500


def test_verifiable_course_certificate_flow(client):
    _, mentor_token = _register_and_login(client, "p5_cert_m@mentminds.com", "Dr Adaora", "mentor")
    _, mentee_token = _register_and_login(client, "p5_cert_s@mentminds.com", "Yusuf Danjuma", "mentee")

    course = client.post(
        "/api/classrooms",
        headers=_auth(mentor_token),
        json={
            "title": "Cloud Engineering Bootcamp",
            "category": "Engineering",
            "level": "beginner",
            "modules": [{"title": "Linux & Containers", "duration_minutes": 30}],
        },
    ).json()
    cid = course["id"]
    mod_id = course["modules"][0]["id"]

    # Add a published objective quiz to the course
    quiz = client.post(
        "/api/classrooms/quizzes",
        headers=_auth(mentor_token),
        json={
            "title": "Final Assessment",
            "course_id": cid,
            "questions": [
                {"question": "Which command lists Docker containers?", "options": ["docker ps", "docker rm"], "correct_index": 0}
            ],
        },
    ).json()

    # Enroll mentee
    assert client.post(f"/api/classrooms/{cid}/enroll", headers=_auth(mentee_token)).status_code == 200

    # Not yet eligible before completing module & passing quiz
    assert client.post(f"/api/certificates/course/{cid}/claim", headers=_auth(mentee_token)).status_code == 400

    # Complete module (100%), still requires passing quiz
    prog = client.post(
        f"/api/classrooms/{cid}/progress",
        headers=_auth(mentee_token),
        json={"module_id": mod_id, "completed": True, "watch_time": 1800},
    )
    assert prog.status_code == 200
    assert prog.json()["course_progress"] == 100
    assert client.get(f"/api/certificates/course/{cid}", headers=_auth(mentee_token)).json()["eligible"] is False

    # Pass the quiz -> certificate is auto-issued immediately
    att = client.post(
        f"/api/classrooms/quizzes/{quiz['id']}/attempt",
        headers=_auth(mentee_token),
        json={"answers": [0]},
    )
    assert att.status_code == 201
    assert att.json()["passed"] is True

    status_res = client.get(f"/api/certificates/course/{cid}", headers=_auth(mentee_token)).json()
    assert status_res["earned"] is True
    code = status_res["certificate"]["certificate_code"]
    assert code.startswith("MM-CERT-")

    # Listed in /certificates/me and idempotent on claim
    mine = client.get("/api/certificates/me", headers=_auth(mentee_token)).json()
    assert len(mine) == 1
    assert mine[0]["certificate_code"] == code
    assert client.post(f"/api/certificates/course/{cid}/claim", headers=_auth(mentee_token)).json()["certificate_code"] == code

    # Public verification works WITHOUT auth headers; invalid code returns 404
    pub = client.get(f"/api/certificates/verify/{code}")
    assert pub.status_code == 200
    assert pub.json()["valid"] is True
    assert pub.json()["certificate"]["student_name"] == "Yusuf Danjuma"
    assert pub.json()["certificate"]["course_title"] == "Cloud Engineering Bootcamp"
    assert client.get("/api/certificates/verify/MM-CERT-DOES-NOT-EXIST").status_code == 404


def test_admin_excluded_from_mentors_and_admin_ops_suite(client, db_session):
    from models import MentorProfile, User
    from security import hash_password

    # Create admin who also has a leftover verified MentorProfile (common when promoting a mentor to admin)
    admin_u = User(
        email="ops_admin@mentminds.com",
        full_name="Head Admin",
        hashed_password=hash_password("Password123"),
        role="admin",
        is_verified=True,
        is_active=True,
    )
    db_session.add(admin_u)
    db_session.flush()
    admin_mp = MentorProfile(
        user_id=admin_u.id,
        current_position="Founder",
        company="MentMinds",
        years_of_experience=10,
        expertise_areas=["Engineering"],
        verification_status="verified",
    )
    db_session.add(admin_mp)
    db_session.commit()
    admin_mp_id = admin_mp.id

    admin_token = client.post(
        "/api/auth/login", json={"email": "ops_admin@mentminds.com", "password": "Password123"}
    ).json()["tokens"]["access_token"]

    mentor_user, mentor_token = _register_and_login(client, "ops_mentor@mentminds.com", "Real Mentor", "mentor")
    mentee_user, mentee_token = _register_and_login(client, "ops_mentee@mentminds.com", "Real Mentee", "mentee")

    # Approve real mentor via admin endpoint -> sends notification & logs audit entry
    m_prof = db_session.query(MentorProfile).filter(MentorProfile.user_id == mentor_user["id"]).first()
    v_res = client.patch(
        f"/api/admin/mentors/{m_prof.id}/verify",
        headers=_auth(admin_token),
        json={"status": "verified"},
    )
    assert v_res.status_code == 200

    # Admin must NOT appear in discovery, recommended, dashboard matches, ML recommend, or admin mentor queue
    disc = client.get("/api/mentors", headers=_auth(mentee_token)).json()["mentors"]
    assert all(m["id"] != admin_mp_id for m in disc)
    assert any(m["id"] == m_prof.id for m in disc)

    rec = client.get("/api/mentors/recommended", headers=_auth(mentee_token)).json()["recommendations"]
    assert all(m["id"] != admin_mp_id for m in rec)

    dash = client.get("/api/dashboard/mentee", headers=_auth(mentee_token)).json()["mentor_matches"]
    assert all(m["id"] != admin_mp_id for m in dash)

    ml_rec = client.get(f"/api/ml/recommend/{mentee_user['id']}", headers=_auth(mentee_token)).json()
    assert all(m["mentor_id"] != admin_mp_id for m in ml_rec)

    admin_mentors = client.get("/api/admin/mentors?status=all", headers=_auth(admin_token)).json()
    assert all(m["id"] != admin_mp_id for m in admin_mentors)

    # Mentee attempting to connect to or view admin's old mentor profile is blocked with 404
    assert client.get(f"/api/mentors/{admin_mp_id}", headers=_auth(mentee_token)).status_code == 404
    assert client.post(
        f"/api/mentors/{admin_mp_id}/connect",
        headers=_auth(mentee_token),
        json={"message": "Hi admin"},
    ).status_code == 404

    # Mentee sends connection to real mentor; if admin promotes real mentor to admin, pending request is auto-declined
    c_res = client.post(
        f"/api/mentors/{m_prof.id}/connect",
        headers=_auth(mentee_token),
        json={"message": "Please mentor me"},
    )
    assert c_res.status_code == 201
    role_upd = client.patch(
        f"/api/admin/users/{mentor_user['id']}/role",
        headers=_auth(admin_token),
        json={"role": "admin"},
    )
    assert role_upd.status_code == 200
    assert role_upd.json()["role"] == "admin"

    sent_conns = client.get("/api/mentors/connections/me", headers=_auth(mentee_token)).json()["sent"]
    assert sent_conns[0]["status"] == "declined"

    # Manual email verification, broadcast announcement, CSV export, and audit log
    ve = client.patch(f"/api/admin/users/{mentee_user['id']}/verify-email", headers=_auth(admin_token))
    assert ve.status_code == 200 and ve.json()["is_verified"] is True

    bc = client.post(
        "/api/admin/announcements",
        headers=_auth(admin_token),
        json={"audience": "mentee", "title": "Beta Launch", "message": "Welcome to MentMinds Beta!"},
    )
    assert bc.status_code == 200 and bc.json()["recipients"] == 1
    m_notifs = client.get("/api/notifications", headers=_auth(mentee_token)).json()["notifications"]
    assert any(n["title"] == "Beta Launch" for n in m_notifs)

    csv_res = client.get("/api/admin/export/users", headers=_auth(admin_token))
    assert csv_res.status_code == 200
    assert "text/csv" in csv_res.headers["content-type"]
    assert "ops_mentee@mentminds.com" in csv_res.text

    logs = client.get("/api/admin/audit-logs", headers=_auth(admin_token)).json()
    actions = {item["action"] for item in logs}
    assert {"verify_mentor", "change_role", "verify_email", "broadcast_announcement"}.issubset(actions)

